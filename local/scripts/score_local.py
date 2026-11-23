"""Validate completed runs and export paired TRAM scores and row-level predictions."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from math import log10, sqrt
from random import Random
from statistics import NormalDist, mean, pstdev
import sqlite3
from contextlib import closing

from run_local import ANSWER_POLICY, decode_response, quantile, read_rows, request_payload, save, sha, token_counts

from full_inputs import N_ITEMS, data_hashes, load

LABELS = "BEFORE AFTER INCLUDES IS_INCLUDED DURING SIMULTANEOUS IAFTER IBEFORE IDENTITY BEGINS ENDS BEGUN_BY ENDED_BY".split()
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


def canon(value):
    value = re.sub(r"[\s-]+", "_", value.strip().upper())
    return {"IMMEDIATELY_AFTER": "IAFTER", "IMMEDIATELY_BEFORE": "IBEFORE"}.get(value, value)


def describe(values):
    if not values:
        return {"n": 0, "sum": None, "mean": None, "sd_population": None,
                "median": None, "p90": None, "p95": None}
    ordered = sorted(values)
    return {"n": len(values), "sum": sum(values), "mean": mean(values),
            "sd_population": pstdev(values), "median": quantile(ordered, .5),
            "p90": quantile(ordered, .9), "p95": quantile(ordered, .95)}


def describe_tokens(rows):
    report = {}
    for key in TOKEN_FIELDS:
        values = [r[key] for r in rows if r[key] is not None]
        report[key] = dict(describe(values), missing=len(rows) - len(values),
                           coverage=len(values) / len(rows) if rows else None)
    return report


def metrics(rows):
    n = len(rows)
    matrix = Counter((r["silver_label"], r["predicted_relation"]) for r in rows)
    class_metrics = {}
    for label in LABELS:
        tp = matrix[label, label]
        support = sum(count for (gold, _), count in matrix.items() if gold == label)
        predicted = sum(count for (_, pred), count in matrix.items() if pred == label)
        class_metrics[label] = {"support": support, "predicted": predicted, "tp": tp,
                                "precision": tp / predicted if predicted else 0.,
                                "recall": tp / support if support else 0.,
                                "f1": 2 * tp / (support + predicted) if support + predicted else 0.}
    correct = sum(r["canonical_correct"] for r in rows)
    valid_count = sum(r["valid"] for r in rows)
    accuracy = correct / n
    z = NormalDist().inv_cdf(.975)
    center = (accuracy + z*z/(2*n)) / (1 + z*z/n)
    half = z * sqrt(accuracy*(1-accuracy)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return {"n": n, "canonical_accuracy": accuracy,
            "canonical_accuracy_wilson95": [max(0., center-half), min(1., center+half)],
            "strict_letter_accuracy": sum(r["strict_letter_correct"] for r in rows) / n,
            "invalid_rate": (n - valid_count) / n,
            "valid_n": valid_count,
            "strict_format_rate": sum(r["strict_format"] for r in rows) / n,
            "canonical_accuracy_strict_format": sum(r["canonical_correct"] and r["strict_format"]
                                                    for r in rows) / n,
            "answer_formats": dict(Counter(r["answer_format"] for r in rows)),
            "canonical_accuracy_given_valid": correct / valid_count if valid_count else None,
            "answer_frequencies": dict(Counter(r["answer"] or "INVALID" for r in rows)),
            "finish_reasons": dict(Counter(r["finish_reason"] for r in rows)),
            "macro_f1_fixed13": mean(v["f1"] for v in class_metrics.values()),
            "macro_f1_observed": mean(v["f1"] for v in class_metrics.values() if v["support"]),
            "class_metrics": class_metrics,
            "confusion_counts": {gold + " -> " + pred: count for (gold, pred), count in matrix.items()},
            "http_latency_seconds": describe([r["http_latency_seconds"] for r in rows]),
            "server_reported_tokens": describe_tokens(rows)}


def load_model(directory, schedule, hashes):
    frozen = json.loads((directory / "frozen.json").read_text(encoding="utf-8"))
    if frozen["data_hashes"] != hashes or frozen["runner_sha256"] != sha(Path(__file__).with_name("run_local.py")):
        raise ValueError(f"{directory}: changed inputs or runner")
    if frozen.get("scorer_sha256") != sha(Path(__file__)) or frozen.get("items_per_condition") != N_ITEMS:
        raise ValueError(f"{directory}: changed scorer or incomplete scope")
    model = frozen["model"]
    calibration = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
    selected = calibration["selected"]
    completed = {}
    phases = defaultdict(lambda: {"successful": [], "failed": [], "tokens": []})
    with closing(sqlite3.connect((directory / "run.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for seq, phase, raw in db.execute("SELECT seq,phase,record FROM attempts ORDER BY seq"):
            r = json.loads(raw)
            phases[phase]["successful" if r["completed"] else "failed"].append(r["latency_seconds"])
            phases[phase]["tokens"].append(token_counts(r["response"]))
            if r.get("reasoning"):
                raise ValueError(f"{model}: reasoning detected in attempt {seq}")
            if phase not in ("technical", "evaluation") or not r["completed"]:
                continue
            rid = r["request_id"]
            if rid in completed:
                raise ValueError(f"{model}: unknown or duplicate completed request {rid}")
            q = schedule.lookup(rid)
            expected_phase = "technical" if q["scope"] == "technical" else "evaluation"
            expected_payload = request_payload(q, model)
            if (phase != expected_phase or r["concurrency"] != selected or r["payload"] != expected_payload or
                    any(r[key] != q[key] for key in ("scope", "condition", "item_id")) or
                    r["response"].get("model") != model):
                raise ValueError(f"{model}: invalid request provenance {rid}")
            decoded = decode_response(r["response"], expected_payload["messages"])
            if decoded["reasoning"]:
                raise ValueError(f"{model}: reasoning detected in response {rid}")
            raw = decoded
            # Exploratory punctuation sensitivity, using the same score denominator.
            text = (r["response"]["choices"][0]["message"].get("content") or "").strip()
            dotted = re.fullmatch(r"([ABC])\.", text)
            alternate = (dotted[1] if dotted and decoded["answer_format"] == "unrecognized_format"
                         else decoded["answer"])
            completed[rid] = (seq, r["latency_seconds"], token_counts(r["response"]), raw, alternate)
    expected = len(schedule.items) * 4 + len(schedule.technical_order)
    if len(completed) != expected:
        raise ValueError(f"{model}: {expected - len(completed)} unresolved requests; resume first")
    operational = {}
    for phase, records in phases.items():
        successful, failed = records["successful"], records["failed"]
        operational[phase] = {"attempts": len(successful) + len(failed),
                              "transport_or_protocol_errors": len(failed),
                              "successful_http_seconds": describe(successful),
                              "failed_http_seconds": describe(failed),
                              "server_reported_tokens_all_attempts": describe_tokens(records["tokens"])}
    sessions = read_rows(directory / "sessions.jsonl")
    for phase in ("technical", "evaluation"):
        wall = sum(r["wall_seconds"] for r in sessions if r["phase"] == phase)
        count = sum(r["completed"] for r in sessions if r["phase"] == phase)
        observed = operational[phase]["attempts"] - operational[phase]["transport_or_protocol_errors"]
        operational[phase].update(logged_batch_wall_seconds=wall,
                                  completed_in_timed_batches=count,
                                  batch_timing_complete=count == observed,
                                  logged_completed_per_second=count / wall if wall else None)
    return model, frozen, selected, completed, operational, calibration["serial_reference"]


def paired_test(rows, other, correctness="canonical_correct"):
    lookup = {(r["item_id"], r["condition"]): r[correctness] for r in rows}
    ids = sorted({r["item_id"] for r in rows})
    diffs = [int(lookup[i, "F-R"]) - int(lookup[i, other]) for i in ids]
    b, c = diffs.count(-1), diffs.count(1)
    n = len(ids)
    discordant = b + c
    # Draw discordant count, then gains conditional on discordance. This is
    # multinomial resampling of the observed paired effects -1, 0, and +1.
    rng = Random(20261126)
    boot = []
    for _ in range(10000):
        count = rng.binomialvariate(n, discordant / n)
        gains = rng.binomialvariate(count, c / discordant) if discordant else 0
        boot.append((2 * gains - count) / n)
    boot.sort()
    # Under the symmetric null, the exact two-sided p is twice the lower tail.
    term = tail = 1
    for i in range(1, min(b, c) + 1):
        term = term * (discordant - i + 1) // i
        tail += term
    numerator = min(2 * tail, 1 << discordant)
    log_p = min(0., log10(numerator) - discordant * log10(2))
    return {"comparison": "F-R minus " + other, "n": n, "b_other_only": b, "c_FR_only": c,
            "delta": (c - b) / n,
            "paired_bootstrap95_marginal": [quantile(boot, .025), quantile(boot, .975)],
            "p_exact": numerator / (1 << discordant), "log10_p_exact": log_p}


def describe_repair_pairs(rows, strata):
    by_item = defaultdict(dict)
    for row in rows:
        by_item[row["item_id"]][row["condition"]] = row
    groups = defaultdict(list)
    for item_id, conditions in by_item.items():
        scope = conditions["F-O"]["scope"]
        if scope == "main":
            stratum = strata[item_id]
            groups["main:" + stratum].append(conditions)
            if stratum != "unchanged":
                groups["main:any_change"].append(conditions)
        else:
            groups[scope].append(conditions)
    summaries = []
    for group, pairs in sorted(groups.items()):
        for original, repaired in (("F-O", "F-R"), ("C-O", "C-R")):
            a = [pair[original] for pair in pairs]
            b = [pair[repaired] for pair in pairs]
            orig_only = sum(x["canonical_correct"] and not y["canonical_correct"] for x, y in zip(a, b))
            repaired_only = sum(y["canonical_correct"] and not x["canonical_correct"] for x, y in zip(a, b))
            signatures = sum((x["answer"], x["finish_reason"]) != (y["answer"], y["finish_reason"])
                             for x, y in zip(a, b))
            summaries.append({
                "stratum": group, "contrast": f"{repaired} minus {original}", "n": len(pairs),
                "original_only_correct": orig_only, "repaired_only_correct": repaired_only,
                "canonical_accuracy_delta": (repaired_only - orig_only) / len(pairs),
                "score_signature_changes": signatures,
                "signature_change_rate": signatures / len(pairs),
            })
    return summaries


def holm(tests):
    # Preserve the existing family of eight, padding unfilled model slots with p=1.
    p = [test["log10_p_exact"] for test in tests] + [0.] * (8 - len(tests))
    previous = float("-inf")
    for rank, index in enumerate(sorted(range(8), key=p.__getitem__)):
        previous = min(0., max(previous, log10(8-rank) + p[index]))
        if index < len(tests):
            tests[index].update(p_holm=10**previous, log10_p_holm=previous,
                                reject_05=previous <= log10(.05))


def write_csv(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    if not hasattr(Random, "binomialvariate"):
        raise SystemExit("Scoring requires Python 3.12 or later.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= len(args.runs) <= 4:
        parser.error("Expected 1–4 complete model directories")
    schedule = load()
    items = schedule.by_id
    hashes = data_hashes()
    report = {"models": {}, "primary_tests": [], "holm_family_size": 8,
              "reference": "Original silver keys", "population_rows": N_ITEMS, "answer_policy": ANSWER_POLICY, "bootstrap_resamples": 10000,
              "data_hashes": hashes, "scorer_sha256": sha(Path(__file__))}
    plan = None
    strata = {}
    for item_id, item in items.items():
        identical = item["original_options"] == item["repaired_options"]
        strata[item_id] = ("unchanged" if identical else
                           "duplicate_replaced" if item["has_duplicate_canonical_options"] else "spelling_only")
    overview, secondary, serial_overview, sensitivity = [], [], [], []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output.with_name("predictions.csv")
    prediction_temp = prediction_path.with_suffix(".csv.tmp")
    with prediction_temp.open("w", newline="", encoding="utf-8-sig") as prediction_file:
        write_predictions = None
        for directory in args.runs:
            model, frozen, selected, completed, operational, serial = load_model(directory, schedule, hashes)
            if model in report["models"]:
                raise ValueError(f"Duplicate model {model}")
            common = {k: v for k, v in frozen.items() if k != "model"}
            if plan is not None and common != plan:
                raise ValueError("Runs belong to different frozen experiments")
            plan = common
            groups = defaultdict(list)
            model_rows = []
            for trial in serial["trials"]:
                serial_overview.append({"model": model, **trial})
            for q in schedule.rows("main"):
                rid = q["request_id"]
                seq, latency, tokens, decoded, alternate = completed.pop(rid)
                item = items[q["item_id"]]
                letter = decoded["answer"]
                options = item["repaired_options" if q["condition"].endswith("R") else "original_options"]
                pred = canon(options["ABC".index(letter)]) if letter else "INVALID"
                gold = canon(item["silver_label"])
                alternate_correct = bool(alternate and canon(options["ABC".index(alternate)]) == gold)
                row = {"model": model, "request_id": rid, "item_id": q["item_id"], "scope": q["scope"],
                       "condition": q["condition"], "repair_stratum": strata.get(q["item_id"], q["scope"]),
                       "attempt_seq": seq, "concurrency": selected,
                       "answer": letter, "gold_letter": item["gold_letter"], "predicted_relation": pred,
                       "silver_label": gold, "valid": decoded["valid"], "finish_reason": decoded["finish_reason"],
                       "answer_format": decoded["answer_format"], "strict_format": decoded["strict_format"],
                       "canonical_correct": pred == gold, "strict_letter_correct": letter == item["gold_letter"],
                       "punctuation_sensitivity_correct": alternate_correct,
                       "http_latency_seconds": latency, **tokens}
                groups[q["scope"], q["condition"]].append(row)
                if write_predictions is None:
                    write_predictions = csv.DictWriter(prediction_file, fieldnames=list(row))
                    write_predictions.writeheader()
                write_predictions.writerow(row)
                model_rows.append(row)
            summaries = {}
            del completed
            for (scope, condition), rows in sorted(groups.items()):
                summary = metrics(rows)
                summary["accuracy_punctuation_sensitivity"] = sum(r["punctuation_sensitivity_correct"] for r in rows) / len(rows)
                summaries[f"{scope}:{condition}"] = summary
                overview.append({"model": model, "scope": scope, "condition": condition,
                                 "concurrency": selected, **{k: summary[k] for k in
                                 ("n", "canonical_accuracy", "strict_letter_accuracy", "invalid_rate",
                                  "valid_n", "canonical_accuracy_given_valid", "strict_format_rate",
                                  "canonical_accuracy_strict_format", "accuracy_punctuation_sensitivity",
                                  "macro_f1_fixed13", "macro_f1_observed")},
                                 "median_http_seconds": summary["http_latency_seconds"]["median"],
                                 "p95_http_seconds": summary["http_latency_seconds"]["p95"],
                                 **{f"{k}_reported_sum": summary["server_reported_tokens"][k]["sum"] for k in TOKEN_FIELDS},
                                 **{f"{k}_coverage": summary["server_reported_tokens"][k]["coverage"] for k in TOKEN_FIELDS}})
            main_rows = [r for (scope, _), rows in groups.items() if scope == "main" for r in rows]
            for other in ("F-O", "C-R"):
                report["primary_tests"].append(dict(paired_test(main_rows, other), model=model))
                sensitivity.append(dict(paired_test(main_rows, other, "punctuation_sensitivity_correct"), model=model))
            secondary.extend(dict(row, model=model) for row in describe_repair_pairs(model_rows, strata))
            report["models"][model] = {"selected_concurrency": selected, "conditions": summaries,
                                       "fixed_load_technical_serial": serial,
                                       "operational_by_phase": operational}
            del main_rows, model_rows, groups, rows
    if list(report["models"]) != plan["configuration"]["models"]:
        raise ValueError("Supply all planned model directories in configuration order")
    holm(report["primary_tests"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prediction_temp.replace(prediction_path)
    write_csv(args.output.with_name("condition_summary.csv"), overview)
    write_csv(args.output.with_name("primary_tests.csv"), report["primary_tests"])
    report["descriptive_repair_pairs"] = secondary
    holm(sensitivity)
    report["punctuation_sensitivity_tests"] = sensitivity
    report["inference_scope"] = ("Census effects describe this fixed snapshot. Paired inference is model-based "
                                 "and assumes independent question pairs; released source has no document IDs. "
                                 "The earlier 5000-item study overlaps this census.")
    write_csv(args.output.with_name("punctuation_sensitivity_tests.csv"), sensitivity)
    report["primary_uncertainty_assumption"] = "Independent question pairs; released data has no document IDs."
    write_csv(args.output.with_name("repair_strata.csv"), secondary)
    write_csv(args.output.with_name("technical_latency_serial.csv"), serial_overview)
    save(args.output, report)
    print(args.output)


if __name__ == "__main__":
    main()
