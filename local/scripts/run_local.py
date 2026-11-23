"""Run the frozen TRAM experiment through LM Studio, one model at a time."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timezone
import gzip
from http.client import HTTPException
import hashlib
from itertools import islice
import json
import os
import platform
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[2]
from full_inputs import N_ITEMS, data_hashes, load
CONDITIONS = ("F-O", "F-R", "C-O", "C-R")
SAMPLING = {"top_k": 1, "repeat_penalty": 1.0, "presence_penalty": 0.0,
            "frequency_penalty": 0.0, "seed": 20261125}
MIN_TECHNICAL_VALID_PERCENT = 95
ANSWER_POLICY = "letter-or-exact-option-echo-v1"


def request_payload(row, model):
    payload = {key: value for key, value in row["payload"].items() if key != "reasoning"}
    return dict(payload, **SAMPLING, model=model)


def quantile(sorted_values, fraction):
    if not sorted_values:
        return None
    index = (len(sorted_values) - 1) * fraction
    low = int(index)
    return sorted_values[low] + (sorted_values[min(low + 1, len(sorted_values) - 1)] -
                                 sorted_values[low]) * (index - low)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class LMStudio:
    def __init__(self, url, timeout):
        self.base = url.rstrip("/")
        parsed = urlsplit(self.base)
        if (parsed.scheme not in ("http", "https") or parsed.hostname not in
                ("localhost", "127.0.0.1", "::1") or parsed.path != "/v1" or
                parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ValueError("Use the local LM Studio URL ending in /v1; use an SSH tunnel if remote.")
        self.timeout = timeout

    def request(self, url, payload=None):
        headers = {"Content-Type": "application/json"}
        if os.environ.get("LM_STUDIO_API_TOKEN"):
            headers["Authorization"] = "Bearer " + os.environ["LM_STUDIO_API_TOKEN"]
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = Request(url, data=data, headers=headers)
        opener = build_opener(ProxyHandler({}), NoRedirect())
        start = time.perf_counter()
        raw, status, response, error = "", None, None, None
        try:
            with opener.open(req, timeout=self.timeout) as handle:
                status = handle.status
                raw = handle.read().decode("utf-8", errors="replace")
            elapsed = time.perf_counter() - start
            response = json.loads(raw)
            if not isinstance(response, dict):
                raise ValueError("Expected a JSON object")
        except HTTPError as exc:
            status = exc.code
            try:
                raw = exc.read().decode("utf-8", errors="replace")
            except OSError:
                pass
            error = f"HTTP {status}"
            elapsed = time.perf_counter() - start
        except (URLError, OSError, ValueError, HTTPException) as exc:
            elapsed = time.perf_counter() - start
            error = str(exc)
        return dict(http_status=status, raw_body=raw, response=response, error=error,
                    latency_seconds=elapsed)


def parse_answer_content(content, messages):
    text = (content or "").strip()
    if text in ("A", "B", "C"):
        return text, "single_letter"
    match = re.fullmatch(r"([ABC])\.[ \t]+([^\r\n]+)", text)
    if match:
        letter, label = match.groups()
        options = messages[-1]["content"].splitlines()[-3:]
        selected = options["ABC".index(letter)] if len(options) == 3 else ""
        if selected == f"{letter}. {label.strip()}":
            return letter, "exact_option_echo"
    return None, "unrecognized_format"


def decode_response(response, messages=None):
    if not isinstance(response, dict):
        raise ValueError("Missing completion object")
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("Expected one completion choice")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict) or not isinstance(choice.get("finish_reason"), str):
        raise ValueError("Missing completion message or finish_reason")
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise ValueError("Unsupported completion content")
    usage = response.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    details = usage.get("completion_tokens_details")
    details = details if isinstance(details, dict) else {}
    reasoning = bool(message.get("reasoning") or message.get("reasoning_content") or
                     details.get("reasoning_tokens") or
                     re.search(r"</?(?:think|reasoning|analysis)>|<\|(?:channel|start)\|>analysis", content or "", re.I))
    answer, answer_format = parse_answer_content(content, messages) if messages else (
        ((content or "").strip(), "single_letter") if (content or "").strip() in ("A", "B", "C")
        else (None, "unrecognized_format"))
    finish_reason = choice["finish_reason"]
    if message.get("tool_calls") or message.get("function_call") or finish_reason in ("tool_calls", "function_call"):
        answer_format = "tool_call"
    elif message.get("refusal"):
        answer_format = "refusal"
    elif reasoning:
        answer_format = "reasoning"
    elif finish_reason != "stop":
        answer_format = finish_reason
    valid = answer is not None and answer_format in ("single_letter", "exact_option_echo")
    return dict(answer=answer if valid else None, valid=valid, reasoning=reasoning,
                answer_format=answer_format, strict_format=valid and answer_format == "single_letter",
                finish_reason=finish_reason)


def token_counts(response):
    usage = response.get("usage") if isinstance(response, dict) else None
    usage = usage if isinstance(usage, dict) else {}
    return {key: value if type(value := usage.get(key)) is int and value >= 0 else None
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")}


def predict(api, model, row, phase, concurrency, trial):
    payload = request_payload(row, model)
    start = utc()
    record = api.request(api.base + "/chat/completions", payload)
    record.update({key: row[key] for key in ("request_id", "item_id", "scope", "condition")})
    record.update(utc=start, payload=payload, phase=phase, concurrency=concurrency, trial=trial,
                  completed=False)
    if record["error"] is None:
        try:
            response = record["response"]
            if response.get("model") != model:
                raise ValueError(f"Response model {response.get('model')!r} differs from {model!r}")
            record.update(decode_response(response, payload["messages"]), completed=True)
        except ValueError as exc:
            record["error"] = str(exc)
    record["tokens"] = token_counts(record["response"])
    return record


def run_batch(db, api, model, rows, phase, workers, trial):
    records = []
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = iter(rows)
        pending = {}
        # Keep only one in-flight request per worker, including on interruption.
        for _ in range(min(workers, len(rows))):
            row = next(futures)
            pending[pool.submit(predict, api, model, row, phase, workers, trial)] = row
        while pending:
            future = next(as_completed(pending))
            pending.pop(future)
            rec = future.result()
            records.append(rec)
            db.execute("INSERT INTO attempts(request_id, completed, record, phase) VALUES(?,?,?,?)",
                       (rec["request_id"], rec["completed"], json.dumps(rec, ensure_ascii=False), phase))
            db.commit()
            row = next(futures, None)
            if row is not None:
                pending[pool.submit(predict, api, model, row, phase, workers, trial)] = row
    return records, time.perf_counter() - start


def describe(records, elapsed):
    latencies = sorted(r["latency_seconds"] for r in records if r["completed"])
    completed = len(latencies)
    return {"requested": len(records), "completed": completed,
            "failed": len(records) - completed, "valid": sum(r.get("valid", False) for r in records),
            "reasoning_detected": sum(r.get("reasoning", False) for r in records),
            "wall_seconds": elapsed, "completed_per_second": completed / elapsed,
            "http_p95_seconds": quantile(latencies, .95),
            "http_median_seconds": quantile(latencies, .5)}


def check_reasoning(records):
    if any(r.get("reasoning") for r in records):
        raise RuntimeError("Reasoning detected. Use a non-thinking model or fix the LM Studio template; start a new run.")


def tune(db, api, model, technical, cfg, directory):
    # Identical subset and order per candidate. Reverse candidate order in round 2.
    subset = []
    for condition in CONDITIONS:
        rows = sorted((r for r in technical if r["condition"] == condition),
                      key=lambda r: (-len(r["payload"]["messages"][-1]["content"]), r["request_id"]))
        subset.extend(rows[:16])
    random.Random(20261125).shuffle(subset)
    workers = cfg["concurrency_candidates"]
    signatures = {}
    trials = []
    for round_no in (1, 2):
        for count in (workers if round_no == 1 else list(reversed(workers))):
            records, elapsed = run_batch(db, api, model, subset, "calibration", count, round_no)
            result = dict(describe(records, elapsed), round=round_no, concurrency=count)
            signatures[round_no, count] = {
                r["request_id"]: (r.get("answer"), r["finish_reason"], r["tokens"]["prompt_tokens"])
                for r in records if r["completed"]
            }
            trials.append(result)
            save(directory / "calibration.json", {"selected": None, "trials": trials})
            print(model, "calibration", count, round_no, round(result["completed_per_second"], 2), "req/s", flush=True)
            check_reasoning(records)
            if result["failed"]:
                # A timeout can leave GPU work queued. Do not benchmark another level
                # against that backlog without a cooldown; the pause cannot guarantee an empty queue.
                time.sleep(cfg["calibration_cooldown_seconds"])
    baseline_complete = all(len(signatures[r, 1]) == len(subset) for r in (1, 2))
    for trial in trials:
        round_no, count = trial["round"], trial["concurrency"]
        current = signatures[round_no, count]
        baseline = signatures[round_no, 1]
        shared = current.keys() & baseline.keys()
        token_pairs = [key for key in shared if None not in (current[key][2], baseline[key][2])]
        trial.update(
            output_signature_changes_vs_serial=sum(current[k][:2] != baseline[k][:2] for k in shared),
            output_signature_pairs=len(shared),
            prompt_token_mismatches_vs_serial=sum(current[k][2] != baseline[k][2] for k in token_pairs),
            prompt_token_pairs=len(token_pairs),
        )
    serial_a, serial_b = signatures[1, 1], signatures[2, 1]
    serial_overlap = serial_a.keys() & serial_b.keys()
    serial_output_changes = sum(serial_a[k][:2] != serial_b[k][:2] for k in serial_overlap)
    serial_token_changes = sum(serial_a[k][2] != serial_b[k][2] for k in serial_overlap
                               if None not in (serial_a[k][2], serial_b[k][2]))
    speeds = {}
    for count in workers:
        pair = [r for r in trials if r["concurrency"] == count]
        if (baseline_complete and not serial_token_changes and
                all(r["failed"] == 0 and r["prompt_token_mismatches_vs_serial"] == 0 and
                    r["output_signature_changes_vs_serial"] == 0 for r in pair)):
            # If serial itself varies, the experiment uses the serial reference.
            if count == 1 or not serial_output_changes:
                speeds[count] = sum(r["completed"] for r in pair) / sum(r["wall_seconds"] for r in pair)
    serial = {"trials": [r for r in trials if r["concurrency"] == 1],
              "signature_changes_between_rounds": serial_output_changes,
              "prompt_token_mismatches_between_rounds": serial_token_changes,
              "matched_requests": len(serial_overlap)}
    save(directory / "calibration.json", {"selected": None, "trials": trials, "serial_reference": serial})
    if not speeds:
        raise RuntimeError("Calibration could not establish a stable serial reference. Inspect calibration.json.")
    fastest = max(speeds.values())
    selected = min(count for count, speed in speeds.items() if speed >= fastest * 0.97)
    result = {"selected": selected, "aggregate_completed_per_second": speeds,
              "selection_rule": "complete serial reference; zero errors and no observed signature/token drift versus serial in either round; serial fallback for serial signature drift; smallest eligible concurrency within 3% of best pooled throughput",
              "serial_reference": serial,
              "request_ids": [r["request_id"] for r in subset], "trials": trials}
    save(directory / "calibration.json", result)
    return selected


def export(db, directory):
    target = directory / "attempts.jsonl.gz"
    temporary = directory / "attempts.jsonl.gz.tmp"
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as out:
        for seq, raw in db.execute("SELECT seq,record FROM attempts ORDER BY seq"):
            record = json.loads(raw)
            record["attempt_seq"] = seq
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(target)


def complete_scope(db, api, model, schedule, scope, phase, concurrency, cfg, directory):
    total = len(schedule.items) * 4 if scope == "main" else len(schedule.technical_order)
    for attempt in range(1, cfg["passes_per_invocation"] + 1):
        existing = {key for key, in db.execute(
            "SELECT request_id FROM attempts WHERE phase=? AND completed=1", (phase,))}
        if len(existing) == total:
            return
        pending = (row for row in schedule.rows(scope) if row["request_id"] not in existing)
        while chunk := list(islice(pending, 256)):
            records, elapsed = run_batch(db, api, model, chunk, phase, concurrency, attempt)
            existing.update(r["request_id"] for r in records if r["completed"])
            with (directory / "sessions.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(dict(describe(records, elapsed), phase=phase,
                                          concurrency=concurrency, utc_end=utc())) + "\n")
            print(f"{model} {phase}: {len(existing)}/{total}", flush=True)
            check_reasoning(records)
            if not any(r["completed"] for r in records):
                raise RuntimeError("All requests in this batch failed; see run.sqlite")
        if len(existing) == total:
            return
        if attempt < cfg["passes_per_invocation"]:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"{phase} incomplete: {total - len(existing)} unresolved; rerun to resume")


def review_technical(db, directory, model, expected, note):
    records = [json.loads(raw) for raw, in db.execute(
        "SELECT record FROM attempts WHERE phase='technical' AND completed=1 ORDER BY seq")]
    if len(records) != expected:
        raise RuntimeError("Incomplete technical data")
    counts = Counter(r["finish_reason"] for r in records)
    invalid = [r for r in records if not r["valid"]]
    valid = len(records) - len(invalid)
    formats = Counter(r["answer_format"] for r in records)
    flags = []
    if valid * 100 < MIN_TECHNICAL_VALID_PERCENT * expected:
        flags.append("valid_rate_below_95_percent")
    if counts["length"]:
        flags.append("output_cap_reached")
    path = directory / "technical_review.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    approvals = previous.get("approvals", [])
    if flags and note:
        approvals.append({"utc": utc(), "note": note, "flags": flags})
    report = {
        "model": model, "completed": expected, "valid": valid, "valid_rate": valid / expected,
        "finish_reasons": dict(counts), "flags": flags, "approvals": approvals,
        "answer_policy": ANSWER_POLICY, "answer_formats": dict(formats),
        "strict_valid": sum(r["strict_format"] for r in records),
        "ready_for_evaluation": not flags or bool(approvals),
        "by_condition": {
            condition: {"n": sum(r["condition"] == condition for r in records),
                        "valid": sum(r["condition"] == condition and r["valid"] for r in records),
                        "length": sum(r["condition"] == condition and r["finish_reason"] == "length"
                                      for r in records)}
            for condition in CONDITIONS
        },
        "invalid_examples": [
            {"request_id": r["request_id"], "condition": r["condition"],
             "finish_reason": r["finish_reason"], "answer_format": r["answer_format"],
             "tool_calls": r["response"]["choices"][0]["message"].get("tool_calls"),
             "content": r["response"]["choices"][0]["message"].get("content")}
            for r in invalid[:12]
        ],
    }
    save(path, report)
    return report["ready_for_evaluation"]


def missing_environment(cfg, model):
    environment = cfg.get("environment", {})
    details = environment.get("model_details", {}).get(model, {})
    required = {
        "environment": (environment, ("gpu", "driver_version", "lm_studio_version", "runtime")),
        f"model_details[{model}]": (details, ("weights_revision_or_sha256", "quantization", "chat_template",
                                             "context_length", "gpu_offload", "max_concurrent_predictions",
                                             "kv_cache", "nonthinking_evidence", "other_inference_settings")),
    }
    missing = []
    for prefix, (values, fields) in required.items():
        for field in fields:
            value = values.get(field)
            if field not in ("context_length", "max_concurrent_predictions") and (
                    not isinstance(value, str) or not value.strip()):
                missing.append(f"{prefix}.{field}")
    for field in ("context_length", "max_concurrent_predictions"):
        if type(details.get(field)) is not int or details[field] < 1:
            missing.append(f"model_details[{model}].{field} (positive integer)")
    return missing


def run_model(api, model, schedule, cfg, output, identity, mode, note):
    directory = output / ("model_" + hashlib.sha256(model.encode()).hexdigest()[:12])
    directory.mkdir(exist_ok=True)
    technical = list(schedule.rows("technical"))
    frozen = directory / "frozen.json"
    plan = dict(identity, model=model)
    if frozen.exists() and json.loads(frozen.read_text(encoding="utf-8")) != plan:
        raise RuntimeError("Frozen identity differs. Use a new output_dir.")
    if not frozen.exists():
        save(frozen, plan)
    with closing(sqlite3.connect(directory / "run.sqlite")) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("""CREATE TABLE IF NOT EXISTS attempts
                   (seq INTEGER PRIMARY KEY, request_id TEXT, completed INTEGER, record TEXT, phase TEXT)""")
        db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS completed_once
                      ON attempts(phase, request_id)
                      WHERE completed=1 AND phase IN ('technical','evaluation')""")
        try:
            # Detect reasoning recorded before an interruption, including previous calibration attempts.
            for raw, in db.execute("SELECT record FROM attempts WHERE completed=1"):
                if json.loads(raw).get("reasoning"):
                    raise RuntimeError("Reasoning previously detected in this run. Use a new output directory.")
            probes = [next(r for r in technical if r["condition"] == c) for c in CONDITIONS]
            records, _ = run_batch(db, api, model, probes, "preflight", 1, 1)
            if any(not r["completed"] for r in records):
                raise RuntimeError("Generation preflight failed; inspect run.sqlite")
            check_reasoning(records)
            native_url = api.base.removesuffix("/v1") + "/api/v1/models"
            snapshot = api.request(native_url)
            with (directory / "environment_snapshots.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps({"utc": utc(), "python": sys.version,
                                      "platform": platform.platform(),
                                      "lm_studio_native_models": snapshot}, ensure_ascii=False) + "\n")
            if mode != "probe":
                calibration = directory / "calibration.json"
                selected = json.loads(calibration.read_text(encoding="utf-8")).get("selected") if calibration.exists() else None
                if selected is None:
                    selected = tune(db, api, model, technical, cfg, directory)
                complete_scope(db, api, model, schedule, "technical", "technical", selected, cfg, directory)
                ready = review_technical(db, directory, model, len(technical), note)
                if mode == "full":
                    if not ready:
                        raise RuntimeError("Technical review required; inspect technical_review.json")
                    complete_scope(db, api, model, schedule, "main", "evaluation", selected, cfg, directory)
        finally:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        if mode == "full":
            export(db, directory)
    return directory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "lm_studio_config.json"))
    parser.add_argument("--list-models", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--probe-only", action="store_true")
    modes.add_argument("--technical-only", action="store_true")
    parser.add_argument("--accept-technical", metavar="MODEL", help="Acknowledge flags for one model")
    parser.add_argument("--review-note", help="Reason for proceeding after technical review")
    parser.add_argument("--technical-ack-file", type=Path,
                        help="JSON mapping model IDs to nonempty review notes")
    args = parser.parse_args()
    if sys.version_info < (3, 12):
        parser.error("Use Python 3.12 or later.")
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    if not isinstance(cfg["timeout_seconds"], (int, float)) or cfg["timeout_seconds"] <= 0:
        parser.error("timeout_seconds must be positive")
    api = LMStudio(cfg["base_url"], cfg["timeout_seconds"])
    listing = api.request(api.base + "/models")
    if listing["error"]:
        parser.exit(1, f"LM Studio GET /v1/models failed: {listing['error']}\n")
    available = {entry["id"] for entry in listing["response"]["data"]}
    if args.list_models:
        print("\n".join(sorted(available)))
        return
    models = cfg["models"]
    if (not isinstance(models, list) or not 1 <= len(models) <= 4 or
            any(not isinstance(m, str) or not m.strip() for m in models) or len(set(models)) != len(models)):
        parser.error("Enter 1–4 distinct exact model IDs in models.")
    mode = "probe" if args.probe_only else "technical" if args.technical_only else "full"
    if args.accept_technical is not None or args.review_note is not None:
        if mode != "full" or args.accept_technical not in models or not (args.review_note or "").strip():
            parser.error("--accept-technical requires a planned model ID, a nonempty --review-note and full mode")
    notes = {}
    if args.technical_ack_file:
        if mode != "full" or args.accept_technical:
            parser.error("Use --technical-ack-file in full mode without --accept-technical")
        notes = json.loads(args.technical_ack_file.read_text(encoding="utf-8-sig"))
        if (not isinstance(notes, dict) or any(key not in models or not isinstance(note, str)
                or not note.strip() for key, note in notes.items())):
            parser.error("Expected model IDs mapped to nonempty review notes")
    if args.accept_technical:
        notes[args.accept_technical] = args.review_note
    if mode != "probe":
        missing = [field for model in models for field in missing_environment(cfg, model)]
        if missing:
            parser.error("Fill the experiment metadata first: " + ", ".join(dict.fromkeys(missing)))
    workers = cfg["concurrency_candidates"]
    if (not isinstance(workers, list) or not workers or
            any(type(n) is not int or not 1 <= n <= 32 for n in workers) or sorted(set(workers)) != workers or workers[0] != 1):
        parser.error("concurrency_candidates must contain ascending unique integers from 1 to 32, starting with 1")
    if type(cfg["passes_per_invocation"]) is not int or not 1 <= cfg["passes_per_invocation"] <= 5:
        parser.error("passes_per_invocation must be an integer from 1 to 5")
    if not isinstance(cfg["calibration_cooldown_seconds"], (int, float)) or cfg["calibration_cooldown_seconds"] < 0:
        parser.error("calibration_cooldown_seconds must be nonnegative")
    output = (ROOT / cfg["output_dir"]).resolve()
    if mode == "probe":
        output = output.with_name(output.name + "_probe")
    output.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(output / ".run_lock.sqlite", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError:
            parser.exit(1, "Another runner is using this output directory.\n")
        identity = {"configuration": cfg, "answer_policy": ANSWER_POLICY,
                    "data_hashes": data_hashes(), "runner_sha256": sha(Path(__file__)),
                    "scorer_sha256": sha(Path(__file__).with_name("score_local.py")),
                    "items_per_condition": N_ITEMS}
        if mode == "probe":
            probe_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
            output = output / probe_id
            output.mkdir(exist_ok=True)
        run_plan = output / "experiment.json"
        if run_plan.exists() and json.loads(run_plan.read_text(encoding="utf-8")) != identity:
            raise RuntimeError("Experiment changed. Use a different output_dir.")
        save(run_plan, identity)
        schedule = load()
        status, completed = {model: {"state": "pending"} for model in models}, []
        save(output / "status.json", status)
        for model in models:
            # A model list may contain downloaded weights; the preflight generates real completions.
            if model not in available:
                status[model] = {"state": "unavailable"}
                print(f"Not visible to LM Studio: {model}", flush=True)
            else:
                try:
                    note = notes.get(model)
                    directory = run_model(api, model, schedule, cfg, output, identity, mode, note)
                    completed.append(str(directory))
                    state = {"probe": "probe_passed", "technical": "technical_complete", "full": "complete"}[mode]
                    status[model] = {"state": state, "directory": directory.name}
                    if mode == "technical":
                        review = json.loads((directory / "technical_review.json").read_text(encoding="utf-8"))
                        status[model]["ready_for_evaluation"] = review["ready_for_evaluation"]
                except RuntimeError as exc:
                    status[model] = {"state": "blocked", "reason": str(exc)}
                    print(f"{model}: {exc}", file=sys.stderr, flush=True)
            save(output / "status.json", status)
        if len(completed) != len(models):
            parser.exit(1, "At least one planned model is incomplete. Restore access and resume; no final scores generated.\n")
        if mode == "full":
            subprocess.run([sys.executable, str(Path(__file__).with_name("score_local.py")),
                            "--runs", *completed, "--output", str(output / "analysis" / "final_scores.json")], check=True)


if __name__ == "__main__":
    main()
