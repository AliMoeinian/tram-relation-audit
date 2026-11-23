"""Offline regression: full source, all four conditions, actual SQLite scorer."""
import argparse
import csv
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

from full_inputs import CONDITIONS, N_ITEMS, data_hashes, load
from run_local import ANSWER_POLICY, request_payload, save, sha
from score_local import holm, paired_test

MODEL = "synthetic-verification"


def run(root):
    schedule = load()
    assert len(schedule.items) == N_ITEMS
    assert sum(x["has_duplicate_canonical_options"] for x in schedule.items) == 2358
    checks = [{"item_id": str(i), "condition": c, "canonical_correct": c == "F-R"}
              for i in range(5000) for c in ("F-O", "F-R")]
    stats = paired_test(checks, "F-O")
    holm([stats])
    assert stats["p_exact"] == 0 and stats["log10_p_holm"] < -1000 and stats["reject_05"]

    def attempts():
        for scope, phase in (("technical", "technical"), ("main", "evaluation")):
            for q in schedule.rows(scope):
                model_response = {"model": MODEL, "choices": [
                    {"message": {"content": "A." if q["condition"] == "F-R" else "B"},
                     "finish_reason": "stop"}], "usage": {"prompt_tokens": 30, "total_tokens": 32}}
                attempt = dict(q, payload=request_payload(q, MODEL), response=model_response,
                               completed=True, reasoning=False, latency_seconds=.1, concurrency=1)
                yield q["request_id"], phase, json.dumps(attempt, ensure_ascii=False)

    scripts = Path(__file__).resolve().parent
    with sqlite3.connect(root / "run.sqlite") as db:
        db.execute("CREATE TABLE attempts (seq INTEGER PRIMARY KEY, request_id TEXT, phase TEXT, record TEXT)")
        db.executemany("INSERT INTO attempts(request_id, phase, record) VALUES(?,?,?)", attempts())
    identity = {"model": MODEL, "configuration": {"models": [MODEL]}, "answer_policy": ANSWER_POLICY,
                "data_hashes": data_hashes(), "runner_sha256": sha(scripts / "run_local.py"),
                "scorer_sha256": sha(scripts / "score_local.py"), "items_per_condition": N_ITEMS}
    save(root / "frozen.json", identity)
    save(root / "calibration.json", {"selected": 1, "serial_reference": {"trials": [{"concurrency": 1}]}})
    (root / "sessions.jsonl").write_text("", encoding="utf-8")
    out = root / "analysis" / "final_scores.json"
    subprocess.run([sys.executable, "-S", str(scripts / "score_local.py"), "--runs", str(root),
                    "--output", str(out)], check=True)
    report = json.loads(out.read_text(encoding="utf-8"))
    conditions = report["models"][MODEL]["conditions"]
    assert all(conditions["main:" + c]["n"] == N_ITEMS for c in CONDITIONS)
    assert conditions["main:F-R"]["canonical_accuracy"] == 0
    assert conditions["main:F-R"]["accuracy_punctuation_sensitivity"] > .3
    assert all(conditions["main:" + c]["server_reported_tokens"]["completion_tokens"]["coverage"] == 0
               for c in CONDITIONS)
    with out.with_name("predictions.csv").open(encoding="utf-8-sig", newline="") as rows:
        assert sum(1 for _ in csv.DictReader(rows)) == 4 * N_ITEMS
    print("PASS: full-size synthetic ledger and all four evaluation conditions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
