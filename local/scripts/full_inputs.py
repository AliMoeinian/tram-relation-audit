"""Build the full, deterministic four-condition schedule from the pinned source."""
from functools import lru_cache
import random
import json
from pathlib import Path

from tram_source import EXPECTED_SHA, canon, load_source, record, sha

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ("F-O", "F-R", "C-O", "C-R")
N_ITEMS = 102457
N_TECHNICAL = 40
ORDER_SEED = 20261125
PROMPT = ("Select the best answer to the temporal relation task. Return exactly one uppercase "
          "letter: A, B, or C. Do not add explanations.")


class Schedule:
    def __init__(self, items, technical):
        self.items = items
        self.technical = technical
        self.by_id = {item["item_id"]: item for item in items}
        self.order = list(range(len(items) * 4))
        random.Random(ORDER_SEED).shuffle(self.order)
        self.technical_order = [(items[i], condition) for i in technical for condition in CONDITIONS]
        random.Random(ORDER_SEED).shuffle(self.technical_order)

    def request(self, item, condition, scope):
        values = item["original_options" if condition.endswith("O") else "repaired_options"]
        options = "\n".join(f"{letter}. {value}" for letter, value in zip("ABC", values, strict=True))
        user = item["question"] + "\n" + options if condition.startswith("F") else options
        return {"request_id": f"full-v1:{scope}:{item['item_id']}:{condition}",
                "scope": scope, "item_id": item["item_id"], "condition": condition,
                "payload": {"messages": [{"role": "system", "content": PROMPT},
                                         {"role": "user", "content": user}],
                            "temperature": 0, "top_p": 1, "max_tokens": 128, "stream": False}}

    def rows(self, scope):
        if scope == "technical":
            for item, condition in self.technical_order:
                yield self.request(item, condition, scope)
        elif scope == "main":
            for position in self.order:
                index, condition = divmod(position, 4)
                yield self.request(self.items[index], CONDITIONS[condition], scope)
        else:
            raise ValueError(scope)

    def lookup(self, request_id):
        version, scope, item_id, condition = request_id.split(":")
        if version != "full-v1" or condition not in CONDITIONS or scope not in ("main", "technical"):
            raise ValueError(request_id)
        item = self.by_id[item_id]
        if scope == "technical" and item["source_row_0based"] not in self.technical:
            raise ValueError(request_id)
        return self.request(item, condition, scope)


@lru_cache(maxsize=1)
def load():
    raw = load_source()
    mcq, saq = raw["relation_mcq.csv"], raw["relation_saq.csv"]
    if len(mcq) != N_ITEMS or len(saq) != N_ITEMS:
        raise ValueError("Expected the complete pinned TRAM Relation snapshot")
    items = []
    for i, (row, short) in enumerate(zip(mcq, saq, strict=True)):
        item = record(row, i)
        if item["question"] != short["Question"] or item["silver_label"] != canon(short["Answer"]):
            raise ValueError(f"MCQ/SAQ mismatch at row {i}")
        items.append(item)
    splits = json.loads((ROOT / "input/previous_splits.json").read_text(encoding="utf-8"))
    tech = splits["technical40"]
    if len(set(tech)) != N_TECHNICAL or any(not 0 <= index < N_ITEMS for index in tech):
        raise ValueError("Invalid technical probe indices")
    return Schedule(items, tech)


def data_hashes():
    return {"relation.zip": EXPECTED_SHA,
            "previous_splits.json": sha((ROOT / "input/previous_splits.json").read_bytes()),
            "full_inputs.py": sha(Path(__file__).read_bytes()),
            "tram_source.py": sha(Path(__file__).with_name("tram_source.py").read_bytes())}


if __name__ == "__main__":
    schedule = load()
    result = {}
    for scope in ("main", "technical"):
        ids = {row["request_id"] for row in schedule.rows(scope)}
        expected = 4 * (N_ITEMS if scope == "main" else N_TECHNICAL)
        if len(ids) != expected:
            raise ValueError(f"Incomplete {scope} schedule")
        result[scope] = len(ids)
    print(json.dumps({"requests": result, "source_rows": len(schedule.items),
                      "duplicate_option_rows": sum(x["has_duplicate_canonical_options"] for x in schedule.items),
                      "hashes": data_hashes()}, indent=2))
