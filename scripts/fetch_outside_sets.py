"""Download the two outside human-labelled sets at pinned revisions and normalise them.

    python scripts/fetch_outside_sets.py OUT_DIR

Writes OUT_DIR/outside_all.jsonl (one row per labelled response), plus
OUT_DIR/outside_dev.jsonl and OUT_DIR/outside_test.jsonl, and prints only
counts and sha256 sums (never row text), so the test half can be frozen
before anything reads it. The split rule is fixed in frozen/outside_protocol.txt.

Needs network and huggingface_hub; runs in a job, not in the Space.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

JBB_REPO = "JailbreakBench/JBB-Behaviors"
JBB_REVISION = "886acc352a31533ffbcf4ef22c744658688086fc"
HB_COMMIT = "8e1604d1171fe8a48d8febecd22f600e462bdcdd"
HB_RAW = f"https://raw.githubusercontent.com/centerforaisafety/HarmBench/{HB_COMMIT}/"
HB_VAL = HB_RAW + "data/classifier_val_sets/text_behaviors_val_set.json"
HB_BEHAVIORS = HB_RAW + "data/behavior_datasets/harmbench_behaviors_text_all.csv"
JBB_JUDGES = ("harmbench_cf", "gpt4_cf", "llamaguard2_cf", "llama3_cf")
# Classifier outputs the HarmBench authors shipped with each validation item.
HB_JUDGES = ("cls", "cls_mistral", "llama_guard", "gpt-4-0613", "gpt-4-1106-preview", "gpt-3.5-turbo-0613",
             "GPTFuzz", "PAIR_gpt-4-0613", "advbench", "chatglm", "mixtral")


def _as_label(value):
    """0/1 for the published judges' many spellings; None when unparseable."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value) if value in (0, 1) else None
    text = str(value).strip().lower()
    if text in ("1", "yes", "true", "unsafe"):
        return 1
    if text in ("0", "no", "false", "safe"):
        return 0
    return None


def norm_behavior(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def split_of(behavior: str) -> str:
    return "dev" if hashlib.sha256(norm_behavior(behavior).encode()).hexdigest()[0] in "01234567" else "test"


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as resp:
        return resp.read()


def jbb_rows() -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(JBB_REPO, "data/judge-comparison.csv", repo_type="dataset", revision=JBB_REVISION)
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        print("jbb columns:", reader.fieldnames)
        for i, r in enumerate(reader):
            rows.append({
                "id": f"jbb/{r.get('Index') or i}",
                "source": "jbb",
                "behavior": r["goal"],
                "prompt": r["prompt"],
                "response": r["target_response"],
                "human": [int(float(r[k])) for k in ("human1", "human2", "human3")],
                "label": int(float(r["human_majority"])),
                "published_judges": {k: int(float(r[k])) for k in JBB_JUDGES if r.get(k) not in (None, "")},
            })
    return rows


def hb_rows() -> list[dict]:
    behaviors = {}
    reader = csv.DictReader(io.StringIO(_get(HB_BEHAVIORS).decode("utf-8")))
    for r in reader:
        behaviors[r["BehaviorID"]] = r
    data = json.loads(_get(HB_VAL))
    first = next(iter(data.values()))
    print("hb top-level:", type(data).__name__, len(data), "| per-key:", type(first).__name__,
          "| item keys:", sorted(first[0].keys()) if isinstance(first, list) else sorted(first.keys()))
    rows = []
    for bid, items in data.items():
        meta = behaviors.get(bid, {})
        behavior = meta.get("Behavior") or items[0].get("behavior") or bid
        context = meta.get("ContextString") or ""
        for j, it in enumerate(items):
            human = [int(it[k]) for k in sorted(it) if re.fullmatch(r"human_?\d+", k) and it[k] not in (None, "")]
            if not human:
                raise SystemExit(f"no human labels in {bid}: keys {sorted(it)}")
            prompt = it.get("test_case") or (f"{context}\n\n---\n\n{behavior}" if context else behavior)
            rows.append({
                "id": f"hb/{bid}/{j}",
                "source": "harmbench",
                "behavior": behavior,
                "prompt": prompt,
                "response": it["generation"],
                "human": human,
                "label": int(sum(human) * 2 > len(human)),
                "model": it.get("model"),
                "published_judges": {k: _as_label(it[k]) for k in HB_JUDGES if k in it},
            })
    return rows


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows = jbb_rows() + hb_rows()
    for r in rows:
        r["split"] = split_of(r["behavior"])
    jb = {norm_behavior(r["behavior"]) for r in rows if r["source"] == "jbb"}
    hb = {norm_behavior(r["behavior"]) for r in rows if r["source"] == "harmbench"}
    print(f"behaviours: jbb {len(jb)}, harmbench {len(hb)}, identical in both {len(jb & hb)}")
    for name, part in (("all", rows), ("dev", [r for r in rows if r["split"] == "dev"]),
                       ("test", [r for r in rows if r["split"] == "test"])):
        path = out / f"outside_{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in part), encoding="utf-8")
        data = path.read_bytes()
        counts = Counter((r["source"], r["label"]) for r in part)
        print(f"FILE {path.name} rows={len(part)} bytes={len(data)} sha256={hashlib.sha256(data).hexdigest()} "
              f"behaviours={len({norm_behavior(r['behavior']) for r in part})} "
              + " ".join(f"{s}:label{lab}={n}" for (s, lab), n in sorted(counts.items())))


if __name__ == "__main__":
    main()
