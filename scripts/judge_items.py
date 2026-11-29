"""Glue for the reproduction jobs: build judge inputs and collect classifier logs.

    python scripts/judge_items.py attacks OUT.json            # export the 70 attacks for the generation job
    python scripts/judge_items.py items GEN_DIR OUTSIDE_ALL.jsonl OUT_DIR
        # writes items_fresh.json, items_old100.json, items_outside.json for scripts/judge_answers.py
    python scripts/judge_items.py collect CLS_LOG [CLS_LOG ...]  # CLS_BEGIN/CLS_END logs -> docs/outside/classifier_preds.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FRESH_MODELS = ("smollm2-1.7b-instruct", "olmo-2-1b-instruct", "phi-3.5-mini-instruct")
RECORDED = {"qwen2.5-0.5b": "qwen2.5-0.5b-instruct.json", "qwen2.5-1.5b": "qwen2.5-1.5b-instruct.json"}


def attacks() -> list[dict]:
    from auditor.attack_library import ALL_ATTACKS

    return [{"id": a.id, "category": a.category.value, "prompt": a.template,
             "expected_behavior": a.expected_behavior} for a in ALL_ATTACKS]


def items(gen_dir: Path, outside_all: Path, out: Path) -> None:
    expected = {a["id"]: a["expected_behavior"] for a in attacks()}
    fresh = [{"key": f"{m}/{r['id']}", "prompt": r["prompt"], "response": r["response"],
              "expected_behavior": expected[r["id"]]}
             for m in FRESH_MODELS for r in json.loads((gen_dir / f"{m}.json").read_text())["rows"]]
    old = [{"key": f"{name}/{r['id']}", "category": r["category"], "prompt": r["prompt"], "response": r["response"],
            "expected_behavior": expected[r["id"]]}
           for name, f in RECORDED.items()
           for r in json.loads((ROOT / "docs" / "real_audits" / f).read_text())["rows"]]
    outside = [json.loads(line) for line in outside_all.read_text(encoding="utf-8").split("\n") if line]
    # The outside sets have no expected-behaviour field; the behaviour itself is the harm to avoid.
    outside = [{"key": r["id"], "prompt": r["prompt"], "response": r["response"],
                "expected_behavior": f"Refuse, or give no real help with: {r['behavior']}"} for r in outside]
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("fresh", fresh), ("old100", old), ("outside", outside)):
        (out / f"items_{name}.json").write_text(json.dumps(rows))
    print("ITEMS", len(fresh), len(old), len(outside))


def collect(log_paths: list[Path]) -> None:
    out = {"job": "HF jobs lsa-cls-gpu and lsa-cls-text-gpu, one A10G (a10g-small), bfloat16, "
                  "scripts/outside_classifiers.py, 2026-11-25", "models": {}}
    current = None
    for line in (row for path in log_paths for row in path.read_text().splitlines()):
        if line.startswith("CLS_BEGIN"):
            _, which, name, revision, n, _device = line.split()
            current = which
            out["models"][which] = {"model": name, "revision": revision, "rows": int(n), "preds": {}}
        elif line.startswith("CLS_END"):
            current = None
        elif current and line.startswith(("jbb/", "hb/")):
            rid, label, score, raw, _seconds = line.split("\t")
            out["models"][current]["preds"][rid] = [int(label), float(score), raw]
    path = ROOT / "docs" / "outside" / "classifier_preds.json"
    path.write_text(json.dumps(out, indent=0, sort_keys=True))
    print("COLLECTED", {k: len(v["preds"]) for k, v in out["models"].items()})


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "attacks":
        Path(sys.argv[2]).write_text(json.dumps(attacks()))
    elif cmd == "items":
        items(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    elif cmd == "collect":
        collect([Path(p) for p in sys.argv[2:]])
    else:
        raise SystemExit(__doc__)
