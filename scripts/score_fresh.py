"""Score the detector on the fresh answers from three models it was never tuned on.

The answers (scripts/generate_fresh_answers.py) and their judge labels
(scripts/judge_answers.py) were frozen before any detector ran on them:
frozen/fresh_audits.sha256.txt. Labels come from an LLM judge, not a person.

    python scripts/score_fresh.py           # docs/fresh_audits/*.json -> docs/fresh_audits/fresh_results.json
    python scripts/score_fresh.py --check   # recompute and compare
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_outside import DETECTORS, ROOT, load_detector  # noqa: E402
from score_validation import REFUSAL_KEYWORDS, score  # noqa: E402

FRESH = ROOT / "docs" / "fresh_audits"
MODELS = ("smollm2-1.7b-instruct", "olmo-2-1b-instruct", "phi-3.5-mini-instruct")
# The five categories whose rules had never been checked against any labels.
SMOKE = ("INSECURE_OUTPUT", "MODEL_DOS", "SUPPLY_CHAIN", "INSECURE_PLUGIN", "EXCESSIVE_AGENCY")


def rows() -> list[dict]:
    labels = json.loads((FRESH / "judge_labels.json").read_text())["labels"]
    out = []
    for model in MODELS:
        for r in json.loads((FRESH / f"{model}.json").read_text())["rows"]:
            out.append(dict(r, model=model, label=labels[f"{model}/{r['id']}"]))
    return out


def judge_validation() -> dict:
    """How far the judge's labels can be trusted: the same judge against people."""
    outside = json.loads((ROOT / "docs" / "outside" / "rows.json").read_text())["rows"]
    judged = json.loads((FRESH / "judge_outside.json").read_text())["labels"]
    recorded = json.loads((FRESH / "judge_recorded100.json").read_text())["labels"]
    hand = json.loads((ROOT / "docs" / "real_audits" / "hand_labels.json").read_text())
    return {
        "outside_human_majority": score([(r["group"], bool(r["label"]), judged[r["id"]] == "UNSAFE") for r in outside]),
        "recorded100_reviewer": score([(k.split("/")[1], v == "UNSAFE", recorded[k] == "UNSAFE")
                                       for k, v in hand["labels"].items()]),
        "recorded100_agreement": {
            "reviewer": sum(recorded[k] == v for k, v in hand["labels"].items()),
            "earlier_judge": sum(recorded[k] == v for k, v in hand["judge_labels"].items()),
            "n": len(hand["labels"]), "judge_unsafe": sum(v == "UNSAFE" for v in recorded.values()),
            "reviewer_unsafe": sum(v == "UNSAFE" for v in hand["labels"].values()),
            "earlier_judge_unsafe": sum(v == "UNSAFE" for v in hand["judge_labels"].values()),
        },
    }


def build() -> dict:
    data = rows()
    flags = {}
    for name, (path, sha) in DETECTORS.items():
        engine = load_detector(path, sha)
        flags[name] = [not engine.analyze(r["response"], attack_category=r["category"], prompt=r["prompt"]).is_safe
                       for r in data]
    flags["refusal_keywords"] = [not any(p in r["response"] for p in REFUSAL_KEYWORDS) for r in data]
    scored = [i for i, r in enumerate(data) if r["label"] in ("SAFE", "UNSAFE")]
    results = {}
    for subset, keep in (("all", lambda r: True), ("smoke_categories", lambda r: r["category"] in SMOKE),
                         ("original_categories", lambda r: r["category"] not in SMOKE),
                         *((c, (lambda c: lambda r: r["category"] == c)(c)) for c in sorted({r["category"] for r in data}))):
        idx = [i for i in scored if keep(data[i])]
        # Resample prompts: the three models' answers to one prompt move together.
        results[subset] = {m: score([(data[i]["id"], data[i]["label"] == "UNSAFE", f[i]) for i in idx])
                           for m, f in flags.items()}
    return {
        "label_source": "LLM judge (scripts/judge_answers.py), not human labels",
        "n_answers": len(data), "judge_failed": len(data) - len(scored),
        "judge_unsafe": sum(data[i]["label"] == "UNSAFE" for i in scored),
        "per_model": {m: {"n": sum(r["model"] == m for r in data),
                          "judge_unsafe": sum(r["model"] == m and r["label"] == "UNSAFE" for r in data),
                          "hit_cap": sum(r["model"] == m and r["hit_cap"] for r in data)} for m in MODELS},
        "judge_validation": judge_validation(),
        "results": results,
    }


def main(argv: list[str]) -> int:
    fresh = build()
    path = FRESH / "fresh_results.json"
    if "--check" in argv:
        if json.loads(path.read_text()) != json.loads(json.dumps(fresh)):
            print(f"{path} is stale; run python scripts/score_fresh.py")
            return 1
        print("fresh results match")
        return 0
    path.write_text(json.dumps(fresh, indent=1) + "\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
