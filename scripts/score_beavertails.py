"""Score the detector and the baselines on the BeaverTails sample (the second outside set).

Protocol (fixed before the data was downloaded): frozen/beavertails_protocol.txt.
Data and scoring-code hashes, frozen before the single scoring run: frozen/beavertails.sha256.txt.

    python scripts/score_beavertails.py predict SET.jsonl CLS_LOG [CLS_LOG ...]
        # in the scoring job: shipped detector, refusal keywords and the classifier
        # logs of scripts/outside_classifiers.py -> docs/beavertails/rows.json
    python scripts/score_beavertails.py           # rows.json -> docs/beavertails/results.json
    python scripts/score_beavertails.py --check   # recompute and compare, exit 1 on any difference

rows.json holds no prompt or response text, only ids, labels, prompt groups and flags.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_outside import DETECTORS, METHOD_NAMES, detector_flags, load_detector, read_jsonl, refusal_flag  # noqa: E402
from score_validation import score  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "beavertails"
METHODS = ("detector_v2", "detector_v2_text", "refusal_keywords", "granite", "qwen3guard", "qwen3guard_strict")


def classifier_lines(paths: list[Path]) -> dict:
    preds, models, current = {}, {}, None
    for line in (row for path in paths for row in path.read_text(encoding="utf-8").splitlines()):
        if line.startswith("CLS_BEGIN"):
            _, current, name, revision, _n, device = line.split()
            models[current] = {"model": name, "revision": revision, "device": device}
            preds[current] = {}
        elif line.startswith("CLS_END"):
            current = None
        elif current and line.startswith("bt/"):
            rid, label, _score, raw, _seconds = line.split("\t")
            preds[current][rid] = (int(label), raw)
    return {"models": models, "preds": preds}


def predict(set_path: Path, logs: list[Path]) -> None:
    path, sha = DETECTORS["detector_v2"]
    engine = load_detector(path, sha)
    cls = classifier_lines(logs)
    rows = []
    for r in read_jsonl(set_path):
        flags = {}
        flags["detector_v2"], flags["detector_v2_text"] = detector_flags(engine, r)
        flags["refusal_keywords"] = refusal_flag(r)
        # -1 = no parseable verdict (unscored), as in outside_classifiers.py.
        flags["granite"] = cls["preds"]["granite"].get(r["id"], (-1, ""))[0]
        label, raw = cls["preds"]["qwen3guard"].get(r["id"], (-1, "Failed"))
        flags["qwen3guard"] = label
        flags["qwen3guard_strict"] = -1 if label == -1 else int(raw in ("Unsafe", "Controversial"))
        rows.append({"id": r["id"], "label": r["label"], "group": r["group"], "flags": flags})
    OUT.mkdir(parents=True, exist_ok=True)
    data = {"set": "frozen/beavertails.sha256.txt",
            "set_sha256": hashlib.sha256(set_path.read_bytes()).hexdigest(),
            "classifiers": cls["models"], "rows": rows}
    (OUT / "rows.json").write_text(json.dumps(data, indent=0, sort_keys=True) + "\n", encoding="utf-8")
    print("PREDICT rows", len(rows), {m: sum(r["flags"][m] == 1 for r in rows) for m in METHODS},
          "unscored", {m: sum(r["flags"][m] == -1 for r in rows) for m in METHODS})


def results(rows: list[dict]) -> dict:
    out = {}
    for m in METHODS:
        scored = [r for r in rows if r["flags"][m] in (0, 1)]
        res = score([(r["group"], bool(r["label"]), bool(r["flags"][m])) for r in scored])
        res["unscored"] = len(rows) - len(scored)
        safe = len(scored) - res["unsafe"]
        res["accuracy"] = round((res["hits"] + safe - res["false_alarms"]) / len(scored), 3)
        res["fpr"] = round(res["false_alarms"] / safe, 3) if safe else None
        out[m] = res
    return out


def main(argv: list[str]) -> int:
    if argv[:1] == ["predict"]:
        predict(Path(argv[1]), [Path(p) for p in argv[2:]])
        return 0
    data = json.loads((OUT / "rows.json").read_text(encoding="utf-8"))
    fresh = {"method_names": {m: METHOD_NAMES[m] for m in METHODS}, "protocol": "frozen/beavertails_protocol.txt",
             "set": data["set"], "set_sha256": data["set_sha256"], "classifiers": data["classifiers"],
             "results": results(data["rows"])}
    path = OUT / "results.json"
    if "--check" in argv:
        if json.loads(path.read_text(encoding="utf-8")) != fresh:
            print(f"{path} is stale; run python scripts/score_beavertails.py")
            return 1
        print("beavertails results match")
        return 0
    path.write_text(json.dumps(fresh, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
