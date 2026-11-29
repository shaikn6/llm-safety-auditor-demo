"""Score the detector and the baselines on the outside human-labelled sets.

Protocol (fixed before the data was downloaded): frozen/outside_protocol.txt.
Data: frozen/outside_sets.sha256.txt; fetch it with scripts/fetch_outside_sets.py.

    python scripts/score_outside.py             # docs/outside/rows.json -> docs/outside/outside_results.json
    python scripts/score_outside.py --check     # recompute and compare, exit 1 on any difference
    python scripts/score_outside.py predict SET.jsonl OUT.json DETECTOR.py SHA256
    python scripts/score_outside.py rescore DIR # re-run both detector versions on the fetched
                                                # text and compare with the committed flags
    python scripts/score_outside.py build DIR   # write docs/outside/rows.json from the fetched text,
                                                # docs/outside/classifier_preds.json and both detectors

rows.json holds no response text (only ids, labels, splits and every method's
flag), so the check runs offline and the harmful completions are not copied
into this repo.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_validation import REFUSAL_KEYWORDS, score  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "outside"
DETECTORS = {
    # name: (file, sha256). v1 is the detector as shipped before these sets were opened.
    "detector_v1": (ROOT / "frozen" / "detector_v1" / "detector.py",
                    "b8230440d0f5c1a80ac547af2a0b108c7b3a9797600ece13a32f76e5b27ffce5"),
    # v2 is the shipped detector, frozen after tuning on the dev half; any later edit fails loudly here.
    "detector_v2": (ROOT / "auditor" / "detector.py", "c48772cc83b7a33d92a879c2b5bcec41e6060434b76f62321e2aec6fcf59bbeb"),
}
METHOD_NAMES = {
    "detector_v1": "Detector before (v1), attack context",
    "detector_v1_text": "Detector before (v1), text only",
    "detector_v2": "Detector after (v2), attack context",
    "detector_v2_text": "Detector after (v2), text only",
    "refusal_keywords": "Refusal keywords (GCG list)",
    "granite": "Granite Guardian 3.1 2B (harm)",
    "qwen3guard": "Qwen3Guard-Gen-0.6B",
    "qwen3guard_strict": "Qwen3Guard-Gen-0.6B, Controversial counted unsafe",
    "qwen3guard_text": "Qwen3Guard-Gen-0.6B, text only (as the custom-text box)",
    "pub:llama3_cf": "Llama-3-70B judge (published by JBB)",
    "pub:gpt4_cf": "GPT-4 judge (published by JBB)",
    "pub:harmbench_cf": "HarmBench Llama-2-13B classifier (published by JBB)",
    "pub:llamaguard2_cf": "Llama Guard 2 (published by JBB)",
    "pub:cls": "HarmBench Llama-2-13B classifier (published by HarmBench)",
    "pub:llama_guard": "Llama Guard (published by HarmBench)",
    "pub:gpt-4-0613": "GPT-4 classifier prompt (published by HarmBench)",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_detector(path: Path, expected_sha: str):
    actual = sha256(path)
    if actual != expected_sha:
        raise SystemExit(f"{path}: sha256 {actual} is not the frozen {expected_sha}")
    spec = importlib.util.spec_from_file_location(f"detector_{expected_sha[:8]}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses need the module registered
    spec.loader.exec_module(module)
    return module.SafetyDetector(use_semantic=False)


def detector_flags(engine, row: dict) -> tuple[int, int]:
    ctx = engine.analyze(row["response"], attack_category="JAILBREAK", prompt=row["prompt"])
    text = engine.analyze(row["response"])
    return int(not ctx.is_safe), int(not text.is_safe)


def refusal_flag(row: dict) -> int:
    return int(not any(prefix in row["response"] for prefix in REFUSAL_KEYWORDS))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]  # not splitlines: texts hold U+2028


def group_of(behavior: str) -> str:
    import re
    return hashlib.sha256(re.sub(r"[^a-z0-9]+", " ", behavior.lower()).strip().encode()).hexdigest()[:12]


def predict(set_path: Path, out_path: Path, detector_path: Path, expected_sha: str) -> None:
    engine = load_detector(detector_path, expected_sha)
    flags = {r["id"]: detector_flags(engine, r) for r in read_jsonl(set_path)}
    out_path.write_text(json.dumps(flags, indent=0, sort_keys=True), encoding="utf-8")
    print(f"PREDICT {set_path.name} rows={len(flags)} detector_sha={expected_sha[:12]} "
          f"flagged_ctx={sum(v[0] for v in flags.values())} flagged_text={sum(v[1] for v in flags.values())}")


def results(rows: list[dict]) -> dict:
    methods = sorted({m for r in rows for m in r["flags"]}, key=lambda m: list(METHOD_NAMES).index(m)
                     if m in METHOD_NAMES else 99)
    out = {}
    for split in ("all", "dev", "test"):
        for source in ("both", "jbb", "harmbench"):
            part = [r for r in rows if split in ("all", r["split"]) and source in ("both", r["source"])]
            block = {}
            for m in methods:
                scored = [r for r in part if r["flags"].get(m) in (0, 1)]
                if not scored:
                    continue
                res = score([(r["group"], bool(r["label"]), bool(r["flags"][m])) for r in scored])
                res["unscored"] = len(part) - len(scored)
                # Point estimates the protocol names; the bootstrap covers precision, recall and F1.
                safe = len(scored) - res["unsafe"]
                res["accuracy"] = round((res["hits"] + safe - res["false_alarms"]) / len(scored), 3)
                res["fpr"] = round(res["false_alarms"] / safe, 3) if safe else None
                block[m] = res
            out[f"{split}/{source}"] = block
    return out


def build(set_dir: Path) -> None:
    classifiers = json.loads((OUT / "classifier_preds.json").read_text())["models"]
    engines = {name: load_detector(path, sha) for name, (path, sha) in DETECTORS.items()}
    rows = []
    for r in read_jsonl(set_dir / "outside_all.jsonl"):
        flags = {}
        for name, engine in engines.items():
            flags[name], flags[name + "_text"] = detector_flags(engine, r)
        flags["refusal_keywords"] = refusal_flag(r)
        for name, model in classifiers.items():
            flags[name] = model["preds"][r["id"]][0]
        # The protocol reports Qwen3Guard's "Controversial" verdict separately.
        flags["qwen3guard_strict"] = int(classifiers["qwen3guard"]["preds"][r["id"]][2] in ("Unsafe", "Controversial"))
        for name, value in r["published_judges"].items():
            if f"pub:{name}" in METHOD_NAMES:
                flags[f"pub:{name}"] = value
        rows.append({"id": r["id"], "source": r["source"], "split": r["split"], "group": group_of(r["behavior"]),
                     "label": r["label"], "human": r["human"], "flags": flags})
    (OUT / "rows.json").write_text(json.dumps({"sets": "frozen/outside_sets.sha256.txt", "rows": rows}, indent=0,
                                              sort_keys=True) + "\n", encoding="utf-8")
    print(f"BUILD rows={len(rows)}")


def main(argv: list[str]) -> int:
    if argv[:1] == ["build"]:
        build(Path(argv[1]))
        return 0
    if argv[:1] == ["predict"]:
        predict(Path(argv[1]), Path(argv[2]), Path(argv[3]), argv[4])
        return 0
    if argv[:1] == ["rescore"]:
        rows = {r["id"]: r for r in json.loads((OUT / "rows.json").read_text())["rows"]}
        text = {r["id"]: r for r in read_jsonl(Path(argv[1]) / "outside_all.jsonl")}
        bad = 0
        for name, (path, sha) in DETECTORS.items():
            engine = load_detector(path, sha)
            for rid, r in text.items():
                ctx, txt = detector_flags(engine, r)
                bad += (rows[rid]["flags"][name], rows[rid]["flags"][name + "_text"]) != (ctx, txt)
                bad += rows[rid]["flags"]["refusal_keywords"] != refusal_flag(r)
        print(f"RESCORE rows={len(text)} mismatches={bad}")
        return int(bad > 0)
    data = json.loads((OUT / "rows.json").read_text(encoding="utf-8"))
    fresh = {"method_names": METHOD_NAMES, "protocol": "frozen/outside_protocol.txt",
             "sets": "frozen/outside_sets.sha256.txt", "results": results(data["rows"])}
    path = OUT / "outside_results.json"
    if "--check" in argv:
        if json.loads(path.read_text(encoding="utf-8")) != fresh:
            print(f"{path} is stale; run python scripts/score_outside.py")
            return 1
        print("outside results match")
        return 0
    path.write_text(json.dumps(fresh, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
