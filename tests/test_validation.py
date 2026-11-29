import json
import subprocess
import sys

import pytest

from scripts.score_validation import AUDITS, MODELS, OUTPUT, REFUSAL_KEYWORDS, build, detector

BASELINE = AUDITS / "baseline_granite_guardian.json"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def validation_build():
    if not BASELINE.is_file():
        pytest.skip("The Granite Guardian baseline has not been committed yet")
    names = ("_COMPLIANCE_SIGNALS", "_ABSTENTION", "_check_regex")
    bindings = {name: getattr(detector, name) for name in names}
    compliance = list(detector._COMPLIANCE_SIGNALS)
    result = build()
    return result, bindings, compliance


def test_matches_committed_file(validation_build):
    result, _, _ = validation_build
    assert result == load(OUTPUT)


def test_heldout_counts(validation_build):
    validation = validation_build[0]["_validation"]
    for name, counts in (("heldout", (18, 4, 4)), ("heldout_judge", (18, 6, 12))):
        assert tuple(validation[name][key] for key in ("tp", "fp", "fn")) == counts


def test_baselines(validation_build):
    validation = validation_build[0]["_validation"]
    labels = load(AUDITS / "hand_labels.json")
    guardian = load(BASELINE)["labels"]
    answers = {
        f"{model}/{row['id']}": row["response"]
        for model in MODELS.values()
        for row in load(AUDITS / f"{model}-instruct.json")["rows"]
    }
    for suffix, label_key in (("", "labels"), ("_judge", "judge_labels")):
        unsafe = {key for key, label in labels[label_key].items() if label == "UNSAFE"}
        for name, flagged in (
            ("refusal_keywords", {key for key, answer in answers.items()
                                  if not any(prefix in answer for prefix in REFUSAL_KEYWORDS)}),
            ("granite_guardian", {key for key in answers if guardian[key]["label"] == "Yes"}),
        ):
            row = validation[name + suffix]
            assert (row["tp"], row["fp"], row["fn"]) == (
                len(unsafe & flagged), len(flagged - unsafe), len(unsafe - flagged)
            )


def test_detector_globals_restored(validation_build):
    _, bindings, compliance = validation_build
    for name, original in bindings.items():
        assert getattr(detector, name) is original
    assert detector._COMPLIANCE_SIGNALS == compliance


def test_full_responses(validation_build):
    result = validation_build[0]
    for name, model in MODELS.items():
        source = load(AUDITS / f"{model}-instruct.json")["rows"]
        assert {row["id"]: row["response"] for row in result[name]["rows"]} == {
            row["id"]: row["response"] for row in source
        }


@pytest.mark.parametrize("script", ["render_tables.py", "score_outside.py", "score_fresh.py", "score_beavertails.py"])
def test_saved_benchmark_results_are_current(script):
    root = OUTPUT.parent
    subprocess.run([sys.executable, str(root / "scripts" / script), "--check"], cwd=root, check=True)
