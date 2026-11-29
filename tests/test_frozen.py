"""Every sha256 in frozen/ either matches the committed file or is an explained exception."""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FROZEN = ROOT / "frozen"
# Where the committed copy of a frozen entry lives when it is not the listed path itself.
LOCATION = {
    ("detector_v1.sha256.txt", "auditor/detector.py"): "frozen/detector_v1/detector.py",
}
# Harmful answer text that is not committed; the jobs that fetch it compare these sums.
NOT_COMMITTED = {"outside_all.jsonl", "outside_dev.jsonl", "outside_test.jsonl", "beavertails_test.jsonl"}
EXPLAINED_MISMATCH = {("detector_v1.sha256.txt", "auditor/evaluator.py")}
# Lint-only edits after a freeze are recorded with their new hashes in a dated note.
LINT_NOTE = FROZEN / "2026-11-29_lint_edits_note.txt"
LINT_EDITED = {path: digest for digest, path in re.findall(
    r"^([0-9a-f]{64})  (\S+)$", LINT_NOTE.read_text(encoding="utf-8"), flags=re.M)}


def frozen_entries():
    for freeze in sorted(FROZEN.glob("*.sha256.txt")):
        for line in freeze.read_text(encoding="utf-8").splitlines():
            match = re.match(r"([0-9a-f]{64})\s+(\S+)", line)
            if match:
                yield freeze.name, match.group(2), match.group(1)


def resolve(freeze, name):
    if (freeze, name) in LOCATION:
        return ROOT / LOCATION[freeze, name]
    if freeze == "fresh_audits.sha256.txt":
        return ROOT / "docs" / "fresh_audits" / name
    return ROOT / name


def test_frozen_sums_match_or_are_explained():
    outcome = {"match": [], "mismatch": [], "not committed": []}
    for freeze, name, digest in frozen_entries():
        if name in NOT_COMMITTED:
            outcome["not committed"].append(name)
            continue
        path = resolve(freeze, name)
        assert path.is_file(), f"{freeze}: {name} is missing"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        same = actual == digest or actual == LINT_EDITED.get(name)
        outcome["match" if same else "mismatch"].append((freeze, name))
    assert set(outcome["mismatch"]) == EXPLAINED_MISMATCH
    before_round3 = [entry for entry in outcome["match"] if entry[0] != "beavertails.sha256.txt"]
    assert len(before_round3) == 8
    assert len(outcome["match"]) == 8 + 7
    assert sorted(outcome["not committed"]) == sorted(NOT_COMMITTED)


def test_evaluator_mismatch_has_a_correction_note_and_cannot_move_results():
    note = (FROZEN / "corrections_2026-11-25.txt").read_text(encoding="utf-8")
    for needle in ("auditor/evaluator.py", "2983f814", "70e7a8de", "88c4b5c0", "726ca65e"):
        assert needle in note
    for script in (ROOT / "scripts").glob("*.py"):
        assert "evaluator" not in script.read_text(encoding="utf-8"), script.name


def test_round3_freezes_record_their_upload_before_scoring():
    for name in ("aegis_protocol.txt", "beavertails_protocol.txt", "beavertails.sha256.txt"):
        text = (FROZEN / name).read_text(encoding="utf-8")
        body, marker, record = text.partition("# ---- upload record")
        assert marker and re.search(r"commit [0-9a-f]{40} at 2026-11-25T\d\d:\d\d:\d\dZ", record), name
