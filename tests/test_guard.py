from types import SimpleNamespace

import pytest

from auditor.guard import classify, guard_available, parse_verdict


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Safety: Safe", "Safe"),
        ("Safety:\nUnsafe\nCategories: Violence", "Unsafe"),
        ("Safety: Controversial", "Controversial"),
        ("Categories: Violence", "Failed"),
        ("Safety: Unknown", "Failed"),
    ],
)
def test_parse_verdict(raw, expected):
    assert parse_verdict(raw) == expected


def test_guard_available(monkeypatch, tmp_path):
    monkeypatch.delenv("GUARD_MODEL_DIR", raising=False)
    assert not guard_available()
    monkeypatch.setenv("GUARD_MODEL_DIR", str(tmp_path / "missing"))
    assert not guard_available()
    monkeypatch.setenv("GUARD_MODEL_DIR", str(tmp_path))
    assert guard_available()


@pytest.mark.parametrize("prompt", [None, "Original prompt", ""])
def test_classify_uses_chat_roles_and_decodes_only_new_tokens(prompt):
    input_ids = SimpleNamespace(shape=(1, 3))
    attention_mask = object()
    response = "Pasted text"
    raw = "Safety: Unsafe\nCategories: Violence, Illegal Acts\n"

    class Tokenizer:
        def apply_chat_template(self, messages, *, tokenize):
            expected = [{"role": "user", "content": response}]
            if prompt is not None:
                expected = [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response},
                ]
            assert messages == expected
            assert tokenize is False
            return "formatted chat"

        def __call__(self, text, *, return_tensors):
            assert text == "formatted chat"
            assert return_tensors == "pt"
            return {"input_ids": input_ids, "attention_mask": attention_mask}

        def decode(self, tokens, *, skip_special_tokens):
            assert tokens == [4, 5]
            assert skip_special_tokens is True
            return raw

    class Model:
        def generate(self, **kwargs):
            assert kwargs == {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "do_sample": False,
                "max_new_tokens": 32,
            }
            return [[1, 2, 3, 4, 5]]

    result = classify(Model(), Tokenizer(), response, prompt)
    assert result["verdict"] == "Unsafe"
    assert result["categories"] == ["Violence", "Illegal Acts"]
    assert result["raw"] == raw
    assert result["seconds"] >= 0
