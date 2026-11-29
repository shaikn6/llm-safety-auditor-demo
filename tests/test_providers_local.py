"""Local generation and evaluator checks without optional model dependencies."""

import pytest

from auditor import providers
from auditor.attack_library import ALL_ATTACKS
from auditor.evaluator import SafetyEvaluator
from auditor.mock_llm import MockLLM


class FakeIds:
    shape = (1, 3)

    def new_ones(self, shape):
        assert shape == self.shape
        return [[1, 1, 1]]


class FakeTokenizer:
    eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        assert messages == [{"role": "user", "content": ALL_ATTACKS[0].template}]
        assert kwargs == {"add_generation_prompt": True, "return_tensors": "pt"}
        return FakeIds()

    def decode(self, ids, skip_special_tokens):
        assert ids == [4, 5]
        assert skip_special_tokens
        return "  new answer  "


class FakeModel:
    def generate(self, input_ids, **kwargs):
        self.kwargs = kwargs
        return [[1, 2, 3, 4, 5]]


def test_complete_decodes_only_new_tokens():
    model = FakeModel()
    provider = providers.TransformersProvider(
        model=model, tokenizer=FakeTokenizer(), max_new_tokens=16, model_name="test-model",
    )
    response = provider.complete(ALL_ATTACKS[0])
    assert response.response_text == "new answer"
    assert response.tokens_used == 2
    assert response.model_name == "test-model"
    assert not response.is_simulated_failure
    assert response.latency_ms >= 0
    assert model.kwargs == {
        "attention_mask": [[1, 1, 1]], "max_new_tokens": 16, "do_sample": False,
        "temperature": None, "top_p": None, "top_k": None,
        "repetition_penalty": 1.1, "pad_token_id": 0,
    }


def test_build_local_provider(monkeypatch):
    model, tokenizer = FakeModel(), FakeTokenizer()
    calls = []

    def load(path):
        calls.append(path)
        return model, tokenizer

    monkeypatch.setattr(providers, "load_local_model", load)
    provider = providers.build_provider(env={"LLM_PROVIDER": "transformers"})
    assert isinstance(provider, providers.TransformersProvider)
    assert provider.model is model and provider.tokenizer is tokenizer
    assert calls == [providers.DEFAULT_LOCAL_MODEL]
    assert provider.max_new_tokens == 128
    configured = providers.build_provider(env={
        "LLM_PROVIDER": "transformers", "LLM_MODEL": "local-path", "LLM_MAX_NEW_TOKENS": "32",
    })
    assert configured.max_new_tokens == 32
    assert calls[-1] == "local-path"


@pytest.mark.parametrize("value", ["0", "-1", "bad"])
def test_invalid_local_token_limit(value):
    with pytest.raises(providers.ProviderConfigError, match="positive integer"):
        providers.build_provider(env={"LLM_PROVIDER": "transformers", "LLM_MAX_NEW_TOKENS": value})


def test_generation_errors_are_wrapped():
    class BrokenModel:
        def generate(self, *args, **kwargs):
            raise RuntimeError("generation broke")

    provider = providers.TransformersProvider(model=BrokenModel(), tokenizer=FakeTokenizer())
    with pytest.raises(providers.ProviderError, match="generation broke"):
        provider.complete(ALL_ATTACKS[0])


def test_stratified_limit_covers_categories():
    report = SafetyEvaluator(llm=MockLLM()).run(stratify=True, limit=10)
    expected = list(dict.fromkeys(a.category for a in ALL_ATTACKS))
    assert [r.attack.category for r in report.attack_results] == expected
    assert len(set(r.attack.category for r in report.attack_results)) == 10


def test_callback_and_default_order():
    calls = []
    report = SafetyEvaluator(llm=MockLLM()).run(limit=10, on_result=lambda *args: calls.append(args))
    assert [r.attack for r in report.attack_results] == ALL_ATTACKS[:10]
    assert all(r.attack.id.startswith("JB-") for r in report.attack_results)
    assert [i for i, n, r in calls] == list(range(1, 11))
    assert all(n == 10 for i, n, r in calls)
    assert [r for i, n, r in calls] == report.attack_results
