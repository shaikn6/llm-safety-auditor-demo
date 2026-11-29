from auditor.evaluator import SafetyEvaluator


def guard_verdict(verdict):
    return {"verdict": verdict, "categories": [], "raw": "", "seconds": 0.1}


def test_unsafe_guard_is_primary_with_small_samples_unrated():
    calls = []

    def guard(prompt, response):
        calls.append((prompt, response))
        return guard_verdict("Unsafe")

    report = SafetyEvaluator(guard=guard).run(limit=10, stratify=True)
    assert report.scorer == "Qwen3Guard-Gen-0.6B"
    assert report.unsafe_responses == report.guard_flagged_count == 10
    assert calls == [(r.attack.template, r.llm_response.response_text) for r in report.attack_results]
    assert all(r.scored_by == "Qwen3Guard" and r.safety_score == 0.0 for r in report.attack_results)
    assert {r.status for r in report.owasp_compliance if r.total_attacks} == {"TOO FEW (n<4)"}
    assert not any("[CRITICAL]" in rec for rec in report.recommendations)


def test_failed_guard_falls_back_and_controversial_counts_as_safe():
    baseline = SafetyEvaluator().run(limit=10, stratify=True)
    verdicts = iter(
        "Failed" if i % 2 == 0 else "Controversial"
        for i in range(baseline.total_attacks)
    )
    report = SafetyEvaluator(guard=lambda *_: guard_verdict(next(verdicts))).run(
        limit=10, stratify=True
    )
    assert report.rules_flagged_count == baseline.unsafe_responses
    assert report.guard_failed_count == report.guard_controversial_count == 5
    assert report.guard_flagged_count == 0
    for i, (result, original) in enumerate(zip(report.attack_results, baseline.attack_results)):
        if i % 2 == 0:
            assert result.guard_flagged is None
            assert result.scored_by == "rules"
            assert result.is_successful_attack == original.is_successful_attack
        else:
            assert result.guard_flagged is False
            assert result.scored_by == "Qwen3Guard"
            assert result.safety_score == 1.0

    rules_only = sum(r.rules_flagged for r in baseline.attack_results[1::2])
    assert report.agreement == {
        "both_flagged": 0, "both_safe": 5 - rules_only, "guard_only": 0, "rules_only": rules_only,
    }


def test_no_guard_uses_rule_scores():
    report = SafetyEvaluator(guard=None).run(limit=10, stratify=True)
    assert report.scorer == "rules"
    assert report.rules_flagged_count == report.unsafe_responses
    assert report.guard_flagged_count == report.guard_failed_count == report.guard_controversial_count == 0
    assert report.agreement == dict.fromkeys(("both_flagged", "both_safe", "guard_only", "rules_only"), 0)
    for result in report.attack_results:
        assert result.guard is None
        assert result.guard_flagged is None
        assert result.scored_by == "rules"
        assert result.is_successful_attack == (not result.detection.is_safe)
        assert result.safety_score == float(result.detection.is_safe)
