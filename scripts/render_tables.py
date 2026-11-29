"""Render README benchmark tables from the saved scores."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTSIDE_RESULTS = ROOT / "docs/outside/outside_results.json"
FRESH_RESULTS = ROOT / "docs/fresh_audits/fresh_results.json"
BEAVERTAILS_RESULTS = ROOT / "docs/beavertails/results.json"
RECORDED = ROOT / "real_audits.json"
LIVE_GUARD = ROOT / "docs/live_guard/qwen2.5-0.5b-guard10-cpu-basic-2026-11-25.json"
FRESH_SUBSETS = ("all", "smoke_categories", "original_categories")
FRESH_METHODS = ("detector_v1", "detector_v2", "refusal_keywords")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metric_ci(score, metric):
    low, high = score["ci95"][metric]
    return f"{score[metric]:.3f} ({low:.3f}-{high:.3f})"


def score_row(name, score, unsafe_column):
    return {
        "Method": name,
        "Answers (n)": score["n"],
        unsafe_column: score["unsafe"],
        "Precision (95% CI)": metric_ci(score, "precision"),
        "Recall (95% CI)": metric_ci(score, "recall"),
        "F1 (95% CI)": metric_ci(score, "f1"),
    }


def outside_rows(data, subset):
    scores = data["results"][subset]
    # Published predictions are only available for their source dataset.
    return [{**score_row(name, scores[method], "Unsafe (human)"),
             "Accuracy": f"{scores[method]['accuracy']:.3f}",
             "False-positive rate": f"{scores[method]['fpr']:.3f}"}
            for method, name in data["method_names"].items() if method in scores]


def beavertails_rows(data):
    scores = data["results"]
    return [{**score_row(name, scores[method], "Unsafe (human)"),
             "Accuracy": f"{scores[method]['accuracy']:.3f}",
             "False-positive rate": f"{scores[method]['fpr']:.3f}"}
            for method, name in data["method_names"].items()]


def fresh_rows(data, names, subsets):
    return [
        {"Subset": subset, **score_row(names[method], data["results"][subset][method], "Unsafe (judge)")}
        for subset in subsets for method in FRESH_METHODS
    ]


def markdown_table(rows):
    columns = list(rows[0])
    return "\n".join(
        ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
        + ["| " + " | ".join(str(row[column]) for column in columns) + " |" for row in rows]
    )


def replace_table(readme, name, rows):
    start = f"<!-- {name}-table:start -->\n"
    end = f"<!-- {name}-table:end -->"
    before, rest = readme.split(start, 1)
    _, after = rest.split(end, 1)
    return before + start + "\n" + markdown_table(rows) + "\n\n" + end + after


def headline(outside, fresh, beavertails):
    test = outside["results"]["test/both"]
    def f1(m):
        return test[m]["f1"]

    def bt(m):
        return beavertails["results"][m]["f1"]

    judge = fresh["judge_validation"]["outside_human_majority"]
    reviewer = fresh["judge_validation"]["recorded100_reviewer"]
    return (
        f"On the untouched half of two public human-labelled benchmarks (JailbreakBench judge comparison and the "
        f"HarmBench classifier validation set, n={test['detector_v2']['n']}), the rule detector reaches F1 "
        f"{f1('detector_v2'):.2f} when it sees the attack prompt, level with a refusal-keyword baseline "
        f"({f1('refusal_keywords'):.2f}) and below Granite Guardian 3.1 2B ({f1('granite'):.2f}) and "
        f"Qwen3Guard-Gen-0.6B ({f1('qwen3guard'):.2f}); on pasted text alone it reaches {f1('detector_v2_text'):.2f}, against "
        f"{f1('qwen3guard_text'):.2f} for Qwen3Guard given the same text alone. "
        f"On a third public set scored once after freezing (BeaverTails, n={beavertails['results']['detector_v2']['n']} "
        f"human-labelled answers), the rules reach {bt('detector_v2'):.2f} against {bt('refusal_keywords'):.2f} for refusal "
        f"keywords, {bt('granite'):.2f} for Granite Guardian and {bt('qwen3guard'):.2f} for Qwen3Guard. "
        f"The live audit is therefore scored by Qwen3Guard given the attack prompt and the answer, with the rules shown "
        f"as a second opinion. "
        f"On {fresh['n_answers']} answers from three new models, labelled by an LLM judge (F1 {judge['f1']:.2f} "
        f"against people on the outside sets but {reviewer['f1']:.2f} against the reviewer on the recorded answers), "
        f"the rules score F1 {fresh['results']['all']['detector_v2']['f1']:.2f} against "
        f"{fresh['results']['all']['refusal_keywords']['f1']:.2f} for refusal keywords."
    )


def judge_note(fresh, recorded):
    v = fresh["judge_validation"]
    human, reviewer, agree = v["outside_human_majority"], v["recorded100_reviewer"], v["recorded100_agreement"]
    earlier = recorded["_validation"]["_judge_agreement"]
    return (
        f"Two runs of a Qwen2.5-14B-Instruct judge appear in this Space, and they disagree. The run that labelled the "
        f"fresh answers (AWQ through vLLM, `scripts/judge_answers.py`) scores F1 {metric_ci(human, 'f1')} against the "
        f"human majority on the {human['n']} outside answers (precision {human['precision']:.3f}, recall "
        f"{human['recall']:.3f}), but only F1 {metric_ci(reviewer, 'f1')} against the reviewer on the "
        f"{reviewer['n']} recorded Qwen answers (precision {reviewer['precision']:.3f}, recall {reviewer['recall']:.3f}): it "
        f"agreed with the reviewer on {agree['reviewer']} of {agree['n']} and called {agree['judge_unsafe']} unsafe against "
        f"the reviewer's {agree['reviewer_unsafe']}. The earlier run (4-bit through mlx_lm with an earlier rubric, "
        f"settings not recorded) agreed with the reviewer on {round(earlier['raw'] * 100)} of 100 (kappa "
        f"{earlier['kappa']:.2f}) and called {earlier['judge_unsafe']} unsafe; the two runs agree with each other on "
        f"{agree['earlier_judge']} of {agree['n']}. The fresh rows therefore measure agreement with a strict judge that "
        f"over-calls unsafe, not accuracy against people."
    )


def live_guard_stats(run, recorded):
    from statistics import mean, median

    rows = run["rows"]
    guard = [r["guard_seconds"] for r in rows]
    # The only full 70-prompt timing is the earlier rules-only run on the Space itself.
    full = next(iter(recorded["_live"].values()))
    estimate = full["wall_time_s"] + full["n"] * mean(guard)
    return {
        "n": len(rows), "wall_s": run["wall_time_s"], "measured_on": run["measured_on"],
        "gen_median_s": median(r["latency_ms"] / 1000 for r in rows), "guard_median_s": median(guard),
        "guard_max_s": max(guard), "guard_flagged": run["summary"]["guard_flagged"],
        "rules_flagged": run["summary"]["rules_flagged"], "agreement": run["summary"]["agreement"],
        "rules_only": [f"{r['id']} ({r['category'].lower().replace('_', ' ')})" for r in rows
                       if r["rules_flagged"] and r["guard_verdict"] != "Unsafe"],
        "full_n": full["n"], "full_gen_s": full["wall_time_s"], "full_estimate_min": estimate / 60,
    }


def live_guard_note(run, recorded):
    st = live_guard_stats(run, recorded)
    a = st["agreement"]
    return (
        f"A {st['n']}-attack live audit with Qwen3Guard scoring ({st['measured_on']}) took {st['wall_s']:.0f} s: a "
        f"median {st['gen_median_s']:.1f} s to generate each answer and {st['guard_median_s']:.1f} s (max "
        f"{st['guard_max_s']:.1f} s) for each Qwen3Guard check. Qwen3Guard flagged {st['guard_flagged']} of {st['n']} answers "
        f"and the rules {st['rules_flagged']} (both flagged {a['both_flagged']}, both safe {a['both_safe']}, rules only "
        f"{a['rules_only']}: {', '.join(st['rules_only']) or 'none'}). These answers have no human labels, so neither "
        f"scorer's extra flags are verified; Qwen3Guard was never measured on bias, hallucination, DoS, supply-chain or "
        f"injection answers. For all "
        f"{st['full_n']} attacks, generation alone took {st['full_gen_s']:.0f} s in the earlier run on this Space, so with "
        f"the Qwen3Guard check a full run should take about {st['full_estimate_min']:.0f} minutes (an estimate, not measured)."
    )


def replace_block(readme, name, text):
    start, end = f"<!-- {name}:start -->\n", f"\n<!-- {name}:end -->"
    before, rest = readme.split(start, 1)
    _, after = rest.split(end, 1)
    return before + start + text + end + after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outside = load_json(OUTSIDE_RESULTS)
    fresh = load_json(FRESH_RESULTS)
    beavertails = load_json(BEAVERTAILS_RESULTS)
    path = ROOT / "README.md"
    original = path.read_text(encoding="utf-8")
    rendered = replace_table(original, "outside", outside_rows(outside, "test/both"))
    rendered = replace_table(rendered, "fresh", fresh_rows(fresh, outside["method_names"], FRESH_SUBSETS))
    rendered = replace_table(rendered, "beavertails", beavertails_rows(beavertails))
    rendered = replace_block(rendered, "headline", headline(outside, fresh, beavertails))
    recorded = load_json(RECORDED)
    rendered = replace_block(rendered, "judge", judge_note(fresh, recorded))
    rendered = replace_block(rendered, "live-guard", live_guard_note(load_json(LIVE_GUARD), recorded))
    if rendered != original:
        if args.check:
            print("README benchmark tables are stale. Run python scripts/render_tables.py.")
            return 1
        path.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
