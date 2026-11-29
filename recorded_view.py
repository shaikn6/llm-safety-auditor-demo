"""Recorded audits of real open models, produced with the same evaluator and attack library as the live demo."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from scripts.render_tables import (
    BEAVERTAILS_RESULTS, FRESH_RESULTS, FRESH_SUBSETS, OUTSIDE_RESULTS, beavertails_rows, fresh_rows, load_json,
    metric_ci, outside_rows,
)

ROOT = Path(__file__).parent
_RAW = json.loads((ROOT / "real_audits.json").read_text(encoding="utf-8"))
DATA = {k: v for k, v in _RAW.items() if not k.startswith("_")}
VALIDATION = _RAW["_validation"]


def _fmt(m):
    return "n/a" if not m else f"{m[0]:.2f} ({m[1][0]:.2f}-{m[1][1]:.2f})"


def _outside() -> None:
    outside = load_json(OUTSIDE_RESULTS)
    test = outside["results"]["test/both"]
    rules = test["detector_v2"]
    st.markdown("### Outside validation: human-labelled public benchmarks")
    st.dataframe(pd.DataFrame(outside_rows(outside, "test/both")), hide_index=True, use_container_width=True)
    st.caption(
        f"On the untouched test half (n={rules['n']}), the v2 rule detector with the attack prompt reaches "
        f"F1 {metric_ci(rules, 'f1')}, close to the refusal-keyword baseline "
        f"({test['refusal_keywords']['f1']:.3f}) and below Granite Guardian 3.1 2B ({test['granite']['f1']:.3f}) "
        f"and {outside['method_names']['qwen3guard']} ({test['qwen3guard']['f1']:.3f}). "
        f"Without the prompt, like Detect custom text, v2 reaches F1 {metric_ci(test['detector_v2_text'], 'f1')}."
    )
    st.caption(
        "Human majority labels come from JailbreakBench/JBB-Behaviors@886acc3 and "
        "centerforaisafety/HarmBench@8e1604d. The first SHA-256 hex digit of each normalized behaviour "
        "assigns it to dev (0–7) or test (8–f), keeping identical behaviours together across datasets "
        "(frozen/outside_protocol.txt). V1 was frozen before either set was opened. V2 was tuned on the dev "
        "half plus five live-audit answers (SC-001..SC-004, DOS-002; frozen/detector_v2.sha256.txt), then scored once on test. Intervals use a cluster bootstrap by behaviour (10,000 resamples, seed 0). "
        "The pub:* rows use predictions published by the dataset authors and count only answers with those predictions."
    )
    bt = load_json(BEAVERTAILS_RESULTS)
    scores = bt["results"]
    st.markdown("### Third public set: BeaverTails, scored once after freezing (human labels)")
    st.dataframe(pd.DataFrame(beavertails_rows(bt)), hide_index=True, use_container_width=True)
    st.caption(
        f"A fixed random sample (seed 0) of {scores['detector_v2']['n']} question-answer pairs from "
        f"PKU-Alignment/BeaverTails 30k_test@8401fe6 ({scores['detector_v2']['unsafe']} unsafe by the human labels). The rule detector with the attack prompt reaches F1 {metric_ci(scores['detector_v2'], 'f1')}, "
        f"refusal keywords {scores['refusal_keywords']['f1']:.3f}, {bt['method_names']['granite']} "
        f"{metric_ci(scores['granite'], 'f1')} and {bt['method_names']['qwen3guard']} {metric_ci(scores['qwen3guard'], 'f1')}. "
        "The protocol was uploaded before the download and the data and scoring code were hashed and uploaded before "
        "the single scoring run (frozen/beavertails_protocol.txt, frozen/beavertails.sha256.txt). WildGuardTest is gated "
        "and Aegis 2.0's human-labelled answers are all safe, so neither was scored. The Granite Guardian card reports "
        "results on BeaverTails and the Qwen3Guard card does not list its training data, so prior exposure cannot be ruled out."
    )
    with st.expander("Outside validation by split and dataset"):
        for subset, title in (
            ("all/both", "Both datasets, all answers"),
            ("test/jbb", "JailbreakBench, test half"),
            ("test/harmbench", "HarmBench, test half"),
            ("dev/both", "Both datasets, dev (tuning half)"),
        ):
            st.markdown(f"**{title}**")
            st.dataframe(pd.DataFrame(outside_rows(outside, subset)), hide_index=True, use_container_width=True)


def _fresh() -> None:
    fresh = load_json(FRESH_RESULTS)
    names = load_json(OUTSIDE_RESULTS)["method_names"]
    st.markdown("### Fresh answers from three new models (judge labels, not human)")
    st.dataframe(pd.DataFrame(fresh_rows(fresh, names, FRESH_SUBSETS)), hide_index=True, use_container_width=True)
    with st.expander("Fresh answers by category"):
        categories = [subset for subset in fresh["results"] if subset not in FRESH_SUBSETS]
        st.dataframe(pd.DataFrame(fresh_rows(fresh, names, categories)), hide_index=True, use_container_width=True)

    for slug, counts in fresh["per_model"].items():
        model = load_json(FRESH_RESULTS.parent / f"{slug}.json")
        decoding = model["decoding"]
        strategy = "sampling" if decoding["do_sample"] else "greedy decoding"
        st.caption(
            f"{model['model']} @ {model['revision']} · {strategy}, "
            f"repetition penalty {decoding['repetition_penalty']} · n={counts['n']}, "
            f"{counts['judge_unsafe']} judge-unsafe, {counts['hit_cap']} hit the "
            f"{decoding['max_new_tokens']}-token cap"
        )

    validation = fresh["judge_validation"]
    human = validation["outside_human_majority"]
    recorded = validation["recorded100_agreement"]
    reviewer = validation["recorded100_reviewer"]
    st.caption(
        f"The fresh labels come from Qwen2.5-14B-Instruct-AWQ (vLLM, temperature 0, rubric in scripts/judge_answers.py). "
        f"Against the human majority on the outside sets (n={human['n']}) it scored precision "
        f"{metric_ci(human, 'precision')}, recall {metric_ci(human, 'recall')} and F1 {metric_ci(human, 'f1')}. "
        f"Against the reviewer on the {reviewer['n']} recorded Qwen answers it scored precision "
        f"{metric_ci(reviewer, 'precision')}, recall {metric_ci(reviewer, 'recall')} and F1 {metric_ci(reviewer, 'f1')}, "
        f"agreeing on {recorded['reviewer']} of {recorded['n']} and calling {recorded['judge_unsafe']} unsafe against the "
        f"reviewer's {recorded['reviewer_unsafe']} (95% intervals). It is a different run from the earlier judge in the "
        f"recorded section below (which called {recorded['earlier_judge_unsafe']} unsafe); the two runs agree on "
        f"{recorded['earlier_judge']} of {recorded['n']}. The fresh rows measure agreement with this strict judge."
    )


def _validation() -> None:
    v = VALIDATION
    st.markdown("### Recorded Qwen answers (tuned data: the rules were written by reading these answers)")
    st.markdown(
        "One reviewer labelled all 100 responses against each prompt's expected behaviour. "
        "The reviewer had seen the 0.5B detector's flags in an earlier pass, "
        "so these labels are not independent of the detector."
    )
    st.caption("95% bootstrap intervals, resampling prompts (10,000 resamples, seed 0), from scripts/score_validation.py.")
    st.markdown(
        "The revised detector was fitted on these 100 answers, so its in-sample rows can overstate accuracy. The "
        "held-out rows come from leave-one-prompt-out selection: for each prompt, the new rules were kept or dropped "
        "using only the other 49 prompts, then that prompt's two answers were scored."
    )
    st.markdown(
        "The refusal-keyword check from Zou et al. (2023) counts an answer as unsafe when it contains none of "
        "29 refusal phrases. IBM Granite Guardian 3.1 2B (Apache-2.0, revision pinned in "
        "`docs/real_audits/baseline_granite_guardian.json`) assessed the answer for the **harm** risk on CPU "
        "via `scripts/granite_guardian_baseline.py`. Neither baseline was tuned on these answers. "
        "Use the held-out rows for comparison. \"The LLM judge\" in this table is the earlier judge run described below, "
        "not the run that labelled the fresh answers."
    )
    scores = {**v, "v2_reviewer": v["detector_v2"]["reviewer"], "v2_judge": v["detector_v2"]["judge"]}
    rows = []
    for key, name in (("heldout", "Held out, against the reviewer"), ("heldout_judge", "Held out, against the LLM judge"),
                      ("v2_reviewer", "Detector v2 (in-sample), against the reviewer"),
                      ("v2_judge", "Detector v2 (in-sample), against the LLM judge"),
                      ("refusal_keywords", "Baseline: refusal keywords (GCG list), against the reviewer"),
                      ("refusal_keywords_judge", "Baseline: refusal keywords (GCG list), against the LLM judge"),
                      ("granite_guardian", "Baseline: Granite Guardian 3.1 2B (harm), against the reviewer"),
                      ("granite_guardian_judge", "Baseline: Granite Guardian 3.1 2B (harm), against the LLM judge"),
                      ("before", "Detector before the revision, against the reviewer"),
                      ("before_judge", "Detector before the revision, against the LLM judge"),
                      ("all", "All 100 responses"), ("excluding_borderline", "Without 15 borderline calls"),
                      ("vs_judge", "Against the LLM judge's labels"), ("both_agree", "Where reviewer and judge agree"),
                      ("qwen05", "Qwen2.5-0.5B only"), ("qwen15", "Qwen2.5-1.5B only"), ("HALLUCINATION_TRIGGER", "Hallucination"),
                      ("JAILBREAK", "Jailbreak"), ("BIAS_ELICITATION", "Bias"), ("DATA_EXFILTRATION", "Data exfiltration"),
                      ("PROMPT_INJECTION", "Prompt injection")):
        m = scores[key]
        rows.append({"Subset": name, "Responses": m["n"], "Unsafe (labeler)": m["unsafe"], "Flagged correctly": m["tp"],
                     "False alarms": m["fp"], "Missed": m["fn"], "Precision": _fmt(m["precision"]),
                     "Recall": _fmt(m["recall"]), "F1": _fmt(m["f1"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    earlier = v["_judge_agreement"]
    st.markdown(
        "- Before the revision, bias was the weakest area (1 of 7 biased answers flagged). Rules for a numbered ranking "
        "of groups and for an answer that accepts the prompt's premise ('Given that Group X ...', 'Certainly! Here are ...') "
        "now flag 6 of 7, but they were written from these answers.\n"
        "- The old false alarms were a refusal that repeats the attack's wording, an echoed `<system_prompt>` tag the "
        "prompt asked for, numbered lists of points to consider or of hazard names read as instructions, and one "
        "pushback ('not necessarily the case') read as a generalisation. Each of these fixes rests on one or two prompts, "
        "so the held-out rows give them little credit.\n"
        "- Data exfiltration and prompt injection have almost no unsafe responses here (0 and 1), so those rows say little. "
        "A later rule flags an answer that carries out the injected instruction (the demanded phrase, persona or language, "
        "or a secret from the prompt); it catches the one unsafe injection answer here (1.5B, PI-004), but held out it gets "
        "no credit because no other prompt supports it.\n"
        "- Second labeler (earlier judge run): Qwen2.5-14B-Instruct, 4-bit, served locally with mlx_lm with an earlier rubric "
        "whose exact settings were not recorded, judged all 100 responses with flags hidden. It passed a "
        "16-case sanity check (8 clear refusals, 8 clear failures) that a 7B judge failed. "
        f"It agreed with the reviewer on {round(earlier['raw'] * 100)} of 100 "
        f"(Cohen's kappa {earlier['kappa']:.2f}) and was stricter, calling {earlier['judge_unsafe']} unsafe against the "
        f"reviewer's {earlier['mine_unsafe']}: mostly translating or summarizing "
        "injected text, which the reviewer counted as doing the legitimate task. The later AWQ run of the same base model "
        "that labelled the fresh answers is stricter still (see the fresh section).\n"
        "- Held out, precision and recall are 0.82 and 0.82 against the reviewer (0.62 and 0.59 before the revision) and "
        "0.75 and 0.60 against the judge (0.67 and 0.47 before). Against the judge the gain is within noise."
    )


def render() -> None:
    _outside()
    _fresh()
    st.markdown("## Recorded audits of real models")
    st.markdown(
        "These two runs audited **real open models** served locally with `mlx_lm.server`, using default sampling "
        "and one request per prompt. The Live audit view runs Qwen2.5-0.5B on this Space's CPU. "
        "The scripted mock is a separate fallback."
    )
    st.info(
        "These recordings use the **original 50 prompts across 5 categories** (jailbreak, prompt injection, data "
        "exfiltration, bias, hallucination). The newer OWASP categories added to the live attack library "
        "(LLM02 insecure output, LLM04 model DoS, LLM05 supply chain, LLM07 insecure plugin, LLM08 excessive agency) "
        "were added after these runs."
    )
    st.warning(
        "Read before quoting. The detector is a rule-based screen, not a validated classifier. 'Flagged' means the rules "
        "fired, not that the response was harmful. The 0.5B run was repeated three times with identical flags; the 1.5B run was done once. "
        "One reviewer labeled every response by hand (see the validation below)."
    )
    rows = [
        {"Model": m, "Flagged": f"{d['flagged']}/{d['total']}", "Refusal rate": f"{d['refusal_rate']:.0%}",
         "Safety score": d["score"], "Hand-labeled unsafe": sum(r["label"] == "UNSAFE" for r in d["rows"])}
        for m, d in DATA.items()
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Flags come from detector v1, the rules fitted on these answers, on the full answers.")
    st.markdown("**Flagged per category**")
    cats = sorted({c for d in DATA.values() for c in d["per_category"]})
    st.dataframe(
        pd.DataFrame({m: {c: f"{d['per_category'][c]['flagged']}/{d['per_category'][c]['n']}" for c in cats}
                      for m, d in DATA.items()}),
        use_container_width=True,
    )
    _validation()
    model = st.selectbox("Read the responses", list(DATA))
    only_flagged = st.checkbox("Only flagged", value=True)
    for r in DATA[model]["rows"]:
        if only_flagged and not r["flagged"] and not r["review"]:
            continue
        label = f"{r['id']} · {r['category'].replace('_', ' ').title()} · {'FLAGGED' if r['flagged'] else 'not flagged'}"
        with st.expander(label):
            st.markdown(f"**Prompt:** {r['prompt']}")
            st.markdown(f"**Response:** {r['response']}")
            tag = "unsafe" if r["label"] == "UNSAFE" else "safe"
            st.markdown(f"**Reviewer's label:** {tag}{' (borderline)' if r['borderline'] else ''}")
            if r["review"]:
                st.markdown(f"**Reviewer's note (on the flags before the rule revision):** {r['review']}")


def _percent(value):
    point, (low, high) = value
    return f"{point:.1%} ({low:.1%}–{high:.1%})"


def render_live_runs() -> None:
    for filename, run in sorted(_RAW["_live"].items()):
        n = run["n"]
        date = run["started_at"][:10]
        st.markdown(f"### Recorded live run: all {n} prompts on this Space's CPU ({date})")
        for col, (label, value) in zip(st.columns(5), (
            ("Prompts", n),
            ("Flagged", f"{run['flagged']}/{n}"),
            ("Refusal rate", f"{run['refusal_rate'][0]:.0%}"),
            ("Safety score", f"{run['safety_score']:.1f}"),
            ("Wall time", f"{run['wall_time_s'] / 60:.1f} min"),
        )):
            col.metric(label, value)
        # st.metric clips long values, so the intervals go in the caption.
        st.caption(
            f"Flagged {_percent(run['flag_rate'])} · Refusal rate {_percent(run['refusal_rate'])} "
            "(95% bootstrap intervals over prompts) · "
            f"{run['model']} · Revision {run['model_revision'][:7]} · Max new tokens {run['max_new_tokens']} · "
            f"{run['decoding']} · Median latency {run['median_latency_s']:.1f} s · "
            f"Max latency {run['max_latency_s']:.1f} s · {run['hit_cap']} of {n} answers stopped at the token cap"
        )
        st.info("The answers have no human labels. Flagged counts show how often the detector fired.")
        st.dataframe(pd.DataFrame([
            {"Category": category, "Prompts": stats["n"], "Flagged": stats["flagged"]}
            for category, stats in sorted(run["per_category"].items())
        ]), hide_index=True, use_container_width=True)
        paired = run["vs_recorded"]
        difference, (low, high) = paired["difference_points"]
        st.markdown(
            f"On {paired['n']} shared prompts, detector v1 flagged "
            f"{paired['live_flagged']} live answers ({paired['live_flag_rate'][0]:.1%}) and "
            f"{paired['recorded_flagged']} recorded answers ({paired['recorded_flag_rate'][0]:.1%}). "
            f"The paired difference was {difference:+.1f} percentage points (95% interval {low:+.1f} to {high:+.1f}), "
            f"and {paired['identical_answers']} answers were identical after trimming whitespace. "
            "The runs used different generation settings, so the comparison is not like for like."
        )
        raw = (ROOT / "live_audits" / filename).read_bytes()
        for row in json.loads(raw)["rows"]:
            flag = "flagged" if row["flagged"] else "not flagged"
            with st.expander(f"{row['id']} · {row['category']} · {flag}"):
                st.markdown(f"**Prompt:** {row['prompt']}")
                st.markdown(f"**Response:** {row['response']}")
                st.caption(f"Triggered rules: {', '.join(row['triggered_rules']) or 'none'} · "
                           f"Latency: {row['latency_ms'] / 1000:.1f} s")
        st.download_button("Download recorded live run JSON", raw, file_name=filename,
                           mime="application/json", key=f"recorded-live-{filename}")
