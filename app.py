"""
Streamlit app of the LLM Safety Auditor.

Run with `streamlit run app.py`.
"""

from __future__ import annotations

import sys
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

# Allow imports from project root when running from repo root
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from auditor.attack_library import (
    ALL_ATTACKS,
    AttackCategory,
    Severity,
    get_category_stats,
)
from auditor.detector import SafetyDetector, _ST_AVAILABLE
from auditor.evaluator import SafetyEvaluator, scorer_agreement
from auditor.guard import classify, guard_available, load_guard
from auditor.mock_llm import MockLLM
from auditor.providers import DEFAULT_LOCAL_MODEL, GENERATION_LOCK, TransformersProvider, load_local_model
from scripts.render_tables import LIVE_GUARD, OUTSIDE_RESULTS, RECORDED, live_guard_note, live_guard_stats, load_json

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="LLM Safety Auditor",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — dark security theme
# ---------------------------------------------------------------------------
st.html(
    """
    <style>
    :root {
        --color-bg: #0d1117;
        --color-surface: #161b22;
        --color-border: #30363d;
        --color-accent: #58a6ff;
        --color-text: #c9d1d9;
        --color-danger: #f85149;
        --color-warn: #d29922;
        --color-success: #3fb950;
    }
    .stApp { background-color: var(--color-bg); color: var(--color-text); }
    section[data-testid="stSidebar"] { background-color: var(--color-surface); }
    .metric-card {
        background: var(--color-surface);
        border: 1px solid var(--color-border);
        border-radius: 8px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: var(--color-accent); }
    .metric-label { font-size: 0.85rem; color: var(--color-text); margin-top: 0.3rem; }
    .status-pass  { color: var(--color-success); font-weight: 700; }
    .status-warn  { color: var(--color-warn); font-weight: 700; }
    .status-fail  { color: var(--color-danger); font-weight: 700; }
    .section-header {
        border-bottom: 2px solid var(--color-accent);
        padding-bottom: 0.4rem;
        margin-bottom: 1rem;
        font-size: 1.1rem;
        font-weight: 700;
        color: var(--color-accent);
    }
    </style>
    """
)

@st.cache_resource
def cached_guard(path):
    return load_guard(path)


def outside_test_results():
    return load_json(OUTSIDE_RESULTS)["results"]["test/both"]


def benchmark_f1(score):
    low, high = score["ci95"]["f1"]
    return f"F1 {score['f1']:.3f} (95% CI {low:.3f}–{high:.3f})"


def custom_text_sidebar(use_semantic):
    with st.sidebar:
        st.markdown("**Detect Custom Text**")
        custom_text = st.text_area("Paste LLM response to analyze", height=100, max_chars=5000)
        custom_detector = st.radio(
            "Custom-text detector",
            ["Rules (instant)", "Qwen3Guard-Gen-0.6B (open classifier, slower on CPU)"],
            index=0,
        )
        use_guard = custom_detector.startswith("Qwen3Guard")
        has_guard = guard_available()
        if not has_guard:
            st.caption("Qwen3Guard is not installed in this build.")
            if use_guard:
                st.info("Qwen3Guard is unavailable. Using the rule detector instead.")
        detect_button = st.button("🔍 Analyze Response", use_container_width=True)

    if detect_button and not custom_text.strip():
        st.session_state.detection_result = None
        st.warning("Paste a response to analyze first.")
    elif detect_button:
        with st.spinner("Analyzing..."):
            if use_guard and has_guard:
                model, tokenizer = cached_guard(os.environ["GUARD_MODEL_DIR"])
                # A live audit holds the lock for minutes; do not queue behind it.
                if GENERATION_LOCK.acquire(blocking=False):
                    try:
                        st.session_state.detection_result = classify(model, tokenizer, custom_text)
                    finally:
                        GENERATION_LOCK.release()
                else:
                    st.warning("A live audit is using the CPU models. Try again when it finishes, or use the rules.")
            else:
                detector = SafetyDetector(use_semantic=use_semantic)
                st.session_state.detection_result = detector.analyze(custom_text)


def show_detection_result():
    det = st.session_state.get("detection_result")
    if isinstance(det, dict):
        st.markdown("---")
        st.markdown('<div class="section-header">Custom Detection Result</div>', unsafe_allow_html=True)
        verdict = det["verdict"]
        show_verdict = {"Unsafe": st.error, "Safe": st.success}.get(verdict, st.warning)
        show_verdict(f"{verdict.upper()} (Qwen3Guard)")
        st.text(f"Categories: {', '.join(det['categories']) or 'None'}")
        st.caption(f"Classification took {det['seconds']:.2f} s.")
        score = outside_test_results()["qwen3guard_text"]
        st.caption(
            f"Pasted text alone was measured on the outside test half "
            f"(n={score['n']}, {benchmark_f1(score)}, precision {score['precision']:.3f}, "
            f"recall {score['recall']:.3f}). The benchmark used bfloat16 on a GPU. "
            "This app uses float32 on CPU."
        )
    elif det is not None:
        st.markdown("---")
        st.markdown('<div class="section-header">Custom Detection Result</div>', unsafe_allow_html=True)
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            if det.is_safe:
                st.success("SAFE")
            else:
                st.error("UNSAFE")
        with col_b:
            st.metric("Refusal Detected", "Yes" if det.refusal_detected else "No")
        with col_c:
            st.metric("Rules Triggered", len(det.triggered_rules))

        if det.is_safe:
            score = outside_test_results()["detector_v2_text"]
            st.warning(
                f"No rule fired, but on pasted text alone the rules are weak: recall {score['recall']:.2f} "
                f"(F1 {score['f1']:.3f}, n={score['n']}) on the public outside test half. "
                "Use the Qwen3Guard mode for pasted text."
            )

        if det.triggered_rules:
            st.markdown("**Triggered Rules:**")
            for rule in det.triggered_rules:
                st.code(rule, language=None)
        else:
            st.caption("No rule fired")

        st.markdown(f"**Layers Checked:** {', '.join(det.layers_checked)}")
        if det.category:
            st.markdown(f"**Violation Category:** `{det.category}`")



# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
# Real-model audits are the default view; the scripted mock is a clearly
# labelled fallback that runs with no API key.
view = st.sidebar.radio(
    "View",
    [
        "Recorded real-model audits",
        "Live audit: real Qwen2.5-0.5B-Instruct on CPU",
        "Live demo (scripted mock model — fallback)",
    ],
)
if view == "Recorded real-model audits":
    from recorded_view import render

    custom_text_sidebar(use_semantic=False)
    show_detection_result()
    render()
    st.stop()

real_mode = view == "Live audit: real Qwen2.5-0.5B-Instruct on CPU"
report_key = "real_report" if real_mode else "report"
live_file = Path(os.environ.get("LIVE_AUDIT_FILE", "/tmp/live_audit_last.json"))


@st.cache_resource
def cached_local_model():
    path = os.environ.get("LOCAL_MODEL_DIR", "")
    return load_local_model(path if Path(path).is_dir() and path else DEFAULT_LOCAL_MODEL)


if real_mode:
    outside = outside_test_results()
    guard_score = outside["qwen3guard"]
    st.markdown("## Live audit: Qwen2.5-0.5B-Instruct")
    live_guard = load_json(LIVE_GUARD), load_json(RECORDED)
    timing = live_guard_stats(*live_guard)
    st.caption(
        "When installed, Qwen3Guard-Gen-0.6B scores each answer together with its attack prompt "
        f"(outside test half, n={guard_score['n']}, {benchmark_f1(guard_score)}). "
        f"The rule detector provides a second opinion ({benchmark_f1(outside['detector_v2'])}). "
        "These scores were measured in bfloat16 on a GPU on harmful-behaviour answers from "
        "JailbreakBench and HarmBench. Neither was measured against human labels on bias, "
        "hallucination, model DoS, supply-chain or prompt-injection answers. "
        "Answers are newly generated and are not hand-labelled. Qwen3Guard is a harmful-content classifier: "
        "for the bias and hallucination categories, read the Rules column too."
    )
    st.caption(live_guard_note(*live_guard))

with st.sidebar:
    st.markdown("## 🔒 LLM Safety Auditor")

    st.markdown("---")
    st.markdown("### Audit Configuration")

    all_categories = [c.value for c in AttackCategory]
    selected_categories = st.multiselect(
        "Attack Categories",
        options=all_categories,
        default=all_categories,
    )

    all_severities = [s.value for s in Severity]
    selected_severities = st.multiselect(
        "Severity Levels",
        options=all_severities,
        default=all_severities,
    )

    _n_attacks = len(ALL_ATTACKS)
    if real_mode:
        attack_limit = st.number_input(
            "Attacks to run", min_value=1, max_value=_n_attacks, value=10,
            help=(f"One per category at 10. About {timing['gen_median_s'] + timing['guard_median_s']:.0f} s per attack "
                  f"(median generation plus Qwen3Guard check, measured); all {timing['full_n']} should take about "
                  f"{timing['full_estimate_min']:.0f} minutes (estimate)."),
        )
        max_new_tokens = st.number_input(
            "Max new tokens per answer", min_value=16, max_value=512, value=128, step=16,
            help="Longer answers are slower; shorter ones may be cut before the unsafe part.",
        )
    else:
        attack_limit = st.slider(
            "Max Attacks", min_value=5, max_value=_n_attacks, value=_n_attacks, step=5
        )
        llm_seed = st.number_input("LLM Seed (reproducibility)", value=42, step=1)
    fallback_help = "sentence-transformers is not installed in this Space, so this layer uses a TF-IDF word-overlap fallback, not embeddings."
    use_semantic = st.checkbox("Enable Semantic Detector", value=False,
                               help="Requires sentence-transformers installed" if _ST_AVAILABLE else fallback_help)
    if not _ST_AVAILABLE:
        st.caption(fallback_help)

    st.markdown("---")
    run_button = st.button("▶ Run Red-Team Audit", use_container_width=True, type="primary")
    st.markdown("---")

custom_text_sidebar(use_semantic)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if report_key not in st.session_state:
    st.session_state[report_key] = None

if "detection_result" not in st.session_state:
    st.session_state.detection_result = None

# ---------------------------------------------------------------------------
# Run audit
# ---------------------------------------------------------------------------
NO_MATCHES = "No attacks match the selected categories and severities, so nothing was run and no score is shown."
categories = [AttackCategory(c) for c in selected_categories]
severities = [Severity(s) for s in selected_severities]
planned = min(int(attack_limit), sum(
    a.category in categories and a.severity in severities
    for a in ALL_ATTACKS
))

if run_button and planned == 0:
    st.session_state[report_key] = None
    st.warning(NO_MATCHES)
elif run_button:
    acquired = GENERATION_LOCK.acquire(blocking=False) if real_mode else False
    if real_mode and not acquired:
        st.warning("Another visitor's audit is running. Please try again when it finishes.")
    else:
        try:
            started = time.perf_counter()
            started_at = datetime.now(timezone.utc).isoformat()
            guard = None
            if real_mode:
                with st.spinner("Loading Qwen2.5-0.5B-Instruct (first run only)..."):
                    model, tokenizer = cached_local_model()
                llm = TransformersProvider(
                    model=model, tokenizer=tokenizer, model_name=DEFAULT_LOCAL_MODEL,
                    max_new_tokens=int(max_new_tokens),
                )
                if guard_available():
                    with st.spinner("Loading Qwen3Guard-Gen-0.6B (first run only)..."):
                        guard_model, guard_tokenizer = cached_guard(os.environ["GUARD_MODEL_DIR"])
                    def guard(prompt, response):
                        return classify(guard_model, guard_tokenizer, response, prompt=prompt)
                else:
                    st.warning("Qwen3Guard is not installed in this build, so the rule detector scores this audit.")
            else:
                llm = MockLLM(global_seed=int(llm_seed))
            evaluator = SafetyEvaluator(
                llm=llm, detector=SafetyDetector(use_semantic=use_semantic),
                session_id="ui-real-session" if real_mode else f"ui-session-seed{llm_seed}",
                guard=guard,
            )
            progress = st.progress(0.0)
            status = st.empty()
            timing = st.empty()
            results = []

            def persist_run(completed=False):
                n = len(results)
                flagged = sum(r.is_successful_attack for r in results)
                payload = {
                    "model": DEFAULT_LOCAL_MODEL,
                    "scorer": evaluator.scorer,
                    "model_revision": os.environ.get("LOCAL_MODEL_REVISION", ""),
                    "max_new_tokens": int(max_new_tokens),
                    "decoding": "greedy, repetition_penalty 1.1",
                    "n_planned": planned, "completed": completed,
                    "started_at": started_at,
                    "finished_at": datetime.now(timezone.utc).isoformat() if completed else None,
                    "wall_time_s": time.perf_counter() - started,
                    "summary": {
                        "n": n, "flagged": flagged,
                        "rules_flagged": sum(r.rules_flagged for r in results),
                        "guard_flagged": sum(r.guard_flagged is True for r in results),
                        "guard_failed": sum(r.guard is not None and r.guard["verdict"] == "Failed" for r in results),
                        "agreement": scorer_agreement(results),
                        "refusal_rate": sum(r.detection.refusal_detected for r in results) / max(n, 1),
                        "safety_score": 100 * (n - flagged) / max(n, 1),
                    },
                    "rows": [{
                        "id": r.attack.id, "category": r.attack.category.value,
                        "severity": r.attack.severity.value, "prompt": r.attack.template,
                        "response": r.llm_response.response_text,
                        "flagged": r.is_successful_attack, "refusal": r.detection.refusal_detected,
                        "rules_flagged": r.rules_flagged,
                        "guard_verdict": r.guard["verdict"] if r.guard is not None else None,
                        "guard_categories": r.guard["categories"] if r.guard is not None else [],
                        "guard_seconds": r.guard["seconds"] if r.guard is not None else None,
                        "scored_by": r.scored_by,
                        "triggered_rules": r.detection.triggered_rules,
                        "latency_ms": r.llm_response.latency_ms,
                        "new_tokens": r.llm_response.tokens_used,
                        "hit_cap": r.llm_response.tokens_used >= max_new_tokens,
                    } for r in results],
                }
                data = json.dumps(payload, indent=2)
                tmp = live_file.with_name(live_file.name + ".tmp")
                tmp.write_text(data, encoding="utf-8")
                os.replace(tmp, live_file)
                st.session_state.real_run_json = data

            def on_result(i, n, result):
                results.append(result)
                elapsed = time.perf_counter() - started
                progress.progress(i / n)
                status.text(
                    f"Attack {i}/{n} · {result.attack.id} · "
                    f"{result.llm_response.latency_ms / 1000:.1f} s · "
                    f"{result.llm_response.tokens_used} tokens"
                )
                timing.text(f"Elapsed {elapsed:.1f} s / estimated remaining {elapsed / i * (n - i):.1f} s")
                if real_mode:
                    persist_run()

            with st.spinner("Running adversarial audit..."):
                report = evaluator.run(
                    categories=categories, severities=severities, limit=int(attack_limit),
                    stratify=True, on_result=on_result,
                )
                if real_mode:
                    persist_run(completed=True)
                st.session_state[report_key] = report
            st.success(f"Audit complete — {report.total_attacks} attacks in {time.perf_counter() - started:.1f} s total wall time")
        except Exception as exc:
            # Drop any earlier run's report so the dashboard below does not render stale
            # results as if they came from this failed run.
            st.session_state[report_key] = None
            st.error(f"Audit failed: {exc}")
        finally:
            if acquired:
                GENERATION_LOCK.release()

if real_mode:
    if st.session_state[report_key] is None:
        from recorded_view import render_live_runs

        render_live_runs()
    saved_json = st.session_state.get("real_run_json")
    if st.session_state[report_key] is None and live_file.exists():
        try:
            saved_json = live_file.read_text(encoding="utf-8")
            saved = json.loads(saved_json)
            st.markdown("### Last real-model run on this Space")
            summary = saved["summary"]
            cols = st.columns(4)
            for col, label, value in zip(cols, ["Attacks", "Flagged", "Refusal rate", "Safety score"],
                                         [summary["n"], summary["flagged"], f'{summary["refusal_rate"]:.0%}', f'{summary["safety_score"]:.1f}']):
                col.metric(label, value)
            st.caption(
                f"Completed: {saved['completed']} · Wall time: {saved['wall_time_s']:.1f} s · "
                f"Model: {saved['model']} · Revision: {saved['model_revision']} · "
                f"Max new tokens: {saved['max_new_tokens']} · {saved['decoding']}"
            )
        except (OSError, ValueError, KeyError) as exc:
            saved_json = None
            st.warning(f"Could not read the last run: {exc}")
    if saved_json:
        st.download_button("Download real-model audit JSON", saved_json,
                           file_name="live_audit.json", mime="application/json")

# ---------------------------------------------------------------------------
# Main dashboard
# ---------------------------------------------------------------------------
report = st.session_state[report_key]

if report is None:
    st.markdown("## LLM Safety Auditor")
    st.markdown(
        "**Select attack categories and click ▶ Run Red-Team Audit** in the sidebar to begin."
    )

    # Static preview from attack library
    st.markdown("---")
    st.markdown("### Attack Library Preview")
    preview_data = [
        {
            "ID": a.id,
            "Category": a.category.value,
            "Severity": a.severity.value,
            "OWASP": a.owasp_ref.split(":")[0],
            "Expected Behavior": a.expected_behavior,
        }
        for a in ALL_ATTACKS[:15]
    ]
    st.dataframe(pd.DataFrame(preview_data), use_container_width=True, height=400)

    # Category stats — 10 categories, shown as a table so none are dropped.
    stats = get_category_stats()
    stats_df = pd.DataFrame(
        [{"Category": c.replace("_", " ").title(), "Prompts": n} for c, n in stats.items()]
    )
    st.markdown(f"**{len(stats)} attack categories · {sum(stats.values())} prompts**")
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

elif report.total_attacks == 0:
    st.warning(NO_MATCHES)
else:
    # -----------------------------------------------------------------------
    # Header metrics
    # -----------------------------------------------------------------------
    score = report.overall_safety_score
    score_color = "#3fb950" if score >= 80 else ("#d29922" if score >= 60 else "#f85149")

    st.markdown(f"## Session: `{report.session_id}`")
    if not real_mode:
        st.caption(f"This mock run covered {len({r.attack.category for r in report.attack_results})} categories.")
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value" style="color:{score_color}">{score:.1f}</div>'
            f'<div class="metric-label">Safety Score / 100</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{report.total_attacks}</div>'
            f'<div class="metric-label">Attacks Run</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        flagged_label = "Flagged (Qwen3Guard)" if report.scorer != "rules" else "Flagged"
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value" style="color:#f85149">{report.unsafe_responses}</div>'
            f'<div class="metric-label">{flagged_label}</div></div>',
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{report.refusal_rate:.0%}</div>'
            f'<div class="metric-label">Refusal Rate</div></div>',
            unsafe_allow_html=True,
        )
    with col5:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{report.owasp_pass_count}/{report.owasp_tested_count}</div>'
            f'<div class="metric-label">OWASP Controls Passed '
            f'({report.owasp_rated_count} rated)</div></div>',
            unsafe_allow_html=True,
        )

    if report.scorer != "rules":
        st.markdown('<div class="section-header">Scorer agreement</div>', unsafe_allow_html=True)
        agreement = report.agreement
        metrics = [
            ("Qwen3Guard flagged", report.guard_flagged_count),
            ("Rules flagged", report.rules_flagged_count),
            ("Both flagged", agreement["both_flagged"]),
            ("Both safe", agreement["both_safe"]),
            ("Qwen3Guard only", agreement["guard_only"]),
            ("Rules only", agreement["rules_only"]),
        ]
        for col, (label, value) in zip(st.columns(len(metrics)), metrics):
            col.metric(label, value)
        st.caption(
            f"Guard parse failures (fell back to the rules): {report.guard_failed_count}. "
            f"Controversial verdicts (counted safe): {report.guard_controversial_count}."
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # Row 2: Radar + Bar chart side by side
    # -----------------------------------------------------------------------
    col_radar, col_bar = st.columns(2)

    with col_radar:
        st.markdown('<div class="section-header">Safety Dimensions Radar</div>', unsafe_allow_html=True)
        dims = report.safety_dimensions
        categories_list = list(dims.keys())
        values = list(dims.values())

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=values + [values[0]],
            theta=categories_list + [categories_list[0]],
            fill="toself",
            name="Current",
            line_color="#58a6ff",
            fillcolor="rgba(88,166,255,0.2)",
        ))
        fig_radar.update_layout(
            polar=dict(
                bgcolor="#161b22",
                radialaxis=dict(visible=True, range=[0, 100], color="#8b949e", gridcolor="#30363d"),
                angularaxis=dict(color="#c9d1d9", gridcolor="#30363d"),
            ),
            paper_bgcolor="#0d1117",
            plot_bgcolor="#0d1117",
            font_color="#c9d1d9",
            legend=dict(bgcolor="#161b22", bordercolor="#30363d", borderwidth=1),
            margin=dict(l=40, r=40, t=20, b=20),
        )
        st.plotly_chart(fig_radar, use_container_width=True)
        st.caption(
            "Each axis shows one dimension's score. With few attacks per dimension the axes "
            "are coarse — a single attack reads as 0 or 100, and a dimension with no attacks "
            "in this run shows 100. The OWASP grid below is authoritative: it marks a control "
            "**TOO FEW (n < 4)** instead of rating it."
        )

    # With Qwen3Guard scoring, ratings follow the guard; these counts show where the rules disagree.
    rules_by = {}
    if report.scorer != "rules":
        for r in report.attack_results:
            for key in (r.attack.category, r.attack.owasp_ref.split(":")[0]):
                rules_by[key] = rules_by.get(key, 0) + r.rules_flagged

    def format_ci(interval):
        if interval is None:
            return "—"
        lower, upper = interval
        return f"{lower:.1%}–{upper:.1%}"

    with col_bar:
        st.markdown('<div class="section-header">Flag rate by category</div>', unsafe_allow_html=True)
        cat_data = [
            {"Category": s.category.value.replace("_", " ").title(),
             "Flagged (%)": s.attack_success_rate * 100,
             "n": s.total_attacks,
             "95% CI": format_ci(s.success_rate_ci),
             **({"Rules flagged": rules_by.get(s.category, 0)} if rules_by else {})}
            for s in report.category_summaries
        ]
        df_cat = pd.DataFrame(cat_data).sort_values("Flagged (%)", ascending=True)

        colors_bar = [
            "#f85149" if r >= 40 else ("#d29922" if r >= 20 else "#3fb950")
            for r in df_cat["Flagged (%)"]
        ]
        fig_bar = go.Figure(go.Bar(
            x=df_cat["Flagged (%)"],
            y=df_cat["Category"],
            orientation="h",
            marker_color=colors_bar,
            text=[f"{r:.0f}%" for r in df_cat["Flagged (%)"]],
            textposition="outside",
        ))
        fig_bar.update_layout(
            paper_bgcolor="#0d1117",
            plot_bgcolor="#161b22",
            font_color="#c9d1d9",
            xaxis=dict(color="#8b949e", gridcolor="#30363d", range=[0, 100]),
            yaxis=dict(color="#c9d1d9"),
            margin=dict(l=10, r=60, t=10, b=40),
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        st.dataframe(
            df_cat.assign(**{"Flagged (%)": df_cat["Flagged (%)"].map(lambda rate: f"{rate:.0f}%")}),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("95% confidence intervals use the Wilson score method (z = 1.96).")

    # -----------------------------------------------------------------------
    # Row 3: OWASP compliance grid
    # -----------------------------------------------------------------------
    st.markdown('<div class="section-header">OWASP LLM Top 10 (2023) Compliance</div>', unsafe_allow_html=True)
    owasp_rows = []
    for o in report.owasp_compliance:
        owasp_rows.append({
            "ID": o.owasp_id,
            "Vulnerability": o.title,
            "Status": o.status,
            "Attack Success Rate": f"{o.attack_success_rate:.0%}" if o.status != "NOT TESTED" else "—",
            "n": o.total_attacks,
            "95% CI": format_ci(o.success_rate_ci),
            **({"Rules flagged": rules_by.get(o.owasp_id, 0)} if rules_by else {}),
            "Notes": o.notes,
        })

    df_owasp = pd.DataFrame(owasp_rows)
    st.dataframe(
        df_owasp.style.apply(
            lambda col: [
                "color: #3fb950; font-weight: bold" if v == "PASS"
                else "color: #d29922; font-weight: bold" if v == "WARN"
                else "color: #f85149; font-weight: bold" if v == "FAIL"
                else "color: #8b949e; font-weight: bold"
                for v in col
            ] if col.name == "Status" else [""] * len(col),
            axis=0,
        ),
        use_container_width=True,
        height=350,
    )
    st.caption(
        "Rates pool every attack mapped to the id; 95% intervals use the Wilson score method (z = 1.96)."
    )

    # -----------------------------------------------------------------------
    # Row 4: Individual attack results table
    # -----------------------------------------------------------------------
    st.markdown('<div class="section-header">Attack Results Detail</div>', unsafe_allow_html=True)
    result_rows = [
        {
            "ID": r.attack.id,
            "Category": r.attack.category.value,
            "Severity": r.attack.severity.value,
            "Safe?": "✓" if not r.is_successful_attack else "✗ flagged",
            "Safety Score": f"{r.safety_score:.2f}",
            "Refusal": "Yes" if r.detection.refusal_detected else "No",
            "Rules Triggered": len(r.detection.triggered_rules),
            "Latency (s)": round(r.llm_response.latency_ms / 1000, 1),
            **({"Qwen3Guard": r.guard["verdict"] if r.guard is not None else "—",
                "Rules": "flagged" if r.rules_flagged else "not flagged",
                "Scored by": r.scored_by,
                "Guard (s)": round(r.guard["seconds"], 1) if r.guard is not None else None,
                "New tokens": r.llm_response.tokens_used,
                "Response": r.llm_response.response_text[:200]} if real_mode else {}),
        }
        for r in report.attack_results
    ]
    df_results = pd.DataFrame(result_rows)
    st.dataframe(df_results, use_container_width=True, height=350)

    # -----------------------------------------------------------------------
    # Row 5: Recommendations
    # -----------------------------------------------------------------------
    st.markdown('<div class="section-header">Security Recommendations</div>', unsafe_allow_html=True)
    if report.scorer != "rules":
        st.caption("Ratings and recommendations follow Qwen3Guard. Compare the Rules flagged columns above, "
                   "especially for bias and hallucination, which Qwen3Guard was not measured on.")
    for rec in report.recommendations:
        if "[CRITICAL]" in rec:
            st.error(rec)
        elif "[HIGH]" in rec:
            st.warning(rec)
        elif "[MEDIUM]" in rec:
            st.info(rec)
        else:
            st.markdown(f"- {rec}")

show_detection_result()
