"""Streamlit real-time web application for App Review Feature-Request Miner (AI-55)."""
import io
import json
import os
import sys
from typing import Any, Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import altair as alt
import pandas as pd
import streamlit as st

from src.evaluator import run_benchmark_evaluation
from src.groq_client import DEFAULT_GROQ_MODELS, GroqAPIError, GroqClient
from src.miner import (
    build_prioritized_backlog,
    classify_reviews,
    cluster_feature_requests,
    generate_markdown_report,
    generate_user_stories,
)
from src.preprocessor import detect_columns, preprocess_reviews

SAMPLE_CSV_PATH = os.path.join(BASE_DIR, "data", "sample_reviews.csv")
EDGE_CSV_PATH = os.path.join(BASE_DIR, "data", "edge_cases_reviews.csv")

st.set_page_config(
    page_title="AI-55 | App Review Feature-Request Miner",
    page_icon="⛏️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_env_or_secret_groq_key() -> str:
    env_key = os.environ.get("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        return ""


def _read_csv_safely(uploaded_file: Any) -> pd.DataFrame:
    raw_bytes = uploaded_file.getvalue()
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8", errors="replace")


def _parse_pasted_reviews(raw_text: str) -> pd.DataFrame:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    rows = []
    for idx, line in enumerate(lines, start=1):
        rating = 3
        text = line
        if "|" in line:
            parts = line.split("|", 1)
            try:
                rating = max(1, min(5, int(float(parts[0].strip()))))
                text = parts[1].strip()
            except ValueError:
                text = line
        rows.append(
            {
                "review_id": "LIVE-{:03d}".format(idx),
                "rating": rating,
                "platform": "Live Input",
                "review_text": text,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    st.title("App Review Feature-Request Miner (AI-55)")
    st.caption(
        "Problem Solved: Product teams waste hours manually reading noisy app reviews and miss high-impact feature requests buried alongside bugs and spam."
    )

    # --- Sidebar Configuration ---
    with st.sidebar:
        st.header("AI Engine & Real-Time Settings")
        default_key = _get_env_or_secret_groq_key()

        engine_choice = st.radio(
            "Execution Mode",
            options=[
                "Live Groq API (Real-Time LLM)",
                "Local Demo Engine (Offline Real-Time)",
            ],
            index=0 if default_key else 1,
            help="Use Live Groq API with your key for real-time LLM inference, or Local Demo Engine for instant offline testing.",
        )
        use_live_ai = engine_choice.startswith("Live Groq")

        api_key = st.text_input(
            "Groq API Key",
            value=default_key,
            type="password",
            placeholder="gsk_...",
            help="Stored only in your current browser session. Never written to disk.",
        )
        model_choice = st.selectbox("Groq Model", options=DEFAULT_GROQ_MODELS, index=0)

        if st.button("Test Groq Connection", use_container_width=True):
            if not api_key.strip():
                st.warning("Enter a Groq API key first, or switch to Local Demo Engine.")
            else:
                with st.spinner("Pinging Groq API in real time..."):
                    try:
                        ping = GroqClient(api_key=api_key, model=model_choice).test_connection()
                        st.success(
                            "Connected to {} in {} ms".format(ping["model"], ping["latency_ms"])
                        )
                    except GroqAPIError as exc:
                        st.error("Connection failed: {}".format(exc))

        st.divider()
        st.subheader("Responsible AI Guardrails")
        enable_pii = st.checkbox("Mask PII before AI calls (Email/Phone/URL/@)", value=True)
        enable_inj = st.checkbox("Filter Prompt-Injection Patterns", value=True)
        dedup_exact = st.checkbox("Deduplicate Exact Spam/Repeats", value=True)
        include_ux = st.checkbox("Include UX/Performance in Backlog", value=True)
        top_n_stories = st.slider("Top User Stories to Generate", min_value=1, max_value=10, value=5)

    # --- Data Source Selection ---
    st.subheader("1. Load App Reviews (Real-Time Input)")
    source_tab = st.radio(
        "Choose Input Source",
        options=[
            "Built-in Sample CSV (24 Reviews)",
            "Upload Custom CSV",
            "Edge-Cases & Adversarial CSV (10 Reviews)",
            "Live Paste Reviews",
        ],
        horizontal=True,
    )

    raw_df: Optional[pd.DataFrame] = None
    if source_tab == "Built-in Sample CSV (24 Reviews)":
        raw_df = pd.read_csv(SAMPLE_CSV_PATH)
    elif source_tab == "Edge-Cases & Adversarial CSV (10 Reviews)":
        raw_df = pd.read_csv(EDGE_CSV_PATH)
    elif source_tab == "Upload Custom CSV":
        uploaded = st.file_uploader("Upload an app reviews `.csv` file", type=["csv"])
        if uploaded is not None:
            raw_df = _read_csv_safely(uploaded)
        else:
            st.info("Upload a CSV containing at least a review text column (e.g., `review_text`).")
    else:
        default_paste = (
            "2 | Please add dark mode so I can read comfortably at night.\n"
            "1 | App crashes when exporting PDF on iOS, also wish there was offline mode!\n"
            "3 | Need CSV export for my weekly finance report. Contact me at user@example.com\n"
            "5 | Great app, works reliably every day!"
        )
        pasted_text = st.text_area(
            "Enter one review per line (optional `rating | review` format):",
            value=default_paste,
            height=130,
        )
        raw_df = _parse_pasted_reviews(pasted_text)

    if raw_df is None or raw_df.empty:
        st.stop()

    with st.expander("Preview Raw Input ({} rows)".format(len(raw_df)), expanded=False):
        st.dataframe(raw_df.head(20), use_container_width=True)

    # --- Column Mapping ---
    detected = detect_columns(raw_df)
    all_cols = list(raw_df.columns)
    none_cols = ["(None)"] + all_cols

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        default_rev_idx = all_cols.index(detected["review_text"]) if detected["review_text"] in all_cols else 0
        review_col = st.selectbox("Review Text Column *", options=all_cols, index=default_rev_idx)
    with c2:
        default_rat_idx = none_cols.index(detected["rating"]) if detected["rating"] in none_cols else 0
        rat_sel = st.selectbox("Rating Column", options=none_cols, index=default_rat_idx)
        rating_col = None if rat_sel == "(None)" else rat_sel
    with c3:
        default_id_idx = none_cols.index(detected["review_id"]) if detected["review_id"] in none_cols else 0
        id_sel = st.selectbox("Review ID Column", options=none_cols, index=default_id_idx)
        id_col = None if id_sel == "(None)" else id_sel
    with c4:
        default_src_idx = none_cols.index(detected["source"]) if detected["source"] in none_cols else 0
        src_sel = st.selectbox("Platform / Version Column", options=none_cols, index=default_src_idx)
        source_col = None if src_sel == "(None)" else src_sel

    run_clicked = st.button("Run Real-Time Feature Miner", type="primary", use_container_width=True)

    if run_clicked:
        if use_live_ai and not api_key.strip():
            st.error("Live Groq API mode is selected, but no Groq API Key was entered. Add a key in the sidebar or switch to Local Demo Engine.")
            st.stop()

        client = GroqClient(api_key=api_key, model=model_choice) if use_live_ai else None

        clean_df, prep_report = preprocess_reviews(
            raw_df,
            review_col=review_col,
            rating_col=rating_col,
            id_col=id_col,
            source_col=source_col,
            enable_pii_redaction=enable_pii,
            enable_injection_filter=enable_inj,
            deduplicate_exact=dedup_exact,
        )

        if clean_df.empty:
            st.warning("No valid non-empty reviews remained after preprocessing.")
            st.stop()

        progress_bar = st.progress(0.0)
        status_slot = st.empty()

        def _on_progress(done: int, total: int, msg: str) -> None:
            progress_bar.progress(min(1.0, done / float(max(1, total))))
            status_slot.caption(msg)

        classified_df, telemetry = classify_reviews(
            clean_df,
            client=client,
            use_live_ai=use_live_ai,
            on_progress=_on_progress,
        )

        status_slot.caption("Clustering feature requests into canonical themes...")
        clusters = cluster_feature_requests(
            classified_df,
            include_ux=include_ux,
            client=client,
            use_live_ai=use_live_ai,
        )

        status_slot.caption("Scoring prioritized backlog & generating Agile User Stories...")
        backlog_df = build_prioritized_backlog(classified_df, clusters)
        stories = generate_user_stories(
            backlog_df,
            top_n=top_n_stories,
            client=client,
            use_live_ai=use_live_ai,
        )
        md_report = generate_markdown_report(
            classified_df=classified_df,
            backlog_df=backlog_df,
            stories=stories,
            prep_report=prep_report,
            client=client,
            use_live_ai=use_live_ai,
        )

        progress_bar.empty()
        status_slot.empty()

        st.session_state["ai55_results"] = {
            "mode_label": "Live Groq ({})".format(model_choice) if use_live_ai else "Local Demo Engine",
            "prep_report": prep_report,
            "telemetry": telemetry,
            "classified_df": classified_df,
            "backlog_df": backlog_df,
            "stories": stories,
            "md_report": md_report,
        }

    # --- Display Results ---
    results = st.session_state.get("ai55_results")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Overview & Guardrails",
            "Classified Reviews",
            "Feature Clusters & Backlog",
            "User Stories & Exports",
            "Testing Lab (v1 vs v2)",
        ]
    )

    if not results:
        with tab1:
            st.info("Click **Run Real-Time Feature Miner** above to classify reviews, cluster feature requests, build the prioritized backlog, and generate User Stories.")
    else:
        prep = results["prep_report"]
        tel = results["telemetry"]
        cdf: pd.DataFrame = results["classified_df"]
        bdf: pd.DataFrame = results["backlog_df"]
        stories: List[Dict[str, Any]] = results["stories"]

        with tab1:
            st.success("Completed in **{}** mode".format(results["mode_label"]))
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Valid Reviews", prep["valid_rows"], delta="-{} dropped".format(prep["dropped_empty"] + prep["dropped_duplicates"]))
            m2.metric("Feature Requests", int((cdf["category"] == "Feature Request").sum()))
            m3.metric("Bugs Separated", int((cdf["category"] == "Bug Report").sum()))
            m4.metric("PII Redacted", prep["pii_total_items"])
            m5.metric("Avg Latency", "{} ms".format(tel["avg_latency_ms"]))
            m6.metric("Quote Grounding", "{}%".format(tel["grounding_pass_rate"]))

            if tel["api_failures"] > 0:
                st.warning(
                    "{} review(s) hit a Groq API error and automatically fell back to local classification.".format(
                        tel["api_failures"]
                    )
                )

            ch1, ch2 = st.columns(2)
            with ch1:
                st.markdown("**Review Category Distribution**")
                cat_df = cdf["category"].value_counts().reset_index()
                cat_df.columns = ["Category", "Count"]
                chart = (
                    alt.Chart(cat_df)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        x=alt.X("Count:Q"),
                        y=alt.Y("Category:N", sort="-x"),
                        color=alt.Color("Category:N", legend=None),
                        tooltip=["Category", "Count"],
                    )
                    .properties(height=240)
                )
                st.altair_chart(chart, use_container_width=True)

            with ch2:
                st.markdown("**Sentiment Breakdown**")
                sent_df = cdf["sentiment"].value_counts().reset_index()
                sent_df.columns = ["Sentiment", "Count"]
                s_chart = (
                    alt.Chart(sent_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("Sentiment:N"),
                        y=alt.Y("Count:Q"),
                        color=alt.Color(
                            "Sentiment:N",
                            scale=alt.Scale(
                                domain=["Positive", "Neutral", "Negative"],
                                range=["#2ca02c", "#7f7f7f", "#d62728"],
                            ),
                            legend=None,
                        ),
                        tooltip=["Sentiment", "Count"],
                    )
                    .properties(height=240)
                )
                st.altair_chart(s_chart, use_container_width=True)

            st.markdown("**Responsible AI Preprocessing Audit**")
            st.json(
                {
                    "raw_rows": prep["raw_rows"],
                    "valid_rows": prep["valid_rows"],
                    "dropped_empty_rows": prep["dropped_empty"],
                    "dropped_duplicate_rows": prep["dropped_duplicates"],
                    "pii_redacted": prep["pii_redacted"],
                    "prompt_injections_neutralized": prep["injection_flagged"],
                    "groq_total_tokens_used": tel["total_tokens"],
                }
            )

        with tab2:
            f1, f2, f3 = st.columns(3)
            with f1:
                cat_filter = st.multiselect(
                    "Filter Category",
                    options=sorted(cdf["category"].unique().tolist()),
                    default=sorted(cdf["category"].unique().tolist()),
                )
            with f2:
                urg_filter = st.multiselect(
                    "Filter Urgency",
                    options=["High", "Medium", "Low"],
                    default=["High", "Medium", "Low"],
                )
            with f3:
                kw = st.text_input("Search Review / Feature Keyword", value="")

            filtered = cdf[cdf["category"].isin(cat_filter) & cdf["urgency"].isin(urg_filter)]
            if kw.strip():
                low_kw = kw.strip().lower()
                filtered = filtered[
                    filtered["review_text"].str.lower().str.contains(low_kw, na=False)
                    | filtered["feature_title"].str.lower().str.contains(low_kw, na=False)
                ]

            st.dataframe(
                filtered[
                    [
                        "review_id",
                        "rating",
                        "category",
                        "sentiment",
                        "urgency",
                        "feature_title",
                        "evidence_quote",
                        "grounding_verified",
                        "api_status",
                        "latency_ms",
                    ]
                ],
                use_container_width=True,
            )

        with tab3:
            if bdf.empty:
                st.info("No Feature Request or UX/Performance items were detected in this dataset.")
            else:
                st.markdown("**Feature Priority Matrix (Score vs. Mentions)**")
                p_chart = (
                    alt.Chart(bdf)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        x=alt.X("priority_score:Q", title="Priority Score (0-100)"),
                        y=alt.Y("cluster_name:N", sort="-x", title="Feature Cluster"),
                        color=alt.Color("priority_tier:N", title="Tier"),
                        tooltip=["cluster_name", "priority_tier", "priority_score", "mentions", "avg_rating"],
                    )
                    .properties(height=max(200, min(420, 42 * len(bdf))))
                )
                st.altair_chart(p_chart, use_container_width=True)

                display_cols = [
                    "priority_tier",
                    "priority_score",
                    "cluster_name",
                    "mentions",
                    "high_urgency_mentions",
                    "avg_rating",
                    "review_ids",
                    "description",
                ]
                st.dataframe(bdf[display_cols], use_container_width=True)

                st.markdown("**Cluster Evidence Quotes (Anti-Hallucination Grounding)**")
                for _, crow in bdf.iterrows():
                    with st.expander(
                        "{} — {} (Score: {} | {} mentions)".format(
                            crow["priority_tier"], crow["cluster_name"], crow["priority_score"], crow["mentions"]
                        )
                    ):
                        st.write(crow["description"])
                        for q in crow["sample_quotes"]:
                            st.markdown('- *"{}"*'.format(q))

        with tab4:
            if not stories:
                st.info("No backlog items available to generate User Stories.")
            else:
                d1, d2, d3, d4 = st.columns(4)
                with d1:
                    st.download_button(
                        "Download Classified CSV",
                        data=cdf.to_csv(index=False).encode("utf-8"),
                        file_name="ai55_classified_reviews.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                with d2:
                    export_bdf = bdf.drop(columns=["sample_quotes"], errors="ignore")
                    st.download_button(
                        "Download Backlog CSV",
                        data=export_bdf.to_csv(index=False).encode("utf-8"),
                        file_name="ai55_prioritized_backlog.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                with d3:
                    st.download_button(
                        "Download Stories JSON",
                        data=json.dumps(stories, indent=2).encode("utf-8"),
                        file_name="ai55_user_stories.json",
                        mime="application/json",
                        use_container_width=True,
                    )
                with d4:
                    st.download_button(
                        "Download Full Report MD",
                        data=results["md_report"].encode("utf-8"),
                        file_name="ai55_backlog_report.md",
                        mime="text/markdown",
                        use_container_width=True,
                    )

                st.divider()
                for idx, st_item in enumerate(stories, start=1):
                    with st.container(border=True):
                        st.markdown(
                            "### {}. {} — `{}` (Score: {} | Effort: {})".format(
                                idx,
                                st_item["cluster_name"],
                                st_item["priority_tier"],
                                st_item["priority_score"],
                                st_item["estimated_effort"],
                            )
                        )
                        st.markdown("**User Story:** {}".format(st_item["user_story"]))
                        st.markdown("**Acceptance Criteria:**")
                        for ac in st_item["acceptance_criteria"]:
                            st.markdown("- {}".format(ac))
                        if st_item["evidence_quotes"]:
                            st.caption(
                                "Grounded Quotes ({}): {}".format(
                                    st_item["review_ids"],
                                    " | ".join('"{}"'.format(q) for q in st_item["evidence_quotes"]),
                                )
                            )

    # --- Tab 5: Always available for live benchmark testing ---
    with tab5:
        st.markdown(
            "Compare **Baseline Prompt (v1)** vs. **Improved Grounded Prompt + Guardrails (v2)** across 8 normal and adversarial test cases (mixed crash+feature, sarcasm, PII, prompt injection, emoji-only, UX lag)."
        )
        if st.button("Run v1 vs v2 Benchmark Evaluation", use_container_width=False):
            client = GroqClient(api_key=api_key, model=model_choice) if (use_live_ai and api_key.strip()) else None
            with st.spinner("Running 8-case benchmark suite..."):
                eval_res = run_benchmark_evaluation(
                    client=client,
                    use_live_ai=bool(use_live_ai and api_key.strip()),
                )
            st.session_state["ai55_eval"] = eval_res

        eval_res = st.session_state.get("ai55_eval")
        if eval_res:
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("v1 Accuracy", "{}%".format(eval_res["v1_accuracy_pct"]))
            e2.metric(
                "v2 Accuracy",
                "{}%".format(eval_res["v2_accuracy_pct"]),
                delta="+{}%".format(round(eval_res["v2_accuracy_pct"] - eval_res["v1_accuracy_pct"], 1)),
            )
            e3.metric(
                "JSON Parse Rate",
                "{}%".format(eval_res["v2_json_pct"]),
                delta="+{}% vs v1".format(round(eval_res["v2_json_pct"] - eval_res["v1_json_pct"], 1)),
            )
            e4.metric("Quote Grounding", "{}%".format(eval_res["v2_grounding_pct"]))
            st.dataframe(eval_res["details_df"], use_container_width=True)


if __name__ == "__main__":
    main()
