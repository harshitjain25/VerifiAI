"""
VerifiAI — Streamlit Frontend

Renders the full fact-checking report from PipelineResult.
"""

import sys
import os

# Ensure project root is on the path when running via `streamlit run app/main.py`
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import logging
import time

import streamlit as st

logging.basicConfig(level=logging.INFO)

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VerifiAI — Fact Checker",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
.verdict-supports  { color: #22c55e; font-weight: 700; }
.verdict-refutes   { color: #ef4444; font-weight: 700; }
.verdict-nei       { color: #f59e0b; font-weight: 700; }
.verdict-contested { color: #8b5cf6; font-weight: 700; }
.claim-card {
    background: #1e293b;
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 12px;
    border-left: 4px solid #334155;
}
.citation-link { font-size: 0.85rem; }
.score-label-high   { color: #22c55e; }
.score-label-medium { color: #f59e0b; }
.score-label-low    { color: #ef4444; }
</style>
""", unsafe_allow_html=True)


# ─── Helpers ──────────────────────────────────────────────────────────────────

VERDICT_ICONS = {
    "SUPPORTS": "✅",
    "REFUTES": "❌",
    "NOT_ENOUGH_INFO": "🤷",
    "CONTESTED": "⚔️",
}

VERDICT_CSS = {
    "SUPPORTS": "verdict-supports",
    "REFUTES": "verdict-refutes",
    "NOT_ENOUGH_INFO": "verdict-nei",
    "CONTESTED": "verdict-contested",
}

RISK_ICONS = {
    "low": "🟢",
    "medium": "🟡",
    "high": "🔴",
}


def render_gauge(score: float, label: str):
    """Render a plotly gauge chart for the credibility score."""
    import plotly.graph_objects as go

    if label == "HIGH":
        color = "#22c55e"
    elif label == "MEDIUM":
        color = "#f59e0b"
    else:
        color = "#ef4444"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": "/100", "font": {"size": 32, "color": color}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94a3b8"},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "#1e293b",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40], "color": "#450a0a"},
                {"range": [40, 70], "color": "#451a03"},
                {"range": [70, 100], "color": "#052e16"},
            ],
            "threshold": {
                "line": {"color": color, "width": 4},
                "thickness": 0.75,
                "value": score,
            },
        },
        title={"text": f"Credibility Score", "font": {"size": 18, "color": "#94a3b8"}},
    ))

    fig.update_layout(
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        font={"color": "#e2e8f0"},
        height=260,
        margin={"t": 50, "b": 10, "l": 20, "r": 20},
    )
    st.plotly_chart(fig, use_container_width=True)


def render_manipulation_meter(score: float, risk_level: str):
    """Render a simple progress bar for the manipulation risk meter."""
    icon = RISK_ICONS.get(risk_level, "🟡")
    st.markdown(f"**Manipulation Risk** {icon} `{risk_level.upper()}`")
    st.progress(score, text=f"{score * 100:.0f}% manipulation signals detected")


def export_pdf(result) -> bytes:
    """Generate a PDF report from the pipeline result."""
    try:
        from fpdf import FPDF

        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 20)
        pdf.cell(0, 12, "VerifiAI Fact-Check Report", ln=True, align="C")
        pdf.ln(4)

        pdf.set_font("Helvetica", "", 11)
        pdf.cell(0, 8, f"Credibility Score: {result.credibility_score.normalized_score}/100 ({result.credibility_score.label.value})", ln=True)
        pdf.cell(0, 8, f"Run time: {result.run_metadata.run_duration_seconds}s | Model: {result.run_metadata.llm_model}", ln=True)
        pdf.ln(4)

        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 10, "Original Text", ln=True)
        pdf.set_font("Helvetica", "", 10)
        # Wrap text
        pdf.multi_cell(0, 6, result.processed_input.original_text[:1500])
        pdf.ln(4)

        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 10, "Claims & Verdicts", ln=True)

        for vr in result.verification_results:
            pdf.set_font("Helvetica", "B", 11)
            icon = VERDICT_ICONS.get(vr.verdict.value, "?")
            pdf.multi_cell(0, 7, f"{icon} [{vr.verdict.value}] {vr.claim_text}")
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 6, f"Confidence: {vr.confidence:.0%} | {vr.explanation}")
            for c in vr.citations[:2]:
                pdf.set_font("Helvetica", "I", 9)
                pdf.multi_cell(0, 5, f"  Source: {c.source_name} — {c.url}")
            pdf.ln(3)

        return bytes(pdf.output())
    except Exception as e:
        return b""


# ─── Main App ─────────────────────────────────────────────────────────────────

def main():
    # Header
    st.title("🔍 VerifiAI")
    st.markdown("**AI-powered fact checker.** Paste any text — tweet, WhatsApp forward, news article — and get a credibility report.")
    st.divider()

    # Input section
    with st.form("input_form"):
        user_text = st.text_area(
            "Paste text to fact-check",
            height=180,
            placeholder="e.g. 'Scientists discovered that drinking lemon water every morning kills cancer cells. WHO confirms this. Share before deleted!'",
        )
        col1, col2 = st.columns([1, 4])
        with col1:
            submitted = st.form_submit_button("🔍 Check Facts", type="primary", use_container_width=True)
        with col2:
            st.caption("Processing time: ~15-30 seconds depending on number of claims")

    if not submitted:
        _render_how_it_works()
        return

    if not user_text or not user_text.strip():
        st.warning("Please paste some text to fact-check.")
        return

    # Run pipeline
    with st.spinner("Running VerifiAI pipeline..."):
        try:
            from pipeline import run_pipeline
            result = run_pipeline(user_text.strip())
        except Exception as e:
            st.error(f"Pipeline error: {str(e)}")
            st.exception(e)
            return

    # ── Results ───────────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Results")

    # Top summary row
    col_gauge, col_summary = st.columns([1, 2])

    with col_gauge:
        render_gauge(result.credibility_score.normalized_score, result.credibility_score.label.value)

    with col_summary:
        st.markdown("### Summary")
        bd = result.credibility_score.breakdown
        total = bd.supports_count + bd.refutes_count + bd.not_enough_info_count + bd.contested_count

        label_css = {
            "HIGH": "score-label-high",
            "MEDIUM": "score-label-medium",
            "LOW": "score-label-low",
        }.get(result.credibility_score.label.value, "")

        st.markdown(
            f'<span class="{label_css}" style="font-size:1.4rem;font-weight:700;">'
            f'{result.credibility_score.label.value} Credibility</span>',
            unsafe_allow_html=True,
        )

        cols = st.columns(4)
        cols[0].metric("✅ Supported", bd.supports_count)
        cols[1].metric("❌ Refuted", bd.refutes_count)
        cols[2].metric("🤷 No Info", bd.not_enough_info_count)
        cols[3].metric("⚔️ Contested", bd.contested_count)

        st.caption(
            f"Analyzed **{total} claim(s)** from {result.processed_input.word_count} words "
            f"in {result.run_metadata.run_duration_seconds}s using {result.run_metadata.llm_model}"
        )

    # Manipulation meter
    st.divider()
    col_bias, col_flags = st.columns([1, 2])

    with col_bias:
        render_manipulation_meter(
            result.bias_report.manipulation_score,
            result.bias_report.risk_level.value,
        )

    with col_flags:
        if result.bias_report.flags:
            st.markdown("**Detected Signals:**")
            for flag in result.bias_report.flags:
                with st.expander(f"⚠️ {flag.flag_type.replace('_', ' ').title()}"):
                    st.write(flag.description)
                    if flag.flagged_text:
                        st.code(flag.flagged_text)
        else:
            st.success("No manipulation signals detected in the text.")

    # Claim-by-claim table
    st.divider()
    st.subheader(f"Claims ({len(result.verification_results)})")

    for i, vr in enumerate(result.verification_results, 1):
        verdict_icon = VERDICT_ICONS.get(vr.verdict.value, "?")
        verdict_css = VERDICT_CSS.get(vr.verdict.value, "")

        with st.expander(
            f"{verdict_icon} Claim {i}: {vr.claim_text[:90]}{'...' if len(vr.claim_text) > 90 else ''}",
            expanded=(i <= 3),  # auto-expand first 3
        ):
            col_v, col_c = st.columns([2, 1])
            with col_v:
                st.markdown(
                    f'<span class="{verdict_css}" style="font-size:1.1rem;">{verdict_icon} {vr.verdict.value}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"**Full claim:** {vr.claim_text}")
                st.markdown(f"**Explanation:** {vr.explanation}")

            with col_c:
                st.metric("Confidence", f"{vr.confidence:.0%}")
                st.caption(f"Type: {vr.claim_type.value} | Importance: {vr.importance.value}")
                if vr.is_contested:
                    st.warning("⚔️ Contested — sources conflict")

            if vr.citations:
                st.markdown("**Citations:**")
                for cit in vr.citations:
                    source_display = cit.source_name or "Source"
                    st.markdown(
                        f'<span class="citation-link">📎 <a href="{cit.url}" target="_blank">{source_display}</a></span>',
                        unsafe_allow_html=True,
                    )
                    if cit.snippet:
                        st.caption(f'"{cit.snippet[:200]}..."' if len(cit.snippet) > 200 else f'"{cit.snippet}"')
            else:
                st.caption("No citations available for this claim.")

    # ── Export ────────────────────────────────────────────────────────────────
    st.divider()
    col_dl, col_meta = st.columns([1, 3])

    with col_dl:
        pdf_bytes = export_pdf(result)
        if pdf_bytes:
            st.download_button(
                label="📥 Download PDF Report",
                data=pdf_bytes,
                file_name="verifiai_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        else:
            st.caption("PDF export unavailable (fpdf2 not installed)")

    with col_meta:
        with st.expander("Pipeline Metadata"):
            st.json({
                "llm_model": result.run_metadata.llm_model,
                "embedding_model": result.run_metadata.embedding_model,
                "search_provider": result.run_metadata.search_provider,
                "total_claims": result.run_metadata.total_claims,
                "total_evidence_chunks": result.run_metadata.total_evidence_chunks,
                "run_duration_seconds": result.run_metadata.run_duration_seconds,
                "timestamp": result.run_metadata.timestamp,
                "language_detected": result.processed_input.language,
                "input_truncated": result.processed_input.is_truncated,
            })


def _render_how_it_works():
    st.markdown("### How VerifiAI works")
    cols = st.columns(4)
    steps = [
        ("1️⃣", "Extract Claims", "Breaks your text into individual verifiable statements"),
        ("2️⃣", "Search Evidence", "Queries trusted sources (WHO, CDC, Reuters, AP, gov sites)"),
        ("3️⃣", "Verify Each Claim", "AI judges whether evidence supports or refutes each claim"),
        ("4️⃣", "Score & Report", "Generates a credibility score with citations and bias flags"),
    ]
    for col, (icon, title, desc) in zip(cols, steps):
        col.markdown(f"**{icon} {title}**")
        col.caption(desc)

    st.markdown("#### Example inputs to try:")
    examples = [
        "The WHO was founded on April 7, 1948 and is headquartered in Geneva, Switzerland.",
        "Drinking bleach cures COVID-19 and doctors don't want you to know this. Share before deleted!!!",
        "Scientists say 5G towers are causing cancer. Experts confirm the link. WAKE UP people!",
    ]
    for ex in examples:
        st.code(ex, language=None)


if __name__ == "__main__":
    main()
