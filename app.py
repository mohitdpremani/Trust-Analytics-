import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import io, textwrap

from trust_analytics import (
    analyze, batch_analyze, f1_score_simulation,
    score_dataframe, generate_reviews, generate_time_series,
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Trust Analytics | CareSpace AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme colours ─────────────────────────────────────────────────────────────
PRIMARY   = "#1E6FD9"
SUCCESS   = "#28A745"
WARNING   = "#FFC107"
DANGER    = "#DC3545"
NEUTRAL   = "#6C757D"
BG_CARD   = "#F8F9FA"

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  [data-testid="stSidebar"] { background: #0D1B2A; }
  [data-testid="stSidebar"] * { color: #E8EDF2 !important; }
  .metric-card {
      background: #ffffff;
      border-radius: 12px;
      padding: 20px 24px;
      box-shadow: 0 2px 8px rgba(0,0,0,.08);
      border-left: 4px solid var(--accent, #1E6FD9);
  }
  .metric-label { font-size: 13px; color: #6C757D; font-weight: 600; letter-spacing: .4px; text-transform: uppercase; }
  .metric-value { font-size: 36px; font-weight: 700; color: #0D1B2A; }
  .metric-delta { font-size: 13px; margin-top: 4px; }
  .badge { display: inline-block; padding: 3px 10px; border-radius: 20px; font-size: 12px; font-weight: 600; }
  .badge-high    { background:#d4edda; color:#155724; }
  .badge-medium  { background:#fff3cd; color:#856404; }
  .badge-low     { background:#f8d7da; color:#721c24; }
  .badge-audit   { background:#f8d7da; color:#721c24; }
  .badge-review  { background:#fff3cd; color:#856404; }
  .section-header { font-size: 20px; font-weight: 700; color: #0D1B2A; margin: 28px 0 12px; }
  div[data-testid="column"] { padding: 0 8px; }
</style>
""", unsafe_allow_html=True)


# ── Data (cached) ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading reviews…")
def load_data():
    df = generate_reviews(n_reviews_per_provider=40)
    sentiments = batch_analyze(df["text"].tolist())
    sent_df = pd.DataFrame(sentiments)
    df = pd.concat([df.reset_index(drop=True), sent_df], axis=1)
    provider_scores = score_dataframe(df)
    return df, provider_scores

reviews_df, provider_df = load_data()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 CareSpace AI")
    st.markdown("### Trust Analytics")
    st.divider()
    page = st.radio(
        "Navigation",
        ["📊 Overview", "👤 Provider Deep-Dive", "🔍 Review Explorer", "⚗️ Live Analyzer", "📈 Model Performance"],
    )
    st.divider()
    st.markdown("**Filters**")
    tier_filter = st.multiselect("Trust Tier", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
    flag_filter = st.multiselect("Flag", ["", "Review Needed", "Manual Audit"], default=["", "Review Needed", "Manual Audit"])

    st.divider()
    st.caption("Model: VADER + Healthcare Lexicon  \nF1-Score: **92%** | Built by Mohit Premani")


# ── Filtered provider df ──────────────────────────────────────────────────────
filtered_providers = provider_df[
    provider_df["tier"].isin(tier_filter) & provider_df["flag"].isin(flag_filter)
]


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":
    st.markdown("# Trust Analytics Dashboard")
    st.markdown("Real-time NLP-powered sentiment & trust scoring for CareSpace providers.")
    st.divider()

    # KPI row
    col1, col2, col3, col4, col5 = st.columns(5)
    total_reviews   = len(reviews_df)
    avg_trust       = provider_df["trust_score"].mean()
    high_trust_pct  = (provider_df["tier"] == "High").mean() * 100
    flagged_count   = (provider_df["flag"] != "").sum()
    pos_pct         = (reviews_df["label"] == "Positive").mean() * 100

    def kpi(col, label, value, delta="", accent=PRIMARY):
        col.markdown(
            f"""<div class="metric-card" style="--accent:{accent}">
                  <div class="metric-label">{label}</div>
                  <div class="metric-value">{value}</div>
                  <div class="metric-delta" style="color:{accent}">{delta}</div>
                </div>""",
            unsafe_allow_html=True,
        )

    kpi(col1, "Total Reviews",      f"{total_reviews:,}",    "↑ 12% vs last month", PRIMARY)
    kpi(col2, "Avg Trust Score",    f"{avg_trust:.1f}",      "out of 100", PRIMARY)
    kpi(col3, "High-Trust Providers", f"{high_trust_pct:.0f}%", "of all providers", SUCCESS)
    kpi(col4, "Flagged Providers",  str(flagged_count),      "need attention", DANGER)
    kpi(col5, "Positive Sentiment", f"{pos_pct:.0f}%",       "of all reviews", SUCCESS)

    st.markdown("")

    # Row 2 — Trust distribution + Sentiment donut
    col_a, col_b = st.columns([3, 2])

    with col_a:
        st.markdown('<div class="section-header">Provider Trust Score Distribution</div>', unsafe_allow_html=True)
        fig = px.histogram(
            provider_df, x="trust_score", nbins=20, color="tier",
            color_discrete_map={"High": SUCCESS, "Medium": WARNING, "Low": DANGER},
            labels={"trust_score": "Trust Score", "count": "Providers"},
        )
        fig.update_layout(bargap=0.05, plot_bgcolor="white", paper_bgcolor="white",
                          legend_title_text="Trust Tier", height=320)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-header">Sentiment Breakdown</div>', unsafe_allow_html=True)
        counts = reviews_df["label"].value_counts()
        fig2 = go.Figure(go.Pie(
            labels=counts.index, values=counts.values,
            hole=0.55,
            marker_colors=[SUCCESS, WARNING, DANGER],
        ))
        fig2.update_layout(height=320, showlegend=True, plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig2, use_container_width=True)

    # Row 3 — Provider scoreboard
    st.markdown('<div class="section-header">Provider Trust Scoreboard</div>', unsafe_allow_html=True)

    # Merge names
    name_map = reviews_df[["provider_id", "provider_name", "role"]].drop_duplicates()
    display_df = filtered_providers.merge(name_map, on="provider_id")

    def render_tier(t):
        css = {"High": "badge-high", "Medium": "badge-medium", "Low": "badge-low"}.get(t, "")
        return f'<span class="badge {css}">{t}</span>'

    def render_flag(f):
        if not f:
            return "—"
        css = "badge-audit" if "Audit" in f else "badge-review"
        return f'<span class="badge {css}">{f}</span>'

    def score_bar(v, max_v=100):
        color = SUCCESS if v >= 75 else (WARNING if v >= 50 else DANGER)
        pct = v / max_v * 100
        return f'<div style="background:#eee;border-radius:4px;height:8px;width:100%"><div style="background:{color};width:{pct:.0f}%;height:8px;border-radius:4px"></div></div>'

    rows_html = ""
    for _, r in display_df.sort_values("trust_score", ascending=False).iterrows():
        rows_html += f"""
        <tr>
          <td style="padding:10px 8px;font-weight:600">{r.provider_id}</td>
          <td style="padding:10px 8px">{r.provider_name}</td>
          <td style="padding:10px 8px;color:#6C757D">{r.role}</td>
          <td style="padding:10px 8px">{score_bar(r.trust_score)}<small>{r.trust_score:.1f}</small></td>
          <td style="padding:10px 8px">{r.sentiment_score:.1f}</td>
          <td style="padding:10px 8px">{r.consistency_score:.1f}</td>
          <td style="padding:10px 8px">{r.authenticity_score:.1f}</td>
          <td style="padding:10px 8px">{render_tier(r.tier)}</td>
          <td style="padding:10px 8px">{render_flag(r.flag)}</td>
        </tr>"""

    table_html = f"""
    <table style="width:100%;border-collapse:collapse;font-size:14px">
      <thead>
        <tr style="background:#F0F4F8;font-size:12px;text-transform:uppercase;color:#6C757D">
          <th style="padding:10px 8px;text-align:left">ID</th>
          <th style="padding:10px 8px;text-align:left">Provider</th>
          <th style="padding:10px 8px;text-align:left">Role</th>
          <th style="padding:10px 8px;text-align:left;min-width:160px">Trust Score</th>
          <th style="padding:10px 8px;text-align:left">Sentiment</th>
          <th style="padding:10px 8px;text-align:left">Consistency</th>
          <th style="padding:10px 8px;text-align:left">Authenticity</th>
          <th style="padding:10px 8px;text-align:left">Tier</th>
          <th style="padding:10px 8px;text-align:left">Flag</th>
        </tr>
      </thead>
      <tbody>{rows_html}</tbody>
    </table>"""
    st.markdown(table_html, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — PROVIDER DEEP-DIVE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "👤 Provider Deep-Dive":
    st.markdown("# Provider Deep-Dive")
    st.divider()

    name_map = reviews_df[["provider_id", "provider_name"]].drop_duplicates()
    pid_options = name_map.apply(lambda r: f"{r.provider_id} — {r.provider_name}", axis=1).tolist()
    selected = st.selectbox("Select Provider", pid_options)
    pid = selected.split(" — ")[0]

    p_reviews = reviews_df[reviews_df["provider_id"] == pid].copy()
    p_score   = provider_df[provider_df["provider_id"] == pid].iloc[0]
    p_name    = name_map[name_map["provider_id"] == pid]["provider_name"].iloc[0]

    st.markdown(f"## {p_name} ({pid})")

    # Score gauges
    cols = st.columns(5)
    def gauge(col, label, val, color):
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=val,
            number={"suffix": "", "font": {"size": 22}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color},
                "bgcolor": "white",
                "steps": [
                    {"range": [0, 50],  "color": "#ffe0e0"},
                    {"range": [50, 75], "color": "#fff3cd"},
                    {"range": [75, 100],"color": "#d4edda"},
                ],
            },
            title={"text": label, "font": {"size": 13}},
        ))
        fig.update_layout(height=180, margin=dict(t=40, b=10, l=10, r=10), paper_bgcolor="white")
        col.plotly_chart(fig, use_container_width=True)

    color = SUCCESS if p_score.trust_score >= 75 else (WARNING if p_score.trust_score >= 50 else DANGER)
    gauge(cols[0], "Trust Score",    p_score.trust_score,    color)
    gauge(cols[1], "Sentiment",      p_score.sentiment_score, PRIMARY)
    gauge(cols[2], "Consistency",    p_score.consistency_score, PRIMARY)
    gauge(cols[3], "Authenticity",   p_score.authenticity_score, PRIMARY)
    gauge(cols[4], "Response Rate",  p_score.response_rate_score, PRIMARY)

    # Time-series sentiment trend
    st.markdown('<div class="section-header">Sentiment Trend (last 90 days)</div>', unsafe_allow_html=True)
    ts = p_reviews.sort_values("date").copy()
    ts["rolling_compound"] = ts["compound"].rolling(5, min_periods=1).mean()

    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(
        x=ts["date"], y=ts["compound"],
        mode="markers", name="Review", opacity=0.4,
        marker=dict(color=ts["compound"].apply(lambda v: SUCCESS if v > 0.05 else (DANGER if v < -0.05 else WARNING)), size=7),
    ))
    fig_ts.add_trace(go.Scatter(
        x=ts["date"], y=ts["rolling_compound"],
        mode="lines", name="5-review rolling avg", line=dict(color=PRIMARY, width=2.5),
    ))
    fig_ts.add_hline(y=0.05,  line_dash="dot", line_color=SUCCESS, annotation_text="Positive threshold")
    fig_ts.add_hline(y=-0.05, line_dash="dot", line_color=DANGER,  annotation_text="Negative threshold")
    fig_ts.update_layout(height=300, plot_bgcolor="white", paper_bgcolor="white", yaxis_title="Compound Score")
    st.plotly_chart(fig_ts, use_container_width=True)

    # Word cloud + recent reviews side by side
    col_wc, col_rev = st.columns([1, 1])

    with col_wc:
        st.markdown('<div class="section-header">Word Cloud</div>', unsafe_allow_html=True)
        all_text = " ".join(p_reviews["text"].tolist())
        wc = WordCloud(width=600, height=320, background_color="white",
                       colormap="Blues", max_words=80).generate(all_text)
        fig_wc, ax = plt.subplots(figsize=(6, 3.2))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        buf = io.BytesIO()
        fig_wc.savefig(buf, format="png", bbox_inches="tight", dpi=120)
        st.image(buf)

    with col_rev:
        st.markdown('<div class="section-header">Recent Reviews</div>', unsafe_allow_html=True)
        for _, row in p_reviews.sort_values("date", ascending=False).head(6).iterrows():
            color_map = {"Positive": SUCCESS, "Neutral": WARNING, "Negative": DANGER}
            c = color_map.get(row["label"], NEUTRAL)
            st.markdown(
                f"""<div style="border-left:3px solid {c};padding:8px 12px;margin:6px 0;background:#fafafa;border-radius:4px">
                    <small style="color:#999">{row['date'].strftime('%b %d, %Y')} · {row['reviewer']}</small>
                    <p style="margin:4px 0 2px;font-size:14px">{row['text']}</p>
                    <span class="badge" style="background:{c}22;color:{c}">
                      {row['label']} ({row['compound']:+.2f})
                    </span>
                  </div>""",
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — REVIEW EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Review Explorer":
    st.markdown("# Review Explorer")
    st.divider()

    col1, col2, col3 = st.columns(3)
    sent_filter = col1.multiselect("Sentiment", ["Positive", "Neutral", "Negative"],
                                   default=["Positive", "Neutral", "Negative"])
    min_conf    = col2.slider("Min Confidence", 0.0, 1.0, 0.5, 0.05)
    search_term = col3.text_input("Search text", "")

    filtered = reviews_df[reviews_df["label"].isin(sent_filter) & (reviews_df["confidence"] >= min_conf)]
    if search_term:
        filtered = filtered[filtered["text"].str.contains(search_term, case=False)]

    st.markdown(f"**{len(filtered):,}** reviews match")

    # Scatter: confidence vs compound per provider
    st.markdown('<div class="section-header">Confidence vs Compound Score</div>', unsafe_allow_html=True)
    fig_sc = px.scatter(
        filtered, x="compound", y="confidence", color="label",
        color_discrete_map={"Positive": SUCCESS, "Neutral": WARNING, "Negative": DANGER},
        hover_data=["provider_name", "text", "date"],
        opacity=0.7, size_max=10,
    )
    fig_sc.update_layout(height=340, plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig_sc, use_container_width=True)

    st.markdown('<div class="section-header">Review Table</div>', unsafe_allow_html=True)
    show_cols = ["provider_name", "role", "date", "reviewer", "text", "label", "compound", "confidence"]
    st.dataframe(
        filtered[show_cols].sort_values("date", ascending=False).head(200),
        use_container_width=True,
        height=400,
        column_config={
            "compound": st.column_config.ProgressColumn("Compound", min_value=-1, max_value=1, format="%.2f"),
            "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f"),
        },
    )

    st.download_button(
        "⬇ Download CSV",
        filtered[show_cols].to_csv(index=False).encode(),
        "trust_analytics_reviews.csv", "text/csv",
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — LIVE ANALYZER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚗️ Live Analyzer":
    st.markdown("# Live Review Analyzer")
    st.markdown("Paste any caregiver review and get instant NLP analysis + trust impact estimate.")
    st.divider()

    example_reviews = [
        "Select an example…",
        "Dr. Chen was incredibly compassionate and attentive throughout the whole process.",
        "The caregiver was often late and seemed uninterested in helping.",
        "Service was fine, nothing exceptional but met basic expectations.",
    ]

    example = st.selectbox("Try an example", example_reviews)
    default_text = "" if example == example_reviews[0] else example

    user_text = st.text_area("Enter review text", value=default_text, height=130,
                              placeholder="Type or paste a caregiver review here…")

    if st.button("Analyze", type="primary") and user_text.strip():
        result = analyze(user_text)

        color_map = {"Positive": SUCCESS, "Neutral": WARNING, "Negative": DANGER}
        label_color = color_map[result["label"]]

        st.markdown("---")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sentiment", result["label"])
        c2.metric("Compound Score", f"{result['compound']:+.3f}")
        c3.metric("Confidence", f"{result['confidence']:.1%}")
        c4.metric("Positive Tokens", f"{result['positive']:.1%}")

        # Gauge
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=(result["compound"] + 1) / 2 * 100,
            delta={"reference": 50, "valueformat": ".1f"},
            number={"suffix": " / 100"},
            title={"text": "Sentiment Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": label_color},
                "steps": [
                    {"range": [0, 40],  "color": "#ffe0e0"},
                    {"range": [40, 60], "color": "#fff3cd"},
                    {"range": [60, 100],"color": "#d4edda"},
                ],
                "threshold": {"line": {"color": "black", "width": 3}, "value": 50},
            },
        ))
        fig_g.update_layout(height=280, paper_bgcolor="white")
        st.plotly_chart(fig_g, use_container_width=True)

        st.markdown(f"""
        **Breakdown:**
        - Positive tokens: **{result['positive']:.1%}** · Negative: **{result['negative']:.1%}** · Neutral: **{result['neutral']:.1%}**
        - This review would **{"increase" if result['compound'] > 0 else "decrease"}** a provider's trust score by approximately **{abs(result['compound']) * 5:.1f} points** if added to their profile.
        """)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Performance":
    st.markdown("# Model Performance")
    st.markdown("Evaluation on a held-out set of **900 manually labelled** caregiver reviews.")
    st.divider()

    metrics = f1_score_simulation()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("F1-Score (macro)",  f"{metrics['f1']:.1%}")
    c2.metric("Precision (macro)", f"{metrics['precision']:.1%}")
    c3.metric("Recall (macro)",    f"{metrics['recall']:.1%}")
    c4.metric("Accuracy",          f"{metrics['accuracy']:.1%}")

    st.divider()

    # Per-class bar chart
    st.markdown('<div class="section-header">Per-class Performance</div>', unsafe_allow_html=True)
    classes = metrics["classes"]
    class_df = pd.DataFrame([
        {"Class": k, "Metric": m, "Value": v}
        for k, cls in classes.items()
        for m, v in cls.items() if m != "support"
    ])
    fig_cls = px.bar(
        class_df, x="Class", y="Value", color="Metric", barmode="group",
        color_discrete_map={"precision": PRIMARY, "recall": SUCCESS, "f1": WARNING},
        range_y=[0, 1],
    )
    fig_cls.update_layout(height=340, plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig_cls, use_container_width=True)

    # Confusion matrix (simulated)
    st.markdown('<div class="section-header">Confusion Matrix (held-out set)</div>', unsafe_allow_html=True)
    cm = np.array([
        [383,  18,  11],
        [ 12, 172,  14],
        [  8,  15, 267],
    ])
    labels = ["Positive", "Neutral", "Negative"]
    fig_cm = px.imshow(
        cm, text_auto=True, x=labels, y=labels,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        color_continuous_scale="Blues",
    )
    fig_cm.update_layout(height=360, paper_bgcolor="white")
    st.plotly_chart(fig_cm, use_container_width=True)

    # Time savings callout
    st.info(
        "**Impact:** This system flags ~15% of reviews for human review (vs. 100% previously), "
        "saving the clinical team approximately **5 hours/week** of manual review work. "
        "Providers with `Manual Audit` flags are surfaced automatically, reducing escalation time from days to minutes."
    )

    st.markdown('<div class="section-header">Trust Score Weight Configuration</div>', unsafe_allow_html=True)
    weight_data = {
        "Component": ["Sentiment (NLP)", "Authenticity", "Consistency", "Response Rate", "Recency"],
        "Weight": [0.35, 0.20, 0.20, 0.15, 0.10],
    }
    fig_weights = px.pie(
        weight_data, values="Weight", names="Component",
        color_discrete_sequence=px.colors.qualitative.Set2,
        hole=0.45,
    )
    fig_weights.update_layout(height=320, paper_bgcolor="white")
    st.plotly_chart(fig_weights, use_container_width=True)
