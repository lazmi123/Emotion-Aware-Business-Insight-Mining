"""Build the interactive WHAT-WHERE-HOW business-insight dashboard.

The dashboard is a single, self-contained HTML file (Plotly.js is loaded
from a CDN) that visualizes the same aggregate result tables published in
Chapter 4 of the thesis: model performance, and the WHAT (aspects) / WHERE
(product categories) / HOW (negative emotions) evidence streams.

No raw review text or private dataset rows are used -- every number here is
a published summary statistic from results/tables/.

Usage:
    python dashboard/build_dashboard.py
    # then open dashboard/output/index.html in a browser
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEMPLATE = "plotly_white"
COLORS = {
    "positive": "#2E7D32",
    "negative": "#C62828",
    "neutral": "#9E9E9E",
    "accent": "#1565C0",
    "accent2": "#EF6C00",
    "muted": "#546E7A",
}
EMOTION_COLORS = {"Happy": "#2E7D32", "Love": "#00897B", "Sadness": "#5C6BC0", "Anger": "#C62828", "Fear": "#6A1B9A"}


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / name)


def kpi_cards() -> str:
    perf = load("protected_test_comparison.csv")
    sent = perf[perf.task == "Sentiment"].iloc[0]
    emo = perf[perf.task == "Emotion"].iloc[0]
    ds1 = load("dataset_audit_summary.csv")
    final_reviews = int(ds1.loc[ds1.audit_item == "Final records", "dataset_1"].iloc[0])

    cards = [
        ("75,074", "Dataset 1 reviews (152 categories)"),
        ("3,587", "Dataset 2 annotated reviews (5 aspects)"),
        (f"{sent.banglishbert_macro_f1:.4f}", f"Sentiment Macro-F1 (BanglishBERT, +{sent.absolute_gain:.4f} vs. {sent.traditional_model})"),
        (f"{emo.banglishbert_macro_f1:.4f}", f"Emotion Macro-F1 (BanglishBERT, +{emo.absolute_gain:.4f} vs. {emo.traditional_model})"),
    ]
    _ = final_reviews
    html = ['<div class="kpi-grid">']
    for value, label in cards:
        html.append(
            f'<div class="kpi-card"><div class="kpi-value">{value}</div>'
            f'<div class="kpi-label">{label}</div></div>'
        )
    html.append("</div>")
    return "\n".join(html)


def fig_model_comparison() -> go.Figure:
    df = load("protected_test_comparison.csv")
    fig = go.Figure()
    fig.add_bar(name="Traditional ML (selected)", x=df.task, y=df.traditional_macro_f1,
                marker_color=COLORS["muted"], text=df.traditional_macro_f1.round(4), textposition="outside")
    fig.add_bar(name="Class-weighted BanglishBERT", x=df.task, y=df.banglishbert_macro_f1,
                marker_color=COLORS["accent"], text=df.banglishbert_macro_f1.round(4), textposition="outside")
    fig.update_layout(
        title="Protected-test Macro-F1: Traditional ML vs. BanglishBERT",
        yaxis_title="Macro-F1", yaxis_range=[0, 1.05], barmode="group", template=TEMPLATE,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=70),
    )
    return fig


def fig_label_distribution() -> go.Figure:
    df = load("label_distribution.csv")
    sent = df[df.label_type == "Sentiment"]
    emo = df[df.label_type == "Emotion"]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Sentiment distribution", "Emotion distribution"))
    fig.add_bar(x=sent.label, y=sent["count"], marker_color=[COLORS["positive"], COLORS["negative"]],
                text=[f"{c:,} ({p}%)" for c, p in zip(sent["count"], sent.percentage)], textposition="outside",
                row=1, col=1, showlegend=False)
    fig.add_bar(x=emo.label, y=emo["count"], marker_color=[EMOTION_COLORS[l] for l in emo.label],
                text=[f"{c:,} ({p}%)" for c, p in zip(emo["count"], emo.percentage)], textposition="outside",
                row=1, col=2, showlegend=False)
    fig.update_layout(title="Dataset 1 label distribution (n=75,074)", template=TEMPLATE, margin=dict(t=90))
    return fig


def fig_confusion_matrix() -> go.Figure:
    df = load("sentiment_confusion_matrix.csv").set_index("actual")
    z = df.values
    fig = go.Figure(
        data=go.Heatmap(
            z=z, x=["Predicted Negative", "Predicted Positive"], y=["Actual Negative", "Actual Positive"],
            colorscale="Blues", text=z, texttemplate="%{text:,}", showscale=False,
        )
    )
    fig.update_layout(title="BanglishBERT sentiment confusion matrix (protected test, n=5,955)",
                       template=TEMPLATE, yaxis_autorange="reversed")
    return fig


def fig_emotion_classwise() -> go.Figure:
    df = load("banglishbert_emotion_classwise.csv")
    fig = go.Figure(
        go.Bar(x=df.emotion, y=df.f1, marker_color=[EMOTION_COLORS[e] for e in df.emotion],
               text=[f"{f:.4f} (n={s})" for f, s in zip(df.f1, df.support)], textposition="outside")
    )
    fig.update_layout(title="Class-wise emotion F1 - weighted BanglishBERT (protected test)",
                       yaxis_title="F1-score", yaxis_range=[0, 1], template=TEMPLATE)
    return fig


def fig_class_weighting() -> go.Figure:
    df = load("class_weighting_effects.csv")
    metrics_by_task = {
        "Sentiment": ["Macro-F1", "Negative recall", "Negative F1"],
        "Emotion": ["Macro-F1", "Minority-emotion mean F1", "Fear F1"],
    }
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Sentiment", "Emotion"))
    for col, task in enumerate(["Sentiment", "Emotion"], start=1):
        sub = df[(df.task == task) & df.metric.isin(metrics_by_task[task])]
        fig.add_bar(x=sub.metric, y=sub.standard.astype(float), name="Standard", marker_color=COLORS["muted"],
                    showlegend=(col == 1), row=1, col=col)
        fig.add_bar(x=sub.metric, y=sub.weighted.astype(float), name="Class-weighted", marker_color=COLORS["accent2"],
                    showlegend=(col == 1), row=1, col=col)
    fig.update_layout(title="Effect of class-weighted training", barmode="group", template=TEMPLATE, margin=dict(t=90))
    fig.update_yaxes(range=[0, 1])
    return fig


def fig_aspect_profile() -> go.Figure:
    df = load("aspect_sentiment_distribution.csv").sort_values("denominator")
    labels = [f"{a} (n={d:,})" for a, d in zip(df.aspect, df.denominator)]
    fig = go.Figure()
    fig.add_bar(name="Positive", y=labels, x=df.positive_pct, orientation="h", marker_color=COLORS["positive"])
    fig.add_bar(name="Negative", y=labels, x=df.negative_pct, orientation="h", marker_color=COLORS["negative"])
    fig.add_bar(name="Neutral", y=labels, x=df.neutral_pct, orientation="h", marker_color=COLORS["neutral"])
    fig.update_layout(title="WHAT - Dataset 2 aspect-sentiment profile", barmode="stack",
                       xaxis_title="Share of aspect observations (%)", template=TEMPLATE)
    return fig


def fig_category_negative_rate() -> go.Figure:
    df = load("category_negative_rate_top10.csv").sort_values("negative_rate_pct")
    fig = go.Figure(
        go.Bar(
            x=df.negative_rate_pct, y=df.product_category, orientation="h", marker_color=COLORS["negative"],
            text=[f"{r}% ({n}/{t})" for r, n, t in zip(df.negative_rate_pct, df.negative_reviews, df.total_category_reviews)],
            textposition="outside",
        )
    )
    fig.update_layout(title="WHERE - Top 10 eligible categories by negative rate (>=100 reviews)",
                       xaxis_title="Within-category negative rate (%)", template=TEMPLATE, margin=dict(l=180))
    return fig


def fig_dominant_emotion() -> go.Figure:
    df = load("dominant_negative_emotion_status.csv")
    colors = ["#5C6BC0", "#C62828", "#6A1B9A", "#9E9E9E", "#37474F"]
    fig = go.Figure(go.Pie(labels=df.status, values=df.categories, marker_colors=colors, hole=0.35))
    fig.update_layout(title="HOW - Dominant negative emotion across 152 product categories", template=TEMPLATE)
    return fig


def fig_error_patterns() -> go.Figure:
    df = load("error_patterns.csv")
    emo = df[(df.task == "Emotion") & (df.error_pattern != "Total errors")].sort_values("share_pct")
    fig = go.Figure(
        go.Bar(
            x=emo.share_pct, y=emo.error_pattern, orientation="h", marker_color=COLORS["accent2"],
            text=[f"{s}% ({c}/{d})" for s, c, d in zip(emo.share_pct, emo["count"], emo.denominator)],
            textposition="outside",
        )
    )
    fig.update_layout(title="Principal emotion error patterns (protected test)",
                       xaxis_title="Share (%)", template=TEMPLATE, margin=dict(l=220))
    return fig


PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Emotion-Aware Business Insight Mining - Dashboard</title>
<style>
  :root {{
    --bg: #f4f6f8; --card-bg: #ffffff; --ink: #1a2027; --muted: #5c6b7a; --accent: #1565C0;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg); color: var(--ink);
  }}
  header {{
    background: linear-gradient(120deg, #0d3b66 0%, #1565C0 60%, #1e88e5 100%);
    color: white; padding: 32px 40px;
  }}
  header h1 {{ margin: 0 0 6px 0; font-size: 1.6rem; }}
  header p {{ margin: 0; opacity: 0.9; max-width: 900px; line-height: 1.5; }}
  main {{ padding: 24px 40px 60px; max-width: 1400px; margin: 0 auto; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: -46px 0 28px; }}
  .kpi-card {{
    background: var(--card-bg); border-radius: 12px; padding: 18px 20px;
    box-shadow: 0 4px 18px rgba(20,40,70,0.12);
  }}
  .kpi-value {{ font-size: 1.6rem; font-weight: 700; color: var(--accent); }}
  .kpi-label {{ font-size: 0.82rem; color: var(--muted); margin-top: 4px; line-height: 1.3; }}
  .section-title {{
    font-size: 1.05rem; font-weight: 700; margin: 34px 0 12px; padding-left: 10px;
    border-left: 4px solid var(--accent); color: var(--ink);
  }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  .card {{ background: var(--card-bg); border-radius: 12px; padding: 10px; box-shadow: 0 2px 10px rgba(20,40,70,0.08); }}
  footer {{ text-align: center; color: var(--muted); font-size: 0.8rem; padding: 30px 20px; }}
  @media (max-width: 980px) {{
    .kpi-grid {{ grid-template-columns: 1fr 1fr; }}
    .grid-2 {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<header>
  <h1>Emotion-Aware Sentiment Classification &amp; Aspect-Informed Business Insight Mining</h1>
  <p>Bangladeshi e-commerce reviews · BanglishBERT vs. traditional machine learning ·
     WHAT-WHERE-HOW business-insight framework. All figures below are the published,
     aggregate results reported in the thesis (Chapters 3-4) &mdash; no raw review data
     is used in this dashboard.</p>
</header>
<main>
  {kpis}

  <div class="section-title">Model performance (RQ1 &amp; RQ2)</div>
  <div class="grid-2">
    <div class="card">{model_comparison}</div>
    <div class="card">{label_distribution}</div>
    <div class="card">{confusion_matrix}</div>
    <div class="card">{emotion_classwise}</div>
  </div>

  <div class="section-title">Effect of class-weighted training (RQ3)</div>
  <div class="card">{class_weighting}</div>

  <div class="section-title">WHAT &middot; WHERE &middot; HOW business evidence (RQ4)</div>
  <div class="grid-2">
    <div class="card">{aspect_profile}</div>
    <div class="card">{category_negative_rate}</div>
    <div class="card">{dominant_emotion}</div>
    <div class="card">{error_patterns}</div>
  </div>
</main>
<footer>
  Generated from results/tables/*.csv by dashboard/build_dashboard.py &middot;
  Source thesis: "Emotion-Aware Sentiment Classification and Aspect-Informed Business Insight
  Mining from Bangladeshi E-Commerce Reviews" (BUP, 2026)
</footer>
</body>
</html>
"""


def to_div(fig: go.Figure, include_js: bool) -> str:
    return pio.to_html(fig, include_plotlyjs="cdn" if include_js else False, full_html=False, config={"displaylogo": False})


def main() -> None:
    figures = [
        fig_model_comparison(),
        fig_label_distribution(),
        fig_confusion_matrix(),
        fig_emotion_classwise(),
        fig_class_weighting(),
        fig_aspect_profile(),
        fig_category_negative_rate(),
        fig_dominant_emotion(),
        fig_error_patterns(),
    ]
    divs = [to_div(fig, include_js=(i == 0)) for i, fig in enumerate(figures)]

    html = PAGE_TEMPLATE.format(
        kpis=kpi_cards(),
        model_comparison=divs[0],
        label_distribution=divs[1],
        confusion_matrix=divs[2],
        emotion_classwise=divs[3],
        class_weighting=divs[4],
        aspect_profile=divs[5],
        category_negative_rate=divs[6],
        dominant_emotion=divs[7],
        error_patterns=divs[8],
    )
    out_path = OUTPUT_DIR / "index.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
