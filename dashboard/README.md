# Business Insight Dashboard

An interactive, single-file HTML dashboard visualizing the WHAT-WHERE-HOW
business-insight framework and the model-comparison results from the
thesis. Built with [Plotly](https://plotly.com/python/), reading directly
from the published aggregate tables in
[`results/tables/`](../results/tables) — **no raw review data required**.

## Screenshots

**Model performance & class-weighting overview**

![Dashboard overview](screenshots/01_overview_and_model_performance.png)

**WHAT · WHERE · HOW business evidence**

![Dashboard business evidence](screenshots/02_what_where_how_business_evidence.png)

## Build it yourself

```bash
pip install -r ../requirements.txt
python build_dashboard.py
# then open output/index.html in any browser
```

`build_dashboard.py` reads `results/tables/*.csv`, builds nine interactive
Plotly figures (model comparison, label distribution, confusion matrix,
class-wise emotion F1, class-weighting effects, aspect-sentiment profile,
category negative rate, dominant-emotion breakdown, error patterns), and
assembles them into `output/index.html` with a small custom HTML/CSS shell
(KPI cards + responsive grid).

## Regenerating the screenshots

```bash
python build_dashboard.py
google-chrome --headless=new --disable-gpu --no-sandbox \
  --window-size=1600,3400 --hide-scrollbars \
  --screenshot=screenshots/dashboard_full.png \
  "file://$(pwd)/output/index.html"
```

(then crop/split as needed — see `results/generate_figures.py` for the
equivalent static-PNG generation used elsewhere in this repo.)
