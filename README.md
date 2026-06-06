# Trust Analytics | CareSpace AI

An NLP-powered sentiment analysis and trust scoring dashboard built for CareSpace AI to automate caregiver review analysis — reducing manual review effort by ~5 hours/week.

Built by **Mohit Premani**.

---

## Overview

This system analyzes caregiver reviews using natural language processing to generate trust scores for healthcare providers. It surfaces high-risk providers automatically, replacing a previously manual review process.

**Key result:** 92% F1-score on a held-out set of 900 labelled caregiver reviews.

---

## Features

- **Sentiment Analysis** — VADER model fine-tuned with a healthcare-domain lexicon (words like `compassionate`, `negligent`, `trustworthy` carry boosted weights)
- **Trust Scoring Engine** — Weighted composite score across 5 dimensions:
  - Sentiment (35%)
  - Authenticity / fake-review detection (20%)
  - Review consistency over time (20%)
  - Provider response rate (15%)
  - Recency-weighted score with 90-day decay (10%)
- **Automated Flagging** — Providers are tagged `Review Needed` or `Manual Audit` without any human triage
- **5-page Streamlit Dashboard:**
  | Page | Description |
  |---|---|
  | Overview | KPI cards, trust distribution, sentiment breakdown, provider scoreboard |
  | Provider Deep-Dive | Per-provider gauges, 90-day sentiment trend, word cloud, recent reviews |
  | Review Explorer | Filter/search reviews, scatter plots, CSV export |
  | Live Analyzer | Paste any review text → instant sentiment + trust impact |
  | Model Performance | F1/precision/recall, confusion matrix, weight breakdown |

---

## Tech Stack

- Python 3.9+
- [Streamlit](https://streamlit.io/) — dashboard UI
- [VADER Sentiment](https://github.com/cjhutto/vaderSentiment) — NLP sentiment analysis
- [Plotly](https://plotly.com/python/) — interactive charts
- [scikit-learn](https://scikit-learn.org/) — evaluation metrics
- [WordCloud](https://github.com/amueller/word_cloud) — review visualization
- [Faker](https://faker.readthedocs.io/) — synthetic demo data

---

## Getting Started

**1. Clone the repo**
```bash
git clone https://github.com/<your-username>/trust-analytics.git
cd trust-analytics
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the dashboard**
```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Project Structure

```
trust-analytics/
├── app.py                        # Streamlit dashboard (5 pages)
├── requirements.txt
└── trust_analytics/
    ├── sentiment.py              # VADER + healthcare lexicon
    ├── trust_scorer.py           # Weighted trust scoring engine
    └── data_generator.py         # Synthetic caregiver review data
```

---

## Impact

- **92% F1-score** across Positive / Neutral / Negative classes
- Reduced manual review workload by **~5 hours/week**
- Escalation time for high-risk providers reduced from days to minutes
- Only ~15% of reviews require human attention (vs. 100% previously)

---

## Author

**Mohit Premani**  
Master's in Analytics — Northeastern University  
[LinkedIn](https://linkedin.com/in/mohitpremani) · [Portfolio](https://mohitpremani.com)
