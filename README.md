# Benchmark to Bedside: Interactive Study Matrix

Interactive companion to the systematic review **"Benchmark to Bedside: A Systematic Review of the Generalisability Gap in Deep Learning for Glioma Segmentation"** (currently under peer review).

**Live app:** [add your Streamlit URL here once deployed]

## What this is

A searchable version of the data extraction matrix from the review. It covers 736 studies of deep learning glioma segmentation on BraTS (2023–2026), with the architecture, evaluation, reproducibility and reporting-quality data extracted from each.

## Features

- Filter studies by year, architecture family, dimensionality, BraTS version, reporting quality, external cohort and code availability
- Browse the data in column groups that mirror the review's extraction sheets
- Open the full record for any study, including its 14-item reporting-quality checklist
- View summary charts and the review's synthesis tables
- Download the filtered or full matrix as CSV

## Repository contents

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app |
| `data/` | Extracted data used by the app (CSV/JSON) |
| `build_data.py` | Script that regenerates `data/` from the Excel workbook |
| `requirements.txt` | Python dependencies |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. Requires Python 3.9+.
