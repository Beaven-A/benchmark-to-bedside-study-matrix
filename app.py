import re
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Benchmark to Bedside | Study Matrix", page_icon="🧠", layout="wide")

DATA = Path(__file__).parent / "data"
RQ_ORDER = ["High", "Moderate", "Low"]


# ----------------------------------------------------------------------------- data
@st.cache_data
def load():
    rd = dict(keep_default_na=False, na_values=[""])
    studies = pd.read_csv(DATA / "studies.csv", **rd)
    ext = pd.read_csv(DATA / "external_map.csv", **rd)
    themes = pd.read_csv(DATA / "themes.csv", header=None, **rd)
    import json
    syn = json.load(open(DATA / "synthesis.json", encoding="utf-8"))
    studies["DOI link"] = studies["DOI"].apply(
        lambda d: f"https://doi.org/{d}" if isinstance(d, str) and d.strip() else None
    )
    return studies, ext, themes, syn


def split_multi(series: pd.Series) -> pd.Series:
    """Explode a semicolon-separated column into one item per row."""
    return (
        series.dropna().astype(str).str.split(";").explode().str.strip().loc[lambda s: s != ""]
    )


def options(df, col):
    return sorted(split_multi(df[col]).unique())


def contains_any(series: pd.Series, chosen: list[str]) -> pd.Series:
    if not chosen:
        return pd.Series(True, index=series.index)
    pat = "|".join(re.escape(c) for c in chosen)
    return series.fillna("").str.contains(pat, regex=True)


def bar(df, x, y, title=None, color=None, horizontal=False, height=320):
    enc = dict(
        x=alt.X(x, sort=None) if not horizontal else alt.X(x),
        y=alt.Y(y) if not horizontal else alt.Y(y, sort="-x"),
        tooltip=list(df.columns),
    )
    if color:
        enc["color"] = alt.Color(color)
    return (
        alt.Chart(df, title=title or "")
        .mark_bar()
        .encode(**enc)
        .properties(height=height)
    )


studies, ext_map, themes_raw, synthesis = load()
N_ALL = len(studies)

# ----------------------------------------------------------------------------- header
st.title("Benchmark to Bedside: A Systematic Review of the Generalisability Gap in Deep Learning for Glioma Segmentation")
st.caption(
    f"Interactive study matrix, companion to the systematic review. Explore, filter and download the data "
    f"extracted from **{N_ALL} included studies** ({int(studies.Year.min())}–{int(studies.Year.max())})."
)

# ----------------------------------------------------------------------------- sidebar filters
sb = st.sidebar
sb.header("Filters")
sb.caption("Filters apply to every tab except *Synthesis* and *Themes*.")

search = sb.text_input("Search title / citation / novelty", placeholder="e.g. Mamba, nnU-Net, federated")

yr_min, yr_max = int(studies.Year.min()), int(studies.Year.max())
years = sb.slider("Year", yr_min, yr_max, (yr_min, yr_max))
arch = sb.multiselect("Architecture family", sorted(studies["Architecture family"].dropna().unique()))
dims = sb.multiselect("Dimensionality", sorted(studies["Dimensionality"].dropna().unique()))
versions = sb.multiselect("BraTS version used", options(studies, "BraTS versions"))
quality = sb.multiselect("Reporting quality", RQ_ORDER)
ext_choice = sb.multiselect(
    "External cohort evaluation", sorted(studies["External cohort evaluation"].dropna().unique())
)
code = sb.multiselect("Code available", ["Yes", "No"])

theme_cols = [
    "Transformer / hybrid", "Mamba / state-space", "SAM / foundation model",
    "Generative (diffusion / GAN)", "Lightweight (<10M parameters)", "Missing-modality robustness",
    "Domain adaptation / generalisation (theme)", "Federated / privacy-preserving",
    "XAI / uncertainty (theme)", "BraTS-Africa / SSA", "Genuine external cohort",
    "Official BraTS platform", "Statistical testing",
]
theme_cols = [c for c in theme_cols if c in studies.columns]
theme_pick = sb.multiselect(
    "Must belong to theme(s)", theme_cols, format_func=lambda c: c.replace(" (theme)", "")
)

df = studies.copy()
if search:
    hay = (
        df["Title"].fillna("") + " " + df["Citation"].fillna("") + " "
        + df["Stated novelty (first proposal sentence)"].fillna("") + " "
        + df["Backbones / components mentioned"].fillna("")
    )
    df = df[hay.str.contains(re.escape(search), case=False, regex=True)]
df = df[df.Year.between(*years)]
if arch:
    df = df[df["Architecture family"].isin(arch)]
if dims:
    df = df[df["Dimensionality"].isin(dims)]
if versions:
    df = df[contains_any(df["BraTS versions"], versions)]
if quality:
    df = df[df["Reporting quality"].isin(quality)]
if ext_choice:
    df = df[df["External cohort evaluation"].isin(ext_choice)]
if code:
    df = df[df["Code available"].isin(code)]
for t in theme_pick:
    df = df[df[t] == 1]

sb.metric("Studies matching", f"{len(df)} / {N_ALL}")
if sb.button("Reset filters"):
    st.rerun()

# ----------------------------------------------------------------------------- tabs
tab_over, tab_explore, tab_quality, tab_ext, tab_themes, tab_syn, tab_about = st.tabs(
    ["Overview", "Study explorer", "Reporting quality", "External validation",
     "Themes", "Synthesis tables", "About"]
)

# ---- Overview
with tab_over:
    if df.empty:
        st.warning("No studies match the current filters.")
    else:
        c = st.columns(5)
        c[0].metric("Studies", len(df))
        c[1].metric("Code available", f"{(df['Code available'] == 'Yes').mean():.0%}")
        c[2].metric("Genuine external cohort", f"{(df['External cohort evaluation'] == 'Yes').mean():.0%}")
        c[3].metric("Median reporting score", f"{df['Score (0-14)'].median():.0f} / 14")
        c[4].metric("High reporting quality", f"{(df['Reporting quality'] == 'High').mean():.0%}")

        left, right = st.columns(2)
        with left:
            t = df.groupby(["Year", "Architecture family"]).size().reset_index(name="Studies")
            st.altair_chart(
                alt.Chart(t, title="Architecture family by year").mark_bar().encode(
                    x=alt.X("Year:O"), y="Studies:Q",
                    color=alt.Color("Architecture family:N", legend=alt.Legend(orient="bottom", columns=2)),
                    tooltip=["Year", "Architecture family", "Studies"],
                ).properties(height=380),
                width="stretch",
            )
        with right:
            v = split_multi(df["BraTS versions"]).value_counts().reset_index()
            v.columns = ["BraTS version", "Studies"]
            st.altair_chart(
                alt.Chart(v, title="BraTS releases used (studies can use several)").mark_bar().encode(
                    x=alt.X("BraTS version:N", sort=None), y="Studies:Q", tooltip=["BraTS version", "Studies"]
                ).properties(height=380),
                width="stretch",
            )

        l2, r2 = st.columns(2)
        with l2:
            d = df["Dimensionality"].value_counts().reset_index()
            d.columns = ["Dimensionality", "Studies"]
            st.altair_chart(
                alt.Chart(d, title="Dimensionality").mark_arc(innerRadius=60).encode(
                    theta="Studies:Q", color="Dimensionality:N", tooltip=["Dimensionality", "Studies"]
                ).properties(height=300),
                width="stretch",
            )
        with r2:
            m = split_multi(df["Metrics reported"]).value_counts().reset_index()
            m.columns = ["Metric", "Studies"]
            st.altair_chart(
                alt.Chart(m, title="Metrics reported").mark_bar().encode(
                    y=alt.Y("Metric:N", sort="-x"), x="Studies:Q", tooltip=["Metric", "Studies"]
                ).properties(height=300),
                width="stretch",
            )

        l3, r3 = st.columns(2)
        with l3:
            a = split_multi(df["Attention mechanisms"]).value_counts().reset_index()
            a.columns = ["Attention mechanism", "Studies"]
            st.altair_chart(
                alt.Chart(a, title="Attention mechanisms").mark_bar().encode(
                    y=alt.Y("Attention mechanism:N", sort="-x"), x="Studies:Q",
                    tooltip=["Attention mechanism", "Studies"],
                ).properties(height=300),
                width="stretch",
            )
        with r3:
            lo = split_multi(df["Loss functions"]).value_counts().reset_index()
            lo.columns = ["Loss function", "Studies"]
            st.altair_chart(
                alt.Chart(lo, title="Loss functions").mark_bar().encode(
                    y=alt.Y("Loss function:N", sort="-x"), x="Studies:Q", tooltip=["Loss function", "Studies"]
                ).properties(height=300),
                width="stretch",
            )

# ---- Explorer
GROUPS = {
    "Study profile": ["Study ID", "Citation", "Title", "Journal / venue", "Year", "Doc type", "DOI link",
                      "BraTS versions", "Other datasets", "MRI modalities"],
    "Architecture": ["Study ID", "Citation", "Architecture family", "Dimensionality",
                     "Backbones / components mentioned", "Attention mechanisms", "Loss functions",
                     "Pretraining / transfer learning", "Ensemble", "Data augmentation", "Framework / library",
                     "Stated novelty (first proposal sentence)"],
    "Evaluation": ["Study ID", "Citation", "Evaluation protocol", "Official BraTS platform used", "Split level",
                   "External cohort evaluation", "Metrics reported", "WT/TC/ET reported", "HD95 reported",
                   "Lesion-wise metrics", "Variability reported (SD/CI/IQR)", "Statistical testing",
                   "Missing-modality evaluation"],
    "Translation / reproducibility": ["Study ID", "Citation", "Parameters (M)", "GFLOPs", "Model scale",
                                      "GPU / hardware", "Inference time (text)", "Code available",
                                      "Domain adaptation / generalisation", "Federated / privacy",
                                      "XAI / uncertainty", "BraTS-Africa / SSA data", "Clinician involvement",
                                      "Ethics statement", "Data availability statement"],
    "Reporting quality": ["Study ID", "Citation", "Year"] + [c for c in studies.columns if re.match(r"Q\d+ ", c)] + ["Score (0-14)", "Reporting quality"],
    "All columns": list(studies.columns),
}

with tab_explore:
    st.subheader("Study explorer")
    group = st.radio("Column group (mirrors the workbook sheets)", list(GROUPS), horizontal=True)
    cols = [c for c in GROUPS[group] if c in df.columns]
    cfg = {
        "DOI link": st.column_config.LinkColumn("DOI", display_text=r"https://doi.org/(.*)"),
        "Year": st.column_config.NumberColumn(format="%d"),
    }
    st.caption("Click a row to see the full record below. Click a column header to sort.")
    event = st.dataframe(
        df[cols], hide_index=True, width="stretch", height=460,
        column_config=cfg, on_select="rerun", selection_mode="single-row", key=f"tbl_{group}",
    )
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download filtered rows (CSV)", df.drop(columns=["DOI link"]).to_csv(index=False),
                       "study_matrix_filtered.csv", "text/csv")
    d2.download_button("⬇️ Download full matrix (CSV)", studies.drop(columns=["DOI link"]).to_csv(index=False),
                       "study_matrix_full.csv", "text/csv")

    sel = event.selection.rows if event and event.selection else []
    if sel:
        row = df.iloc[sel[0]]
        st.divider()
        st.markdown(f"### {row['Citation']}  `{row['Study ID']}`")
        st.markdown(f"**{row['Title']}**")
        if pd.notna(row["DOI link"]):
            st.markdown(f"[{row['DOI']}]({row['DOI link']}) · {row['Journal / venue']}")
        for name, gcols in list(GROUPS.items())[1:5]:
            with st.expander(name, expanded=(name == "Architecture")):
                for c in gcols:
                    if c in ("Study ID", "Citation"):
                        continue
                    v = row[c]
                    st.markdown(f"**{c}:** {v if pd.notna(v) else '—'}")
        with st.expander("Reporting-quality checklist"):
            qs = [c for c in studies.columns if re.match(r"Q\d+ ", c)]
            st.write(f"Score **{row['Score (0-14)']:.0f}/14** → **{row['Reporting quality']}**")
            st.dataframe(pd.DataFrame({"Item": qs, "Answer": [row[q] for q in qs]}),
                         hide_index=True, width="stretch")

# ---- Reporting quality
with tab_quality:
    st.subheader("Reporting quality")
    st.caption("14-item checklist. High ≥ 10/14, Moderate 6–9, Low < 6. 'NA' items are excluded from the denominator.")
    if df.empty:
        st.warning("No studies match the current filters.")
    else:
        qcols = [c for c in studies.columns if re.match(r"Q\d+ ", c)]
        rows = []
        for q in qcols:
            assessable = df[q].isin(["Yes", "No"])
            rows.append({"Item": q, "% Yes": (df.loc[assessable, q] == "Yes").mean() if assessable.any() else 0,
                         "n Yes": int((df[q] == "Yes").sum()), "n NA": int((df[q] == "NA").sum())})
        qt = pd.DataFrame(rows)
        st.altair_chart(
            alt.Chart(qt, title="Proportion of studies meeting each item (of assessable)").mark_bar().encode(
                y=alt.Y("Item:N", sort=qcols), x=alt.X("% Yes:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                tooltip=["Item", alt.Tooltip("% Yes:Q", format=".1%"), "n Yes", "n NA"],
            ).properties(height=420),
            width="stretch",
        )
        a, b = st.columns(2)
        with a:
            cat = df["Reporting quality"].value_counts().reindex(RQ_ORDER).fillna(0).reset_index()
            cat.columns = ["Category", "Studies"]
            st.altair_chart(
                alt.Chart(cat, title="Reporting-quality category").mark_bar().encode(
                    x=alt.X("Category:N", sort=RQ_ORDER), y="Studies:Q", tooltip=["Category", "Studies"]
                ).properties(height=300),
                width="stretch",
            )
        with b:
            yq = df.groupby("Year")["Score (0-14)"].mean().reset_index(name="Mean score")
            st.altair_chart(
                alt.Chart(yq, title="Mean reporting score by year").mark_line(point=True).encode(
                    x=alt.X("Year:O"), y=alt.Y("Mean score:Q", scale=alt.Scale(domain=[0, 14])),
                    tooltip=["Year", alt.Tooltip("Mean score:Q", format=".2f")],
                ).properties(height=300),
                width="stretch",
            )

# ---- External validation
with tab_ext:
    st.subheader("External-cohort evaluation")
    e = ext_map.copy()
    n_claimed_bad = int((studies["External cohort evaluation"] == "Claimed, not genuine").sum())
    st.caption(
        "Studies whose external cohort was verified as genuinely external to the training data. "
        f"A further {n_claimed_bad} studies claimed external evaluation that did not hold up; "
        "find them with the sidebar filter *External cohort evaluation → Claimed, not genuine*."
    )
    if "Status" in e.columns and e["Status"].nunique() > 1:
        status = st.multiselect("Status", sorted(e["Status"].dropna().unique()),
                                default=sorted(e["Status"].dropna().unique()))
        e = e[e["Status"].isin(status)]
    k = st.columns(3)
    k[0].metric("Studies with genuine external cohort", len(e))
    k[1].metric("Claimed, not genuine", n_claimed_bad)
    k[2].metric("Largest external n", f"{int(e['Largest external n'].max())}" if e["Largest external n"].notna().any() else "—")
    st.dataframe(e, hide_index=True, width="stretch", height=480)
    st.download_button("⬇️ Download external map (CSV)", e.to_csv(index=False), "external_map.csv", "text/csv")

# ---- Themes
with tab_themes:
    st.subheader("Thematic study lists")
    th = themes_raw.iloc[2:].copy()
    th.columns = ["Theme", "n", "% of all included", "Studies"]
    th = th.dropna(subset=["Theme"])
    th["n"] = pd.to_numeric(th["n"], errors="coerce")
    th["% of all included"] = pd.to_numeric(th["% of all included"], errors="coerce")
    st.dataframe(
        th[["Theme", "n", "% of all included"]], hide_index=True, width="stretch",
        column_config={"% of all included": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=1)},
    )
    pick = st.selectbox("Show the studies in a theme", th["Theme"])
    lst = th.loc[th["Theme"] == pick, "Studies"].iloc[0]
    st.write(f"**{pick}** — {len(str(lst).split(';'))} studies")
    st.write(lst)
    st.caption("Tip: use the sidebar's *Must belong to theme(s)* filter to explore any theme in the Study explorer.")

# ---- Synthesis tables
with tab_syn:
    st.subheader("Synthesis tables (whole review, unfiltered)")
    for blk in synthesis:
        if not blk["columns"]:
            st.caption(blk["title"])
            continue
        tbl = pd.DataFrame(blk["rows"], columns=blk["columns"])
        with st.expander(blk["title"]):
            st.dataframe(tbl, hide_index=True, width="stretch")

# ---- About
with tab_about:
    st.subheader("About this resource")
    st.markdown(
        """
**How to use it**

1. Narrow the set of studies with the sidebar filters.
2. Browse sheets in *Study explorer*. Click any row for the complete record.
3. Download the filtered table or the full matrix as CSV.

**Sheets in the source workbook**

| Sheet | Content |
|---|---|
| Study_Profile | Citation, venue, year, datasets, BraTS versions, modalities |
| Architecture | Architecture family, backbones, attention, losses, pretraining, novelty |
| Evaluation | Protocol, split level, metrics, external cohort, statistics |
| Translation | Model size, hardware, code, ethics, data availability |
| Reporting_Quality | 14-item checklist and category |
| External_Map | Audit of claimed external cohorts |
| Theme_Matrix / Themes | Binary theme flags and per-theme study lists |

**Citing this resource:** The accompanying systematic review is currently under review. Citation details will be added upon publication.
"""
    )
