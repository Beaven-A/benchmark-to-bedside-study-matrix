"""Convert Study_Matrix.xlsx (cached formula values) into CSVs used by the app.
Re-run this whenever you update the workbook:  python build_data.py path/to/Study_Matrix.xlsx
(Open + save the workbook in Excel first so formula values are cached.)"""
import sys, pandas as pd
src = sys.argv[1] if len(sys.argv) > 1 else "Study_Matrix.xlsx"
sheets = pd.read_excel(src, sheet_name=None, keep_default_na=False, na_values=[""])  # cached values; keeps "NA"/"None" text
def clean(df): return df.dropna(how="all").dropna(axis=1, how="all")

prof, arch, ev, tr, rq, th = (clean(sheets[n]) for n in
    ["Study_Profile","Architecture","Evaluation","Translation","Reporting_Quality","Theme_Matrix"])
base = prof.copy()
for df, drop in [(arch, ["Citation"]), (ev, ["Citation","External cohort evaluation"]),
                 (tr, ["Citation","BraTS-Africa / SSA data"]),
                 (rq, ["Citation","Year"]), (th, ["Citation","Code available","Statistical testing","Ensemble"])]:
    d = df.drop(columns=[c for c in drop if c in df.columns])
    clash = [c for c in d.columns if c in base.columns and c != "Study ID"]
    d = d.rename(columns={c: f"{c} (theme)" for c in clash})
    base = base.merge(d, on="Study ID", how="left")
if base["Reporting quality"].isna().all() or base["Model scale"].isna().all():
    sys.exit("Formula results are not cached in this workbook. Open it in Excel, save, and re-run.")
base.to_csv("data/studies.csv", index=False)

ext = clean(sheets["External_Map"]); ext.to_csv("data/external_map.csv", index=False)
themes = clean(sheets["Themes"]); themes.to_csv("data/themes.csv", index=False, header=False)
import json
raw = pd.read_excel(src, sheet_name="Synthesis", header=None, keep_default_na=False, na_values=[""])
blocks, cur = [], []
for _, r in raw.iterrows():
    if r.isna().all():
        if cur: blocks.append(cur); cur = []
    else:
        cur.append(r)
if cur: blocks.append(cur)
out = []
for blk in blocks:
    t = pd.DataFrame(blk).reset_index(drop=True)
    hdr = [(str(int(h)) if isinstance(h, float) and h == int(h) else str(h)) if pd.notna(h) else "" for h in t.iloc[0]]
    body = t.iloc[1:].dropna(axis=1, how="all")
    keep = [i for i, h in enumerate(hdr) if (h or i in body.columns)]
    if len(t) < 2:   # footnote row
        out.append({"title": hdr[0], "columns": [], "rows": []}); continue
    rows = [[None if pd.isna(v) else (int(v) if isinstance(v, float) and v == int(v) else (v.item() if hasattr(v, "item") else v)) for v in t.iloc[j, keep]] for j in range(1, len(t))]
    out.append({"title": hdr[0], "columns": [hdr[i] or f"col{i}" for i in keep], "rows": rows})
json.dump(out, open("data/synthesis.json", "w"), ensure_ascii=False, default=str)
print(base.shape, ext.shape)
