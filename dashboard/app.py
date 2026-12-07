import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import ALL, Dash, Input, Output, State, ctx, dash_table, dcc, html
from dash.exceptions import PreventUpdate
from dash.dash_table.Format import Format, Scheme
from plotly.subplots import make_subplots

DATA = Path(__file__).resolve().parent / "data"

patients = pd.read_csv(DATA / "patients.csv")
evaluation = pd.read_csv(DATA / "evaluation.csv")
stability = pd.read_csv(DATA / "stability.csv")
clin_tests = pd.read_csv(DATA / "clinical_tests.csv")
biomarkers = pd.read_csv(DATA / "biomarkers.csv")
layer_contrib = pd.read_csv(DATA / "layer_contribution.csv", index_col=0)
layer_contrib = layer_contrib.loc[["RNA", "Protein", "CNV", "Mutation"]]
layer_corr = pd.read_csv(DATA / "layer_correlation.csv", index_col=0)
convergence = pd.read_csv(DATA / "convergence.csv")
params = json.loads((DATA / "snf_parameters.json").read_text())

_npz = np.load(DATA / "matrices.npz")
MATS = {k: _npz[k] for k in _npz.files}
_feat = np.load(DATA / "features.npz")
FEAT_VALUES = _feat["values"]
FEAT_INDEX = {name: i for i, name in enumerate(_feat["names"])}

N = len(patients)
FINAL_K = int(patients["Cluster"].nunique())
CLUSTERS = sorted(patients["Cluster"].unique())
SIZES = patients["Cluster"].value_counts().sort_index()
ORDER = np.argsort(patients["Cluster"].to_numpy(), kind="stable")
BOUNDS = np.cumsum(np.bincount(patients["Cluster"].to_numpy() - 1))[:-1]
ORDERED_IDS = patients["Patient_ID"].to_numpy()[ORDER]

NAVY, BLUE = "#16396F", "#3B82C4"
CLUSTER_COLORS = ["#E8731A", "#1F5FAE", "#17A3A0", "#F2B134", "#6D5BD0", "#19A974", "#C0392B", "#5B6B80"]
MODALITY_COLORS = {"RNA": "#35B6C4", "Protein": "#F2B134", "CNV": "#A58BDB", "Mutation": "#B5D957"}
CAT_COLORS = {
    "Positive": "#3B82C4", "Negative": "#16396F",
    "Indeterminate": "#8795A8", "Equivocal": "#8795A8",
    "Not Performed": "#B3C2D6", "Performed but Not Available": "#97A5B8", "Not Available": "#97A5B8",
    "Missing (NaN)": "#DDE8F5", "Missing": "#DDE8F5",
    "infiltrating ductal carcinoma": "#3B82C4", "infiltrating lobular carcinoma": "#16396F",
    "Alive (0)": "#3B82C4", "Deceased (1)": "#16396F",
}
NETWORKS = {"RNA": "rna", "Protein": "protein", "CNV": "cnv", "Mutation": "mutation", "Fused (SNF)": "fused"}
LAYER_INFO = {
    "RNA": ("RNA expression", "continuous, z-scored", "Euclidean"),
    "Protein": ("Protein abundance", "continuous (signed), z-scored", "Euclidean"),
    "CNV": ("Copy number", "discrete scores -2 … +2", "Manhattan"),
    "Mutation": ("Somatic mutation", "binary 0 / 1", "Jaccard"),
}
GRAPH_CONFIG = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}}


def ccolor(c):
    return CLUSTER_COLORS[(int(c) - 1) % len(CLUSTER_COLORS)]


def style(fig, height=420, title=None):
    fig.update_layout(
        template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height, title=dict(text=title, x=0.01, font_size=15) if title else None,
        font=dict(family="Inter, Arial, sans-serif", size=13, color="#1E2A3B"),
        margin=dict(l=55, r=20, t=55 if title else 25, b=45),
        legend=dict(orientation="h", y=-0.18), hoverlabel=dict(font_size=12),
    )
    fig.update_xaxes(gridcolor="#E3EDF8", linecolor="#DDE8F5", zerolinecolor="#DDE8F5")
    fig.update_yaxes(gridcolor="#E3EDF8", linecolor="#DDE8F5", zerolinecolor="#DDE8F5")
    return fig


def graph(fig=None, id=None, height=420):
    kwargs = dict(config=GRAPH_CONFIG, style={"height": f"{height}px"})
    if id:
        kwargs["id"] = id
    if fig is not None:
        kwargs["figure"] = fig
    return dcc.Graph(**kwargs)


def card(*children, className="", **kw):
    return html.Div(list(children), className=f"card {className}".strip(), **kw)


NAV = {"kpi-patients": "patients", "kpi-features": "biomarkers", "kpi-k": "clusters", "kpi-sil": "clusters",
       "step-1": "methods", "step-2": "methods", "step-3": "networks", "step-4": "networks", "step-5": "clusters", "step-6": "clinical"}


def nav_props(slot):
    return {"id": {"type": "nav", "slot": slot}, "n_clicks": 0}


def kpi(value, label, sub=None, icon="fa-circle", tone="blue", slot=None):
    body = html.Div([
        html.Div(html.I(className=f"fa-solid {icon}"), className=f"icon-bubble tone-{tone}"),
        html.Div([html.Div(value, className="value"), html.Div(label, className="label"),
                  html.Div(sub, className="sub") if sub else None]),
    ], className="kpi-inner")
    return card(body, className="kpi clickable" if slot else "kpi", **(nav_props(slot) if slot else {}))


def panel(title, icon, *children):
    return html.Div([
        html.Div([html.I(className=f"fa-solid {icon}"), html.Span(title)], className="panel-head"),
        html.Div(list(children), className="panel-body"),
    ], className="panel")


def html_table(df):
    head = html.Thead(html.Tr([html.Th(c) for c in df.columns]))
    body = html.Tbody([html.Tr([html.Td(v) for v in row]) for row in df.itertuples(index=False)])
    return html.Table([head, body], className="simple")


def control(label, component):
    return html.Div([html.Label(label), component], className="control")


def pill(text, color):
    return html.Span(text, className="pill", style={"background": color})


def stat_line(label, value):
    return html.Div([html.Span(label), html.Span(value)], className="stat-line")


def fmt_q(q):
    return "<1e-300" if q < 1e-300 else f"{q:.1e}"


@lru_cache(maxsize=None)
def heat_matrix(key):
    W = MATS[key].astype(float)[np.ix_(ORDER, ORDER)]
    off = W[~np.eye(N, dtype=bool)]
    lo, hi = np.percentile(off, [1, 99])
    Z = np.clip((W - lo) / (hi - lo), 0, 1)
    np.fill_diagonal(Z, np.nan)
    return np.round(Z, 3)


def heatmap_figure(items):
    fig = make_subplots(rows=1, cols=len(items), subplot_titles=[t for _, t in items], horizontal_spacing=0.07)
    for i, (key, _) in enumerate(items, start=1):
        fig.add_trace(go.Heatmap(z=heat_matrix(key), x=ORDERED_IDS, y=ORDERED_IDS, coloraxis="coloraxis",
                                 hovertemplate="%{y}<br>%{x}<br>relative similarity %{z:.2f}<extra></extra>"), 1, i)
        for b in BOUNDS:
            fig.add_vline(x=b - 0.5, line_color="white", line_width=2, row=1, col=i)
            fig.add_hline(y=b - 0.5, line_color="white", line_width=2, row=1, col=i)
        fig.update_xaxes(showticklabels=False, constrain="domain", row=1, col=i)
        fig.update_yaxes(showticklabels=False, autorange="reversed", constrain="domain",
                         scaleanchor="x" if i == 1 else "x2", row=1, col=i)
    fig.update_layout(coloraxis=dict(colorscale="Viridis", colorbar=dict(title="relative<br>similarity", thickness=14)))
    return style(fig, height=560 if len(items) == 2 else 640)


def within_between_figure():
    labels = patients["Cluster"].to_numpy()
    same = labels[:, None] == labels[None, :]
    eye = np.eye(N, dtype=bool)
    names, ratios = [], []
    for name, key in NETWORKS.items():
        W = MATS[key].astype(float)
        ratios.append(W[same & ~eye].mean() / W[~same].mean())
        names.append(name)
    colors = [BLUE if n != "Fused (SNF)" else NAVY for n in names]
    fig = go.Figure(go.Bar(x=names, y=ratios, marker_color=colors, text=[f"{r:.2f}" for r in ratios], textposition="outside"))
    fig.add_hline(y=1, line_dash="dash", line_color="#5B6B80")
    fig.update_yaxes(title="within / between similarity", rangemode="tozero")
    return style(fig, 340, "Do the final clusters show up in each network?")


def layer_contribution_figure():
    fig = go.Figure()
    for col, color in zip(layer_contrib.columns, ["#A9C9EE", "#3B82C4", "#16396F"]):
        k = col.split("_k")[-1]
        fig.add_trace(go.Bar(x=layer_contrib.index, y=layer_contrib[col], name=f"K = {k}", marker_color=color))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="ARI vs fused clustering")
    return style(fig, 340, "How closely does each single layer agree with the fused clustering?")


def convergence_figure():
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=convergence["iteration"], y=convergence["mean_matrix_change"], name="mean change of fused matrix",
                             mode="lines+markers", line_color=NAVY))
    fig.add_trace(go.Scatter(x=convergence["iteration"], y=convergence["view_disagreement"], name="disagreement between layers",
                             mode="lines+markers", line_color=BLUE))
    fig.update_yaxes(type="log", title="value (log scale)")
    fig.update_xaxes(title="SNF iteration")
    return style(fig, 340, "SNF convergence")


def correlation_figure():
    fig = go.Figure(go.Heatmap(z=layer_corr.values, x=layer_corr.columns, y=layer_corr.index, zmin=0, zmax=1,
                               colorscale=[[0, "#F3F8FE"], [0.5, "#A9C9EE"], [1, "#16396F"]], text=np.round(layer_corr.values, 2), texttemplate="%{text}",
                               colorbar=dict(thickness=12)))
    fig.update_yaxes(autorange="reversed")
    return style(fig, 340, "Correlation between the networks")


def evaluation_figure():
    ev = evaluation.sort_values("K")
    sel = [FINAL_K if k == FINAL_K else None for k in ev["K"]]
    panels = [("silhouette_distance", "Silhouette (higher = better separated)"),
              ("eigengap_at_K", "Eigengap at K (higher = stronger case for K)"),
              ("subsample80_ARI_mean", "Stability: ARI on 80% subsamples"),
              ("min_size_frac", "Smallest cluster (% of patients)")]
    fig = make_subplots(rows=2, cols=2, subplot_titles=[t for _, t in panels], vertical_spacing=0.16, horizontal_spacing=0.09)
    for i, (col, _) in enumerate(panels):
        r, c = divmod(i, 2)
        y = ev[col] * (100 if col == "min_size_frac" else 1)
        fig.add_trace(go.Scatter(x=ev["K"], y=y, mode="lines+markers", line_color=NAVY, showlegend=False,
                                 marker=dict(size=[13 if k == FINAL_K else 7 for k in ev["K"]],
                                             color=[CLUSTER_COLORS[0] if k == FINAL_K else NAVY for k in ev["K"]]),
                                 hovertemplate="K=%{x}<br>%{y:.3f}<extra></extra>"), r + 1, c + 1)
        fig.update_xaxes(dtick=1, row=r + 1, col=c + 1)
    fig.add_hline(y=5, line_dash="dash", line_color="#3B82C4", annotation_text="5% rule", row=2, col=2)
    return style(fig, 560)


def scatter_figure(k):
    labels = patients[f"K{k}"]
    fig = go.Figure()
    for c in sorted(labels.unique()):
        m = labels == c
        fig.add_trace(go.Scatter(x=patients.loc[m, "x"], y=patients.loc[m, "y"], mode="markers", name=f"Cluster {c} (n={m.sum()})",
                                 marker=dict(size=8, color=ccolor(c), opacity=0.85, line=dict(width=0.5, color="white")),
                                 customdata=patients.loc[m, "Patient_ID"],
                                 hovertemplate="%{customdata}<extra>Cluster " + str(c) + "</extra>"))
    fig.update_xaxes(title="Spectral coordinate 1", zeroline=False)
    fig.update_yaxes(title="Spectral coordinate 2", zeroline=False)
    return style(fig, 460, f"Patients in the fused-network spectral embedding (K = {k})")


def sizes_figure(k):
    counts = patients[f"K{k}"].value_counts().sort_index()
    fig = go.Figure(go.Bar(x=[f"Cluster {c}" for c in counts.index], y=counts.values, marker_color=[ccolor(c) for c in counts.index],
                           text=[f"{v} ({100 * v / N:.0f}%)" for v in counts.values], textposition="outside"))
    fig.update_yaxes(title="Patients", range=[0, counts.max() * 1.18])
    return style(fig, 460, "Cluster sizes")


CLIN_VARS = {"ER Status": "ER.Status", "PR Status": "PR.Status", "HER2 Status": "HER2.Final.Status",
             "Histological type": "histological.type", "Vital status": "vital.status"}


def clinical_series(label):
    col = CLIN_VARS[label]
    s = patients[col]
    if col == "vital.status":
        return s.map({0: "Alive (0)", 1: "Deceased (1)"}).fillna("Missing")
    return s.fillna("Missing (NaN)")


def clinical_figure(label):
    s = clinical_series(label)
    counts = pd.crosstab(patients["Cluster"], s)
    pct = counts.div(counts.sum(axis=1), axis=0) * 100
    priority = ["Positive", "Negative"]
    cats = [c for c in priority if c in counts.columns] + [c for c in counts.columns if c not in priority]
    fig = go.Figure()
    for cat in cats:
        fig.add_trace(go.Bar(
            x=[f"Cluster {c}<br>(n={SIZES[c]})" for c in pct.index], y=pct[cat], name=cat,
            marker_color=CAT_COLORS.get(cat, "#999"),
            text=[f"{v:.0f}%" if v >= 4 else "" for v in pct[cat]], textposition="inside",
            customdata=counts[cat], hovertemplate=f"{cat}<br>%{{y:.1f}}% of cluster (n=%{{customdata}})<extra></extra>"))
    fig.update_layout(barmode="stack", bargap=0.3)
    fig.update_yaxes(title="% of patients in cluster", range=[0, 100])
    return style(fig, 460, f"{label} by cluster")


def clinical_stats(label):
    row = clin_tests[(clin_tests["variable"] == label) & (clin_tests["table_type"] == "test_summary")].iloc[0]
    q = row["p_adj_BH"]
    significant = q < 0.05
    return card(
        html.H3("Statistical test"),
        pill("Associated with clusters" if significant else "No evidence of association", BLUE if significant else "#97A5B8"),
        html.Div(style={"height": "8px"}),
        stat_line("Test", row["test"]),
        stat_line("Patients tested", f"{int(row['n_tested'])}"),
        stat_line("Excluded (missing / uninformative)", f"{int(row['n_excluded_missing_or_uninformative'])}"),
        stat_line("Effect size (Cramér's V)", f"{row['effect_cramers_v']:.2f}"),
        stat_line("BH-adjusted p (q)", fmt_q(q)),
        html.P("Missing, 'Not performed' and 'Indeterminate' patients are shown in grey but left out of the test; "
               "they are never treated as negative.", className="caption"),
        html.P("ER/PR caveat: ESR1 and PGR are part of the RNA and protein layers, so this link partly reflects the "
               "same biology measured twice. It is not independent confirmation of a subtype.", className="caption")
        if label in ("ER Status", "PR Status") else None,
    )


biomarkers["sign"] = np.where(biomarkers["highest_cluster"] == CLUSTERS[-1], 1, -1)
biomarkers["signed_effect"] = biomarkers["effect"] * biomarkers["sign"]
biomarkers["neglogq"] = -np.log10(biomarkers["p_adj_BH"].clip(lower=1e-300))
biomarkers = biomarkers.sort_values("effect", ascending=False).reset_index(drop=True)


def bm_subset(modality):
    return biomarkers if modality == "All" else biomarkers[biomarkers["modality"] == modality]


def bm_table_data(modality):
    rows = []
    for r in bm_subset(modality).itertuples():
        if r.modality == "Mutation":
            c1, c2 = f"{r.freq_c1 * 100:.0f}% mutated", f"{r.freq_c2 * 100:.0f}% mutated"
        else:
            c1, c2 = f"median {r.median_c1:.2f}", f"median {r.median_c2:.2f}"
        rows.append({"gene": r.gene_or_feature, "layer": r.modality, "effect": round(r.effect, 3),
                     "higher": f"Cluster {r.highest_cluster}", "q": r.p_adj_BH, "c1": c1, "c2": c2, "feature": r.feature})
    return rows


def volcano_figure(modality):
    sub = bm_subset(modality)
    fig = go.Figure()
    for mod, color in MODALITY_COLORS.items():
        s = sub[sub["modality"] == mod]
        if s.empty:
            continue
        fig.add_trace(go.Scattergl(x=s["signed_effect"], y=s["neglogq"], mode="markers", name=mod,
                                   marker=dict(size=6, color=color, opacity=0.65),
                                   customdata=np.stack([s["gene_or_feature"], s["effect_type"], s["p_adj_BH"].map(fmt_q)], axis=-1),
                                   hovertemplate="<b>%{customdata[0]}</b><br>effect (%{customdata[1]}) %{x:.2f}<br>q = %{customdata[2]}<extra>" + mod + "</extra>"))
    top = sub.head(6)
    fig.add_trace(go.Scatter(x=top["signed_effect"], y=top["neglogq"], mode="text", text=top["gene_or_feature"], textposition="top center",
                             showlegend=False, hoverinfo="skip", textfont=dict(size=11)))
    fig.add_hline(y=-np.log10(0.05), line_dash="dash", line_color="#5B6B80", annotation_text="q = 0.05", annotation_position="bottom right")
    fig.add_vline(x=0, line_color="#B3C2D6")
    fig.update_xaxes(title=f"Signed effect size   ← higher in Cluster {CLUSTERS[0]}  |  higher in Cluster {CLUSTERS[-1]} →")
    fig.update_yaxes(title="-log10 (BH-adjusted q)")
    return style(fig, 480, "Candidate biomarkers (descriptive only)")


def feature_figure(feature):
    row = biomarkers[biomarkers["feature"] == feature].iloc[0]
    vals = FEAT_VALUES[:, FEAT_INDEX[feature]]
    cl = patients["Cluster"].to_numpy()
    fig = go.Figure()
    if row["modality"] in ("RNA", "Protein"):
        for c in CLUSTERS:
            fig.add_trace(go.Box(y=vals[cl == c], name=f"Cluster {c} (n={SIZES[c]})", marker_color=ccolor(c), boxpoints="all",
                                 jitter=0.45, pointpos=0, marker_size=4, line_width=1.5))
        fig.update_yaxes(title="measured value (original scale)")
    elif row["modality"] == "CNV":
        states = np.unique(vals)
        palette = {-2: "#35B6C4", -1: "#A9DDE3", 0: "#DDE8F5", 1: "#A9C9EE", 2: "#16396F"}
        for s in states:
            share = [100 * np.mean(vals[cl == c] == s) for c in CLUSTERS]
            fig.add_trace(go.Bar(x=[f"Cluster {c}" for c in CLUSTERS], y=share, name=f"score {int(s):+d}", marker_color=palette.get(int(s), "#999"),
                                 text=[f"{v:.0f}%" if v >= 4 else "" for v in share], textposition="inside"))
        fig.update_layout(barmode="stack")
        fig.update_yaxes(title="% of patients", range=[0, 100])
    else:
        share = [100 * np.mean(vals[cl == c] > 0) for c in CLUSTERS]
        fig.add_trace(go.Bar(x=[f"Cluster {c}" for c in CLUSTERS], y=share, marker_color=[ccolor(c) for c in CLUSTERS],
                             text=[f"{v:.0f}%" for v in share], textposition="outside"))
        fig.update_yaxes(title="% of patients with a mutation", range=[0, max(share) * 1.25 + 1])
    return style(fig, 420, f"{row['gene_or_feature']} ({row['modality']}) by cluster")


_sim = MATS["fused"].astype(float)
SORTED_OFFDIAG = np.sort(_sim[~np.eye(N, dtype=bool)])
BOUNDARY_N = int((patients["nbr_agreement"] < 0.6).sum())
PATIENT_LOOKUP = patients.set_index("Patient_ID")


def patient_view(pid):
    i = int(PATIENT_LOOKUP.loc[pid, "Patient_Index"])
    p = PATIENT_LOOKUP.loc[pid]
    row = _sim[i].copy()
    row[i] = -np.inf
    top = np.argsort(-row)[:10]
    pct = np.searchsorted(SORTED_OFFDIAG, row[top]) / len(SORTED_OFFDIAG) * 100
    nb = pd.DataFrame({"Rank": range(1, 11), "Patient": patients["Patient_ID"].iloc[top].values,
                       "Cluster": patients["Cluster"].iloc[top].values, "Similarity percentile": [f"{v:.2f}" for v in pct]})
    fig = go.Figure(go.Bar(x=nb["Similarity percentile"].astype(float), y=nb["Patient"], orientation="h",
                           marker_color=[ccolor(c) for c in nb["Cluster"]], text=[f"Cluster {c}" for c in nb["Cluster"]]))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="more similar than this % of all patient pairs", range=[float(nb["Similarity percentile"].astype(float).min()) - 1.5, 100])
    style(fig, 380, "10 most similar patients (fused network)")
    agree = p["nbr_agreement"]
    verdict = ("Clear member of its cluster" if agree >= 0.8 else
               "Somewhat mixed neighbourhood" if agree >= 0.6 else "Boundary patient: assignment is not secure")
    clinical = [stat_line(lbl, str(clinical_series(lbl).iloc[i])) for lbl in CLIN_VARS]
    summary = card(
        html.H3(pid), pill(f"Cluster {int(p['Cluster'])}", ccolor(p["Cluster"])),
        html.Div(style={"height": "10px"}),
        stat_line("Neighbours in same cluster", f"{agree * 100:.0f}% of top 20"),
        html.P(verdict, style={"fontWeight": 600, "margin": "8px 0"}),
        html.H4("Clinical labels", style={"marginTop": "12px"}), *clinical,
        html.P(f"{BOUNDARY_N} of {N} patients are 'boundary' patients (under 60% same-cluster neighbours).", className="caption"),
    )
    return summary, fig, html_table(nb)


def tab_overview():
    ev_final = evaluation[evaluation["K"] == FINAL_K].iloc[0]
    n_feat = sum(v for v in params["features"].values())
    sizes_txt = " / ".join(str(SIZES[c]) for c in CLUSTERS)
    er = patients[patients["ER.Status"].isin(["Positive", "Negative"])]
    er_pos = er.groupby("Cluster")["ER.Status"].apply(lambda s: (s == "Positive").mean() * 100)
    er_v = clin_tests.query("variable == 'ER Status' and table_type == 'test_summary'").iloc[0]["effect_cramers_v"]
    k3 = layer_contrib["ARI_vs_fused_k3"]
    ev_k = evaluation.sort_values("K")
    eg3 = evaluation.loc[evaluation["K"] == 3, "eigengap_at_K"].iloc[0]

    steps = [("Understand the data", "705 patients, 4 omics layers, clinical labels kept separate."),
             ("Preprocess each layer", "Scale RNA & protein; keep CNV scores and mutation 0/1 as they are."),
             ("Build one network per layer", "Patient-to-patient similarity, with a distance suited to each data type."),
             ("Fuse with SNF", "Cross-diffusion merges the four networks into one."),
             ("Cluster", "Spectral clustering; compare several K and check stability."),
             ("Interpret", "Compare clusters with clinical labels; rank candidate biomarkers.")]
    layer_rows = pd.DataFrame([{
        "Layer": name, "Features": params["features"][name], "Encoding": LAYER_INFO[name][1], "Distance": LAYER_INFO[name][2],
        "Agreement with fused clustering (ARI, K=3)": f"{k3[name]:.2f}"} for name in LAYER_INFO])

    return html.Div([
        html.Div([
            kpi(f"{N}", "patients", "same order in every layer", "fa-users", "blue", "kpi-patients"),
            kpi(f"{n_feat:,}", "omics features", "RNA · protein · CNV · mutation", "fa-database", "teal", "kpi-features"),
            kpi(f"K = {FINAL_K}", "selected clusters", f"sizes {sizes_txt}", "fa-circle-nodes", "violet", "kpi-k"),
            kpi(f"{ev_final['silhouette_distance']:.3f}", "silhouette score", "weak: patients form a continuum", "fa-chart-simple", "green", "kpi-sil"),
        ], className="grid grid-4"),
        html.H2("From raw data to clusters", className="section-title"),
        html.Div([card(html.Div(str(i + 1), className="num"), html.H4(t), html.P(d), className="step clickable", **nav_props(f"step-{i + 1}"))
                  for i, (t, d) in enumerate(steps)], className="grid grid-6"),
        html.Div([
            panel("Main findings", "fa-magnifying-glass-chart", html.H3("What the analysis found"), html.Ul([
                html.Li(f"Overall structure is weak: silhouette stays between {ev_k['silhouette_distance'].min():.3f} and "
                        f"{ev_k['silhouette_distance'].max():.3f} for every K tested."),
                html.Li(f"K = 2 is the best-supported split (eigengap {ev_final['eigengap_at_K']:.2f} vs {eg3:.2f} at K = 3) and is very "
                        f"stable (ARI {ev_final['subsample80_ARI_mean']:.2f} on 80% subsamples)."),
                html.Li(f"The clusters track ER status: among tested patients {er_pos[CLUSTERS[0]]:.0f}% are ER+ in Cluster {CLUSTERS[0]} vs "
                        f"{er_pos[CLUSTERS[-1]]:.0f}% in Cluster {CLUSTERS[-1]} (Cramér's V = {er_v:.2f}). PR behaves similarly."),
                html.Li("HER2 status and vital status are not associated with the clusters."),
                html.Li(f"RNA and protein agree most with the fused result (ARI {k3['RNA']:.2f} and {k3['Protein']:.2f} at K = 3); "
                        f"CNV ({k3['CNV']:.2f}) and mutation ({k3['Mutation']:.2f}) agree very little."),
            ])),
            panel("How to read these results", "fa-lightbulb", html.Ul([
                html.Li("Findings are exploratory. A cluster is a statistical grouping, not a validated cancer subtype."),
                html.Li("Every omics layer helped build the clusters, so biomarker p-values are descriptive. Rank by effect size, not p-value."),
                html.Li("Patient IDs are row numbers of the source file (source_row_######), not TCGA barcodes."),
                html.Li("Switch tabs above to explore networks, clusters, clinical links, biomarkers and single patients."),
            ])),
        ], className="grid grid-2"),
        html.H2("The four omics layers", className="section-title"),
        card(html_table(layer_rows)),
    ], className="tab-body")


def tab_networks():
    return html.Div([
        card(html.H3("Patient similarity networks, before and after fusion"),
             html.P("Each square is the patient-to-patient similarity matrix. Patients are sorted by final cluster (white lines separate "
                    "clusters), so a bright block on the diagonal means patients in the same cluster are similar.")),
        html.Div(style={"height": "14px"}),
        html.Div([
            control("Layer network", dcc.Dropdown(id="net-layer", options=[{"label": k, "value": k} for k in list(NETWORKS)[:-1]],
                                                  value="RNA", clearable=False)),
            control("View", dcc.RadioItems(id="net-view", value="side", className="radio-inline", options=[
                {"label": "Before vs after fusion", "value": "side"}, {"label": "Layer only", "value": "layer"},
                {"label": "Fused only", "value": "fused"}])),
        ], className="controls"),
        card(graph(id="net-heatmap", height=640),
             html.P("Colour scale is clipped at the 1st–99th percentile of each network so that the networks can be compared by eye.",
                    className="caption")),
        html.H2("Evidence from the numbers", className="section-title"),
        html.Div([card(graph(within_between_figure(), height=340),
                       html.P("Within-cluster similarity divided by between-cluster similarity (1 = no cluster structure). The fused "
                              "network is highest partly because the clusters were derived from it.", className="caption")),
                  card(graph(layer_contribution_figure(), height=340),
                       html.P("At K = 2 no single layer's own two-cluster solution matches the fused split (ARI close to 0).", className="caption"))],
                 className="grid grid-2"),
        html.Div(style={"height": "16px"}),
        html.Div([card(graph(correlation_figure(), height=340)), card(graph(convergence_figure(), height=340))], className="grid grid-2"),
    ], className="tab-body")


def tab_clusters():
    return html.Div([
        card(html.H3("How many clusters? Comparing K = 2 … 10"),
             html.P("No single metric decides. K = 2 stands out in the eigengap and stability panels, but the silhouette is low and "
                    "flat for every K, so the grouping is a supported choice, not a certain one."),
             graph(evaluation_figure(), height=560)),
        html.H2("Explore the clusters", className="section-title"),
        html.Div([control("Number of clusters (K)", dcc.Slider(id="k-slider", min=2, max=8, step=1, value=FINAL_K,
                                                              marks={k: str(k) for k in range(2, 9)}))],
                 className="controls", style={"maxWidth": "520px"}),
        html.Div(id="k-note", className="caption", style={"marginBottom": "10px"}),
        html.Div([card(graph(id="k-scatter", height=460)), card(graph(id="k-sizes", height=460))], className="grid grid-main"),
        html.H2("Stability checks", className="section-title"),
        card(html_table(stability.assign(ARI_vs_reference=stability["ARI_vs_reference"].round(3))
                        .rename(columns={"ARI_vs_reference": "ARI vs reference"})[["K", "test", "setting", "ARI vs reference"]]),
             html.P("ARI = 1 means identical clusters. Lower values show how much patients near the boundary move when the method is changed.",
                    className="caption")),
    ], className="tab-body")


def tab_clinical():
    return html.Div([
        html.Div([control("Clinical variable", dcc.Dropdown(id="clin-var", options=[{"label": k, "value": k} for k in CLIN_VARS],
                                                            value="ER Status", clearable=False))], className="controls"),
        html.Div([card(graph(id="clin-fig", height=440)), html.Div(id="clin-stats")], className="grid grid-main"),
        html.P("Clinical labels were never used to build the networks. They are compared with the clusters afterwards.", className="caption"),
    ], className="tab-body")


def tab_biomarkers():
    cols = [{"name": "Feature", "id": "gene"}, {"name": "Layer", "id": "layer"},
            {"name": "Effect size", "id": "effect", "type": "numeric", "format": Format(precision=3, scheme=Scheme.fixed)},
            {"name": "Higher in", "id": "higher"},
            {"name": "q (BH)", "id": "q", "type": "numeric", "format": Format(precision=1, scheme=Scheme.exponent)},
            {"name": f"Cluster {CLUSTERS[0]}", "id": "c1"}, {"name": f"Cluster {CLUSTERS[-1]}", "id": "c2"}]
    return html.Div([
        card(html.H3("Candidate biomarkers"),
             html.P("Every feature was tested against the clusters (BH-corrected within each layer). All features also helped build the "
                    "clusters, so treat these as candidates for validation in an independent cohort, not validated biomarkers. "
                    "Rank by effect size (ε² for RNA/protein/CNV, Cramér's V for mutation; the two are not directly comparable).")),
        html.Div(style={"height": "14px"}),
        html.Div([control("Layer", dcc.Dropdown(id="bm-modality", options=[{"label": m, "value": m} for m in ["All", "RNA", "Protein", "CNV", "Mutation"]],
                                                value="All", clearable=False))], className="controls"),
        html.Div([card(graph(id="bm-volcano", height=480)),
                  card(html.H4("Top features by effect size (click a row to plot it)"),
                       dash_table.DataTable(id="bm-table", columns=cols, data=bm_table_data("All"), page_size=12, sort_action="native",
                                            style_table={"overflowX": "auto"},
                                            style_cell={"fontFamily": "Inter, Arial, sans-serif", "color": "#1E2A3B", "backgroundColor": "rgba(0,0,0,0)", "fontSize": 13, "padding": "6px 8px", "textAlign": "left",
                                                        "border": "none", "borderBottom": "1px solid #E3EDF8"},
                                            style_header={"fontWeight": 700, "color": NAVY, "borderBottom": "2px solid #DDE8F5", "backgroundColor": "rgba(0,0,0,0)"},
                                            style_data_conditional=[{"if": {"state": "active"}, "backgroundColor": "#EAF2FC", "border": "1px solid #3B82C4"}]))],
                 className="grid grid-2"),
        html.H2("Look at one feature", className="section-title"),
        html.Div([control("Feature (type to search)", dcc.Dropdown(id="feat-select", clearable=False))], className="controls", style={"maxWidth": "420px"}),
        card(graph(id="feat-fig", height=420), html.Div(id="feat-note", className="caption")),
    ], className="tab-body")


def tab_patients():
    return html.Div([
        html.Div([control("Patient", dcc.Dropdown(id="pat-select", options=[{"label": p, "value": p} for p in patients["Patient_ID"]],
                                                  value=patients["Patient_ID"].iloc[0], clearable=False))],
                 className="controls", style={"maxWidth": "420px"}),
        html.Div([html.Div(id="pat-summary"), html.Div([card(graph(id="pat-fig", height=380)), html.Div(style={"height": "16px"}),
                                                        card(html.H4("Most similar patients"), html.Div(id="pat-table"))])],
                 className="grid", style={"gridTemplateColumns": "minmax(0,1fr) minmax(0,2fr)"}),
        html.P("Similarity comes from the fused network. 'Neighbours in same cluster' shows how firmly a patient belongs to its cluster.", className="caption"),
    ], className="tab-body")


METHODS_MD = f"""
### Pipeline

1. **Data understanding (Member 1).** 705 patients; RNA (604 features), protein (223), CNV (860), mutation (249). Clinical columns are kept apart from the omics features.
2. **RNA & protein preprocessing (Member 2).** Missing-value and outlier checks, constant/duplicate feature removal, feature-wise z-scoring. No extra log transform, because the source normalisation is unconfirmed.
3. **CNV & mutation preprocessing (Member 3).** CNV kept as discrete scores (-2 … +2); mutation kept as binary 0/1.
4. **Networks and SNF (Members 4 & 5).** One affinity network per layer, then fused by cross-diffusion (Wang et al., 2014).
5. **Clustering and interpretation (Member 5).** Spectral clustering on the fused network, K = 2 … 10, stability checks, clinical comparison, biomarker tests with Benjamini–Hochberg correction.

### SNF settings used

| Setting | Value |
|---|---|
| Neighbours (K) | {params['K_neighbours']} |
| Kernel scaling (mu) | {params['mu']} |
| Iterations (t) | {params['iterations']} |
| Distances | RNA {params['distance']['RNA']}, protein {params['distance']['Protein']}, CNV {params['distance']['CNV']}, mutation {params['distance']['Mutation']} |

These were fixed in advance and checked for sensitivity, not tuned. Member 4 is asked to confirm them.


### Limitations

- **Patient identity is unverified.** IDs are row positions in the source file. Alignment across layers is guaranteed within the file, but a row cannot be linked to a TCGA record.
- **Circularity.** Clinical labels were not used to build the clusters, but ESR1/PGR are in the RNA and protein layers, so the ER/PR association partly repeats the same biology.
- **Biomarker p-values are descriptive.** Features were tested against clusters derived from them, so a very large number come out 'significant'.
- **Normalisation of RNA and protein** in the source data is not confirmed.
"""


def tab_methods():
    return html.Div([card(dcc.Markdown(METHODS_MD))], className="tab-body")


TABS = {"overview": ("Overview", tab_overview), "networks": ("Networks", tab_networks), "clusters": ("Clusters", tab_clusters),
        "clinical": ("Clinical", tab_clinical), "biomarkers": ("Biomarkers", tab_biomarkers),
        "patients": ("Patient explorer", tab_patients), "methods": ("Methods & limits", tab_methods)}

FONT_AWESOME = "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.2/css/all.min.css"

app = Dash(__name__, title="SNF Patient Stratification", suppress_callback_exceptions=True, external_stylesheets=[FONT_AWESOME])
server = app.server

app.layout = html.Div([
    html.Div([
        html.Div(html.I(className="fa-solid fa-heart-pulse"), className="logo"),
        html.Div([
            html.H1("SNF Patient Stratification"),
            html.P("Breast cancer multi-omics · Similarity Network Fusion + spectral clustering"),
        ], className="titles"),
    ], className="header"),
    dcc.Tabs(id="tabs", value="overview", className="custom-tabs", children=[
        dcc.Tab(label=label, value=key, className=f"custom-tab tab-{key}", selected_className="custom-tab--selected")
        for key, (label, _) in TABS.items()]),
    html.Div(id="tab-content"),
    html.Div("OncoFusion - Dashboard", className="footer"),
], className="page")


@app.callback(Output("tab-content", "children"), Input("tabs", "value"))
def render_tab(tab):
    return TABS[tab][1]()


@app.callback(Output("tabs", "value"), Input({"type": "nav", "slot": ALL}, "n_clicks"), prevent_initial_call=True)
def navigate(_):
    trig = ctx.triggered_id
    if not trig or not ctx.triggered[0]["value"]:
        raise PreventUpdate
    return NAV[trig["slot"]]


@app.callback(Output("net-heatmap", "figure"), Input("net-layer", "value"), Input("net-view", "value"))
def update_network(layer, view):
    if view == "layer":
        return heatmap_figure([(NETWORKS[layer], f"{layer} network")])
    if view == "fused":
        return heatmap_figure([("fused", "Fused network (after SNF)")])
    return heatmap_figure([(NETWORKS[layer], f"{layer} network (before fusion)"), ("fused", "Fused network (after SNF)")])


@app.callback(Output("k-scatter", "figure"), Output("k-sizes", "figure"), Output("k-note", "children"), Input("k-slider", "value"))
def update_clusters(k):
    counts = patients[f"K{k}"].value_counts()
    notes = []
    if k != FINAL_K:
        notes.append(f"Exploration only: the clinical and biomarker results in this dashboard are for K = {FINAL_K}.")
    if counts.min() / N < 0.05:
        notes.append("At least one cluster holds under 5% of patients, so this K was excluded by the project's size rule.")
    return scatter_figure(k), sizes_figure(k), " ".join(notes)


@app.callback(Output("clin-fig", "figure"), Output("clin-stats", "children"), Input("clin-var", "value"))
def update_clinical(label):
    return clinical_figure(label), clinical_stats(label)


@app.callback(Output("bm-table", "data"), Output("bm-volcano", "figure"), Input("bm-modality", "value"))
def update_biomarker_table(modality):
    return bm_table_data(modality), volcano_figure(modality)


@app.callback(Output("feat-select", "options"), Output("feat-select", "value"),
              Input("bm-modality", "value"), Input("bm-table", "active_cell"), State("bm-table", "derived_viewport_data"))
def update_feature_choice(modality, active_cell, viewport):
    sub = bm_subset(modality)
    options = [{"label": f"{r.gene_or_feature} ({r.modality})", "value": r.feature} for r in sub.itertuples()]
    if ctx.triggered_id == "bm-table" and active_cell and viewport and active_cell["row"] < len(viewport):
        return options, viewport[active_cell["row"]]["feature"]
    return options, sub.iloc[0]["feature"]


@app.callback(Output("feat-fig", "figure"), Output("feat-note", "children"), Input("feat-select", "value"))
def update_feature(feature):
    r = biomarkers[biomarkers["feature"] == feature].iloc[0]
    note = (f"Effect size {r['effect']:.2f} ({r['effect_type']}), q = {fmt_q(r['p_adj_BH'])}; higher in Cluster {int(r['highest_cluster'])}. "
            "This feature also helped build the clusters, so the p-value is descriptive.")
    return feature_figure(feature), note


@app.callback(Output("pat-summary", "children"), Output("pat-fig", "figure"), Output("pat-table", "children"), Input("pat-select", "value"))
def update_patient(pid):
    return patient_view(pid)


if __name__ == "__main__":
    app.run(debug=True)
