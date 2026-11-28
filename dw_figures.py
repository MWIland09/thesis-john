# -*- coding: utf-8 -*-
"""dw_figures.py - figures from dw_results_<mode>/*.csv  (python dw_figures.py <DW_Final> [cal])"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1] if len(sys.argv) > 1 else "."
MODE = sys.argv[2] if len(sys.argv) > 2 else "cal"
R = os.path.join(D, "dw_results_" + MODE)
allp = pd.read_csv(os.path.join(D, "candidatos_dw.csv"), dtype={"cid": str}).set_index("cid")
allp.index = "c40_" + allp.index
wells = pd.read_csv(os.path.join(D, "wells_xy.csv"), index_col=0)
fs = pd.read_csv(os.path.join(R, "01_forecast_summary.csv"), index_col=0)
pts = allp.join(fs[["prior_sd", "post_sd", "percent_reduction"]], how="inner")
LBL = lambda n: n.upper().replace("_", "-").replace("PRIV-WELL", "Priv.")
BART, VAR = (494840, 5127450), (485690, 5129850)


def frame(ax, title):
    ax.set_aspect("equal"); ax.set_title(title, fontsize=9)
    ax.plot(wells.x, wells.y, "o", mfc="w", mec="k", ms=4, zorder=5)
    for n, r in wells.iterrows():
        ax.annotate(LBL(n), (r.x, r.y), xytext=(3, 3), textcoords="offset points", fontsize=6)
    for (x, y), t in ((BART, "Bartolovec"), (VAR, "Varaždin")):
        ax.plot(x, y, "P", ms=8, mfc="gold", mec="k", zorder=6)
        ax.annotate(t, (x, y), xytext=(4, -10), textcoords="offset points", fontsize=6)
    ax.tick_params(labelsize=6); ax.ticklabel_format(style="plain")


def field(ax, v, cmap, vmin, vmax, label, p=pts):
    sc = ax.scatter(p.x, p.y, c=v, s=8, marker="s", cmap=cmap, vmin=vmin, vmax=vmax, lw=0)
    cb = plt.colorbar(sc, ax=ax, shrink=0.75); cb.set_label(label, fontsize=7); cb.ax.tick_params(labelsize=6)
    ax.tricontour(pts.x, pts.y, pts.c40_sim, levels=[50], colors="k", linewidths=0.8)


# 1 ------------------------------------------------------------------ forecast uncertainty 2040
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
vmax = np.nanpercentile(pts.prior_sd, 98)
field(ax[0], pts.prior_sd, "viridis", 0, vmax, "prior σ (mg/L)"); frame(ax[0], "Prior σ of NO$_3$ in 2040 (layer 1)")
field(ax[1], pts.post_sd, "viridis", 0, vmax, "posterior σ (mg/L)"); frame(ax[1], "Posterior σ (calibration data)")
field(ax[2], pts.percent_reduction, "magma_r", 0, 100, "variance reduction (%)"); frame(ax[2], "Variance reduction")
fig.tight_layout(); fig.savefig(os.path.join(R, "fig1_uncertainty_2040.png"), dpi=150); plt.close(fig)

# 2 ------------------------------------------------------------------ existing data removed
mp = pd.read_csv(os.path.join(R, "02_removed_uvr_map.csv"), index_col=0)
cases = [c for c in mp.columns if c.startswith("well ")] + ["campaign 2006", "campaign 2019", "all heads"]
nc = 4; nr = int(np.ceil(len(cases) / nc))
fig, axs = plt.subplots(nr, nc, figsize=(4.3 * nc, 3.0 * nr))
for a, c in zip(axs.flat, cases):
    v = mp.loc[pts.index, c]
    field(a, v, "Reds", 0, 25 if c.startswith("well") else 200, "variance increase (%)")
    frame(a, "without " + LBL(c.replace("well ", "")))
for a in list(axs.flat)[len(cases):]:
    a.axis("off")
fig.tight_layout(); fig.savefig(os.path.join(R, "fig2_removed_existing_data.png"), dpi=140); plt.close(fig)

# 3 ------------------------------------------------------------------ new wells (131)
k = pd.read_csv(os.path.join(R, "04_131wells_single_uvr_key.csv"), index_col=0, dtype={0: str})
fcs = [("bart_40", "Bartolovec (pumped water) 2040"), ("varfc_40", "Varaždin point 2040"),
       ("psd_7_40", "PSD-7 2040"), ("priv_well_40", "Private well 2040")]
fig, axs = plt.subplots(2, 2, figsize=(15, 8))
for a, (f, t) in zip(axs.flat, fcs):
    a.tricontour(pts.x, pts.y, pts.c40_sim, levels=[50], colors="0.4", linewidths=0.8)
    sc = a.scatter(k.x, k.y, c=-k[f], s=22, cmap="YlGnBu", vmin=0, edgecolor="0.3", lw=0.3)
    cb = plt.colorbar(sc, ax=a, shrink=0.8); cb.set_label("variance reduction, one well (%)", fontsize=7)
    sq = pd.read_csv(os.path.join(R, f"04_131wells_sequence_{f}.csv"), index_col=0).head(5)
    a.plot(sq.x, sq.y, "*", ms=13, mfc="red", mec="k", zorder=7)
    for i, r in enumerate(sq.itertuples(), 1):
        a.annotate(str(i), (r.x, r.y), xytext=(5, 4), textcoords="offset points", fontsize=8, fontweight="bold")
    frame(a, f"{t}: worth of a new well sampled in 2027 (★ = sequential top 5)")
fig.tight_layout(); fig.savefig(os.path.join(R, "fig3_new_wells.png"), dpi=150); plt.close(fig)

# 4 ------------------------------------------------------------------ existing wells sampled in 2027
a27 = pd.read_csv(os.path.join(R, "03_existing2027_uvr_key.csv"), index_col=0).drop("base")
cols = ["bart_40", "varfc_40", "psd_5_40", "psd_7_40", "priv_well_40", "p_2500_40"]
fig, ax = plt.subplots(figsize=(9, 4.8))
(-a27[cols]).sort_values("psd_7_40").plot.barh(ax=ax, width=0.8)
ax.set_xlabel("variance reduction of the 2040 forecast (%)"); ax.set_title("Sampling an existing well on 1 Jan 2027")
ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(R, "fig4_existing_wells_2027.png"), dpi=150)
plt.close(fig)

# 5 ------------------------------------------------------------------ parameter contribution
pc = pd.read_csv(os.path.join(R, "05_par_contribution_uvr.csv"), index_col=0)
fig, ax = plt.subplots(figsize=(9, 4.8))
(-pc.loc[cols].drop(columns="base")).T.plot.barh(ax=ax, width=0.8)
ax.set_xlabel("variance reduction if the group were perfectly known (%)"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(R, "fig5_parameter_contribution.png"), dpi=150); plt.close(fig)
print("figures ->", R)
