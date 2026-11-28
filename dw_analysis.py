# -*- coding: utf-8 -*-
"""
dw_analysis.py - FOSM data-worth analysis of the final nitrate model with pyemu
==============================================================================

Every variance in this script is computed by the pyemu library (White et al., 2016),
class pyemu.Schur, as in Suescun et al. (2025). No linear-algebra formula is coded here.
pyemu.Schur implements the Schur complement (PEST book eq. 10.3.4; Suescun eq. 1)
and the forecast variance s^2 = y^T C(k) y (PEST book eq. 10.4.1; Suescun eq. 2).

pyemu methods used (one section each):
 1  Schur.get_forecast_summary()           prior / posterior variance of the forecasts
 2  Schur.get_removed_obs_importance()     worth of the EXISTING data   (PEST book 10.5)
 3  Schur.get_added_obs_importance()       worth of sampling the existing wells in 2027
 4  Schur.get_added_obs_importance()       worth of each NEW monitoring well (single)
    Schur.next_most_important_added_obs()  sequential ranking of new wells, per forecast
 5  Schur.get_par_contribution()           parameter-group contribution (PEST book 10.6)

Results are reported as Suescun et al. (2025) eq. 4:
    UVR_norm = (s2_obs - s2_base) / s2_base * 100   (negative = uncertainty reduced)

Usage:  python dw_analysis.py <DW_Final folder> [cal|rescaled]
   cal       noise = calibration weights (nitrate max(2, 0.2 c) mg/L, heads 0.5 m)  [default]
   rescaled  noise with phi_g = n_g (PWTADJ2 logic; nitrate sigma x 1.405)          [test]
"""
import os, sys, time
import numpy as np
import pandas as pd
import pyemu

D = sys.argv[1] if len(sys.argv) > 1 else "."
MODE = sys.argv[2] if len(sys.argv) > 2 else "cal"
OUT = os.path.join(D, "dw_results_" + MODE)
os.makedirs(OUT, exist_ok=True)
N_SEQ = 10                # wells in the sequential ranking
t0 = time.time()
def log(*a):
    print(f"[{time.time() - t0:7.1f} s]", *a, flush=True)

# ------------------------------------------------------------------ inputs
pst = pyemu.Pst(os.path.join(D, "DW_final.pst"))
jco = pyemu.Jco.from_binary(os.path.join(D, "DW_final.jco"))
rei = os.path.join(D, "DW_final.rei")
if not os.path.exists(rei):
    rei = os.path.join(D, "DW_final0.rei")               # NOPTMAX=0 run, same parameters
sim = pyemu.pst_utils.read_resfile(rei)["modelled"]
cand = pd.read_csv(os.path.join(D, "candidatos_dw.csv"), dtype={"cid": str})
obs = pst.observation_data
nnz = pst.nnz_obs_names
grp = lambda g: list(obs.index[obs.obgnme == g])
log("jco", jco.shape, "| calibration data", len(nnz), "| noise:", MODE)

# ------------------------------------------------------------------ prior C(k)
parcov = pyemu.Cov.from_parameter_data(pst, sigma_range=4.0)      # bounds = +/- 2 sigma
for f in ["NitrFinalvF.Kx.kl1.1.Cov.txt", "NitrFinalvF.Kx.kl3.3.Cov.txt"]:
    c = pyemu.Cov.from_ascii(os.path.join(D, f))                    # PPCOV_SVA (sill = 1)
    parcov.replace(pyemu.Cov(c.x, names=[n.lower() for n in c.row_names]))

# ------------------------------------------------------------------ noise C(e) -> weights
# pyemu builds C(e) from the weights (w = 1/sigma). Future samples get the same noise rule
# as the 2019 data, evaluated with the value simulated for 2027 (Suescun et al. 2025).
sg = pd.read_csv(os.path.join(D, "dw_sigma.csv"), index_col=0)
sg.index = sg.index.str.lower()
sigma = sg["sigma_" + MODE].copy()
fac = (sg["sigma_rescaled"] / sg["sigma_cal"]).loc[grp("conc19")].median()
for n in grp("cand_c27") + grp("well_c27"):
    sigma[n] = max(2.0, 0.2 * sim[n]) * (fac if MODE == "rescaled" else 1.0)
for n in grp("cand_h27"):
    sigma[n] = 0.5
p = pst.get()
p.observation_data.loc[sigma.index, "weight"] = 1.0 / sigma.values
# observations that are not calibration data only enter pyemu through base_obslist /
# obslist_dict (reset_zero_weight=0.0: their weights are already 1/sigma)

# ------------------------------------------------------------------ forecasts (JCO rows)
KEY = ["bart_40", "vino_40", "varfc_40"] + grp("well_c40")
PTS = grp("fore_c40")
def schur(rows, forecasts):
    # The JCO given to pyemu holds the conditioning rows plus the forecast rows (pyemu takes
    # the forecasts out of it). With this, "base" = posterior with the calibration data only.
    r = list(rows) + [f for f in forecasts if f not in set(rows)]
    return pyemu.Schur(jco=jco.get(row_names=r), pst=p.get(obs_names=r),
                       parcov=parcov, forecasts=forecasts, verbose=False)
def uvr(df):                                                       # Suescun eq. 4
    return 100.0 * (df - df.loc["base"]) / df.loc["base"]

# ================================================================== 1. forecast summary
sc = schur(nnz, KEY + PTS)
fs = sc.get_forecast_summary()
fs["prior_sd"], fs["post_sd"] = np.sqrt(fs.prior_var), np.sqrt(fs.post_var)
fs["simulated"] = sim.reindex(fs.index).values
fs.to_csv(os.path.join(OUT, "01_forecast_summary.csv"))
log("1 forecast summary"); print(fs.loc[KEY, ["simulated", "prior_sd", "post_sd", "percent_reduction"]].round(2))

# ================================================================== 2. existing data removed
wells = sorted({n.rsplit("_", 1)[0] for n in grp("conc06") + grp("conc19")})
od = {f"well {w.upper()}": [n for n in grp("conc06") + grp("conc19") if n.rsplit("_", 1)[0] == w]
      for w in wells}
od["campaign 2006"] = grp("conc06"); od["campaign 2019"] = grp("conc19")
od["all nitrate"] = grp("conc06") + grp("conc19"); od["all heads"] = grp("head")
od.update({f"head {n}": [n] for n in grp("head")})
rem = sc.get_removed_obs_importance(obslist_dict=od)
rem.to_csv(os.path.join(OUT, "02_removed_variance.csv"))
u = uvr(rem)                                   # positive = uncertainty grows without the data
u[KEY].to_csv(os.path.join(OUT, "02_removed_uvr_key.csv"))
u[PTS].T.to_csv(os.path.join(OUT, "02_removed_uvr_map.csv"))
log("2 removed-observation worth")

# ================================================================== 3. existing wells in 2027
w27 = grp("well_c27")
sa = schur(nnz + w27, KEY + PTS)
aw = sa.get_added_obs_importance(obslist_dict={n[:-3].upper(): [n] for n in w27},
                                 base_obslist=nnz, reset_zero_weight=0.0)
aw.to_csv(os.path.join(OUT, "03_existing2027_variance.csv"))
uvr(aw)[KEY].to_csv(os.path.join(OUT, "03_existing2027_uvr_key.csv"))
uvr(aw)[PTS].T.to_csv(os.path.join(OUT, "03_existing2027_uvr_map.csv"))
sk = schur(nnz + w27, KEY)
for fc in ["bart_40", "psd_7_40", "priv_well_40"]:
    sk.next_most_important_added_obs(forecast=fc, niter=len(w27), base_obslist=list(nnz),
                                     obslist_dict={n[:-3].upper(): [n] for n in w27},
                                     reset_zero_weight=0.0).to_csv(
        os.path.join(OUT, f"03_existing2027_sequence_{fc}.csv"))
log("3 existing wells sampled in 2027")

# ================================================================== 4. new monitoring wells
for origin, sel in (("131wells", cand.rol == "cand"), ("shp81", cand.origen.str.startswith("shp"))):
    cs = cand[sel]
    if os.environ.get("DW_TEST"):                                  # quick test only
        cs = cs.iloc[:int(os.environ["DW_TEST"])]
    cases = {c: [f"c27_{c}", f"h27_{c}"] for c in cs.cid}        # one well = NO3 + head in 2027
    rows = nnz + [o for v in cases.values() for o in v]
    sn = schur(rows, KEY + PTS)
    one = sn.get_added_obs_importance(obslist_dict=cases, base_obslist=nnz, reset_zero_weight=0.0)
    one.to_csv(os.path.join(OUT, f"04_{origin}_single_variance.csv"))
    uvr(one)[KEY].join(cs.set_index("cid")).to_csv(os.path.join(OUT, f"04_{origin}_single_uvr_key.csv"))
    uvr(one)[PTS].T.to_csv(os.path.join(OUT, f"04_{origin}_single_uvr_map.csv"))
    sk = schur(rows, KEY)
    for fc in ["bart_40", "psd_5_40", "psd_7_40", "priv_well_40", "varfc_40"]:
        nx = sk.next_most_important_added_obs(forecast=fc, niter=N_SEQ, obslist_dict=dict(cases),
                                              base_obslist=list(nnz), reset_zero_weight=0.0)
        nx.join(cs.set_index("cid"), on="best_obs").to_csv(
            os.path.join(OUT, f"04_{origin}_sequence_{fc}.csv"))
    log("4 new wells:", origin, len(cases), "candidates")

# ================================================================== 5. parameter contribution
pgr = {"pilot points layer 1": [q for q in jco.col_names if q.startswith("k1_")],
       "pilot points layer 3": [q for q in jco.col_names if q.startswith("k2_")],
       "K multipliers (kl1, kl3)": ["kl1", "kl3"],
       "conductances (RIV/DRN)": ["cplit", "cdrn", "cdlib", "chev", "cdant", "chec"],
       "NO3 in recharge (land use)": ["cno3ag", "cno3urb", "cno3pas", "cno3bo"],
       "NO3 in rivers": ["no3dr", "no3la", "no3pl"],
       "porosity": ["poros"], "dispersivity": ["displ"]}
pc = schur(nnz, KEY).get_par_contribution(parlist_dict=pgr)
pc.to_csv(os.path.join(OUT, "05_par_contribution_variance.csv"))
uvr(pc).T.round(1).to_csv(os.path.join(OUT, "05_par_contribution_uvr.csv"))
schur(nnz, KEY).get_parameter_summary().to_csv(os.path.join(OUT, "05_parameter_summary.csv"))
log("5 parameter contribution -> done:", OUT)
