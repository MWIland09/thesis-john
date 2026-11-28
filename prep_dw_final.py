# -*- coding: utf-8 -*-
"""
prep_dw_final.py  -  Data worth setup for the final nitrate model (NitrFinalvF)
==========================================================================

What this script does (no ModelMuse needed):
  1) Copies the model of WD into a new folder DW_Final (WD is not modified).
  2) Adds zero-weight observations to the MF6 OBS files and to Mf6ObsExtractor:
       - candidate monitoring wells (layer 1, eastern grid, cells without data):
           c27_XXXX  nitrate on 1 Jan 2027  (t = 1702944000 s)
           h27_XXXX  head    on 1 Jan 2027
           c40_XXXX  nitrate at the end of 2040 (t = 2112912000 s)  -> plume forecasts
       - the 12 existing nitrate wells:  <WELL>_27 and <WELL>_40
       - abstraction-well cells of Bartolovec (layers 1 and 3) and Vinokovscak
         (layer 1), 2027 and 2040, and the forecast point used before (varfc).
  3) Raises the precision of the MF6 observation output (DIGITS 16) and tightens the
     IMS convergence criteria (PEST book, section 16.4).
  4) Builds the PEST control file for the Jacobian with pyemu, following the GMDSI
     linear-analysis tutorial (Hugman & Doherty) and the PEST book (ch. 10):
       - calibrated parameters (equivalent to PARREP)
       - regularisation removed  (equivalent to SUBREG1)
       - weights of the calibration kept (= 1/sigma: nitrate max(2, 0.2 c) mg/L, heads 0.5 m).
         The alternative with phi_g = n_g (equivalent to PWTADJ2) is only written to
         dw_sigma.csv for a sensitivity test.
       - NOPTMAX = -2  (only the Jacobian is computed and saved)
       - central derivatives (always_3, parabolic), increment 1 % (relative)
     NOTE: the Jacobian (JCO) does not depend on the weights; they are only used by
     dw_analysis.py, which can use either sigma (dw_sigma.csv: sigma_cal / sigma_rescaled).
  5) Writes DW_final.pst (Jacobian run) and DW_final0.pst (NOPTMAX=0 test run),
     the instruction file and dw_sigma.csv (noise of every observation).

Requirements: python 3, numpy, pandas, pyemu  (pip install pyemu)
Input: candidatos_dw.csv (in the same folder as this script)
"""
import os, re, shutil, glob
import numpy as np
import pandas as pd
import pyemu

# --------------------------------------------------------------------------
ROOT = r"D:\tesis modelo\New Modelling\Version\TransportMod\ModB-John\FinalFinalFinalNitr"
WD = os.path.join(ROOT, "WD")          # calibrated model (not modified)
DW = os.path.join(ROOT, "DW_Final")    # new folder for the Jacobian
CASE = "NitrFinalvF"
PST_CAL = "NitrFinalvF_r.pst"
PAR_CAL = "nitrfinalvf_r.par"
REI_CAL = "nitrfinalvf_r.rei"
T27, T40 = 1702944000, 2112912000      # 1 Jan 2027 and end of 2040 (s since 1 Jan 1973)
FORCEN = "always_3"                    # central differences (use "always_2" to halve the runs)
HERE = os.path.dirname(os.path.abspath(__file__))
CAND_CSV = os.path.join(HERE, "candidatos_dw.csv")

# abstraction wells (WEL package): (layer, cell2d, Q m3/s). Q only used later as weights
BARTOLOVEC = [(1, 19513), (1, 19514), (1, 19311), (1, 19714), (3, 19513), (3, 19514), (3, 19312)]
VINOKOVSCAK = [(1, 10720), (1, 10515), (1, 10311)]
VARFC_XY = (485671.946380578, 5129801.99471673)   # forecast point of the earlier analysis
# abstraction rate (m3/s) of every WEL entry, summed per (layer, cell); used to write the
# flow-weighted concentration of the pumped water as a Mf6ObsExtractor FORMULA
Q_BART = {(1, 19513): 0.0104517361111111, (1, 19714): 0.0104517361111111,
          (3, 19513): 0.00743263888888889, (3, 19312): 0.048133912037037 + 0.0324385416666667,
          (1, 19514): 0.0404799768518518 + 0.015262962962963, (3, 19514): 0.0397938657407407,
          (1, 19311): 0.0384429398148148}
Q_VINO = {(1, 10720): 0.0100216435185185 + 0.0504296296296296, (1, 10515): 0.00423599537037037,
          (1, 10311): 0.0102849537037037}
# --------------------------------------------------------------------------


def copy_model():
    if os.path.exists(DW):                       # folder created by an earlier run of this script
        shutil.rmtree(DW)
        print(f"[0] previous {DW} removed")
    os.makedirs(os.path.join(DW, "arrays"))
    skip = (".cbc", ".bhd", ".conc", ".lst", ".csv", ".mf6values", ".modelmuse",
            ".mf6obsextinslst")
    n = 0
    for f in glob.glob(os.path.join(WD, CASE + ".*")):
        if f.lower().endswith(skip) or os.path.isdir(f):
            continue
        shutil.copy2(f, DW); n += 1
    for f in ["mf6.exe", "Mf6ObsExtractor.exe", "EnhancedTemplateProcessor.exe", "plproc.exe",
              "RunModel.Bat", "mfsim.nam", PST_CAL, PAR_CAL, REI_CAL]:
        shutil.copy2(os.path.join(WD, f), DW); n += 1
    for f in ["candidatos_dw.csv", "wells_xy.csv"]:
        shutil.copy2(os.path.join(HERE, f), DW)
    print(f"[1] {n} files copied to {DW}")


def rd(name):
    with open(os.path.join(DW, name)) as f:
        return f.read()


def wr(name, txt):
    with open(os.path.join(DW, name), "w", newline="\r\n") as f:
        f.write(txt)


def insert_before(txt, key, new_lines):
    i = txt.upper().rfind(key.upper())
    if i < 0:
        raise ValueError(key + " not found")
    return txt[:i] + "\n".join(new_lines) + "\n" + txt[i:]


def strip_split(fn):
    """pyemu always writes SPLITTHRESH/SPLITRELDIFF/SPLITACTION in the parameter groups;
    they are removed so that split-slope analysis stays off, as in the calibration"""
    out, sec = [], ""
    for l in rd(fn).splitlines():
        if l.startswith("*"):
            sec = l.strip().lower()
        elif sec == "* parameter groups" and l.strip():
            l = " ".join(l.split()[:7])
        out.append(l)
    wr(fn, "\n".join(out) + "\n")


def nearest_cell(x, y):
    """nearest layer-1 cell centre, read from the DISV file"""
    L = rd(CASE + ".disv").splitlines()
    i = [k for k, l in enumerate(L) if l.strip().upper().startswith("BEGIN CELL2D")][0]
    best = (1e30, None)
    for l in L[i + 1:]:
        if l.strip().upper().startswith("END"):
            break
        p = l.split("#")[0].split()
        if len(p) >= 3:
            d = (float(p[1]) - x) ** 2 + (float(p[2]) - y) ** 2
            if d < best[0]:
                best = (d, (int(p[0]), float(p[1]), float(p[2])))
    return best[1]


def main():
    copy_model()
    allp = pd.read_csv(CAND_CSV, dtype={"cid": str})
    cand = allp[allp.rol == "cand"]          # candidate monitoring wells (NO3 + head in 2027)
    fore = allp[allp.rol == "fore"]          # 300-m grid: 2040 nitrate forecasts only (plume map)
    vc = nearest_cell(*VARFC_XY)

    # ------------------------------------------------------------------ MF6 OBS
    # heads (GWF) -----------------------------------------------------------
    t = rd(CASE + ".ob_gw")
    t = re.sub(r"DIGITS\s+\d+", "DIGITS     16", t)
    t = insert_before(t, "END CONTINUOUS",
                      [f"  'hc{r.cid}' head     1 {r.cell:5d}" for r in cand.itertuples()])
    wr(CASE + ".ob_gw", t)
    # nitrate (GWT) ---------------------------------------------------------
    t = rd(CASE + ".NO3.obs")
    t = re.sub(r"DIGITS\s+\d+", "DIGITS     16", t)
    new = [f"  'cc{r.cid}' concentration     1 {r.cell:5d}" for r in allp.itertuples()]
    new += [f"  'cwbp_{k}_{c}' concentration     {k} {c:5d}" for k, c in BARTOLOVEC]
    new += [f"  'cwvi_{k}_{c}' concentration     {k} {c:5d}" for k, c in VINOKOVSCAK]
    new += [f"  'cwvarfc' concentration     1 {vc[0]:5d}"]
    t = insert_before(t, "END CONTINUOUS", new)
    wr(CASE + ".NO3.obs", t)
    print("[2] OBS files: DIGITS 16;", len(cand), "candidate wells and", len(fore), "forecast cells added")

    # --------------------------------------------------------- Mf6ObsExtractor
    xy = {}   # cell -> centre, for the well cells
    L = rd(CASE + ".disv").splitlines()
    i = [k for k, l in enumerate(L) if l.strip().upper().startswith("BEGIN CELL2D")][0]
    for l in L[i + 1:]:
        if l.strip().upper().startswith("END"):
            break
        p = l.split("#")[0].split()
        if len(p) >= 3:
            xy[int(p[0])] = (float(p[1]), float(p[2]))

    new_names = []           # derived observations in the order they are printed
    for fn in [CASE + ".Mf6ExtractValues", CASE + ".Mf6WriteIns"]:
        t = rd(fn)
        # (a) existing nitrate wells: add 2027 and 2040 times to their 4-cell IDs
        t = re.sub(r"(  ID (conc_\S+)\n  LOCATION [^\n]+\n(?:  OBSNAME [^\n]+\n)+)",
                   lambda m: m.group(1) + f"  OBSNAME {m.group(2)}_27 {T27}\n"
                                          f"  OBSNAME {m.group(2)}_40 {T40}\n", t)
        # (b) new identifiers
        ids = []
        for r in cand.itertuples():
            ids += [f"  ID hc{r.cid}", f"  LOCATION {r.x} {r.y}", f"  OBSNAME hc{r.cid}_27 {T27}", "",
                    f"  ID cc{r.cid}", f"  LOCATION {r.x} {r.y}", f"  OBSNAME cc{r.cid}_27 {T27}",
                    f"  OBSNAME cc{r.cid}_40 {T40}", ""]
        for r in fore.itertuples():
            ids += [f"  ID cc{r.cid}", f"  LOCATION {r.x} {r.y}", f"  OBSNAME cc{r.cid}_40 {T40}", ""]
        wells = [(f"cwbp_{k}_{c}", f"bp{k}_{c}", c) for k, c in BARTOLOVEC] + \
                [(f"cwvi_{k}_{c}", f"vi{k}_{c}", c) for k, c in VINOKOVSCAK] + \
                [("cwvarfc", "varfc", vc[0])]
        for idn, short, c in wells:
            ids += [f"  ID {idn}", f"  LOCATION {xy[c][0]} {xy[c][1]}",
                    f"  OBSNAME {idn}_27 {T27}", f"  OBSNAME {idn}_40 {T40}", ""]
        t = insert_before(t, "END IDENTIFIERS", ids)
        # (c) derived observations (INTERPOLATE with one observation = value of that cell)
        der, names = [], []
        blocks = re.findall(r"  OBSNAME (\S+)_19 PRINT\n  INTERPOLATE (\S+) (\S+) ((?:conc_\S+_1 ?)+)", t)
        for w, x, y, obs in blocks:                       # existing wells, 2027 and 2040
            o = obs.split()
            for yy in ("27", "40"):
                nm = f"{w}_{yy}"
                der += [f"# Data worth: {w} in 20{yy}", f"  OBSNAME {nm} PRINT",
                        f"  INTERPOLATE {x} {y} " + " ".join(s[:-2] + "_" + yy for s in o), ""]
                names.append(nm)
        for r in cand.itertuples():
            for nm, src in ((f"c27_{r.cid}", f"cc{r.cid}_27"), (f"h27_{r.cid}", f"hc{r.cid}_27"),
                            (f"c40_{r.cid}", f"cc{r.cid}_40")):
                der += [f"  OBSNAME {nm} PRINT", f"  INTERPOLATE {r.x} {r.y} {src}"]
                names.append(nm)
        for r in fore.itertuples():
            der += [f"  OBSNAME c40_{r.cid} PRINT", f"  INTERPOLATE {r.x} {r.y} cc{r.cid}_40"]
            names.append(f"c40_{r.cid}")
        for idn, short, c in wells:
            for yy in ("27", "40"):
                nm = f"{short}_{yy}"
                der += [f"  OBSNAME {nm} PRINT", f"  INTERPOLATE {xy[c][0]} {xy[c][1]} {idn}_{yy}"]
                names.append(nm)
        # flow-weighted nitrate of the water pumped at Bartolovec and Vinokovscak (FORMULA)
        for nm, pre, q in (("bart", "cwbp", Q_BART), ("vino", "cwvi", Q_VINO)):
            tot = sum(q.values())
            for yy in ("27", "40"):
                f = " + ".join(f"{v / tot:.12f} * {pre}_{k}_{c}_{yy}" for (k, c), v in q.items())
                der += [f"# pumped water {nm} 20{yy} (Q-weighted)", f"  OBSNAME {nm}_{yy} PRINT",
                        f"  FORMULA {f}"]
                names.append(f"{nm}_{yy}")
        t = insert_before(t, "END DERIVED_OBSERVATIONS", der)
        wr(fn, t)
        new_names = names
    if len(blocks) != 12:
        raise SystemExit(f"expected 12 nitrate wells, found {len(blocks)}")

    # instruction file: existing 49 observations + new ones, same order as printed
    old = [l for l in rd(CASE + ".PestIns").splitlines()[1:] if l.strip()]
    ins = ["pif @"] + old + [f"l1 @{n}@ !{n}!" for n in new_names]
    wr(CASE + ".PestIns", "\n".join(ins) + "\n")
    print("[3] Mf6ObsExtractor:", len(new_names), "new printed observations")

    # ---------------------------------------------------------------- IMS
    t = rd(CASE + ".ims")
    t = re.sub(r"OUTER_DVCLOSE\s+\S+", "OUTER_DVCLOSE   1.0E-006", t)
    t = re.sub(r"INNER_DVCLOSE\s+\S+", "INNER_DVCLOSE   1.0E-007", t)
    t = re.sub(r"INNER_RCLOSE\s+\S+", "INNER_RCLOSE    1.0E-003", t)
    t = re.sub(r"INNER_MAXIMUM\s+\S+", "INNER_MAXIMUM   300", t)
    wr(CASE + ".ims", t)
    t = rd(CASE + ".NO3.ims")
    t = re.sub(r"OUTER_DVCLOSE\s+\S+", "OUTER_DVCLOSE   1.0E-006", t)
    t = re.sub(r"INNER_DVCLOSE\s+\S+", "INNER_DVCLOSE   1.0E-007", t)
    t = re.sub(r"INNER_RCLOSE\s+\S+", "INNER_RCLOSE    1.0E-004", t)
    wr(CASE + ".NO3.ims", t)
    print("[4] IMS tightened (flow 1e-6/1e-7/1e-3, transport 1e-6/1e-7/1e-4)")

    # ---------------------------------------------------------------- PEST
    # ModelMuse writes comments ("# NPAR NOBS ...") at the end of the control-data lines;
    # strip them so that pyemu reads each variable correctly
    clean, sec = [], ""
    for l in rd(PST_CAL).splitlines():
        if l.startswith("*"):
            sec = l.strip().lower()
        elif sec in ("* control data", "* singular value decomposition", "* lsqr") and "#" in l:
            l = l.split("#")[0].rstrip()
        clean.append(l)
    wr("cal_clean.pst", "\n".join(clean) + "\n")
    pst = pyemu.Pst(os.path.join(DW, "cal_clean.pst"))
    # line 5 of the control data: NTPLFLE NINSFLE PRECIS DPOINT NUMCOM JACFILE MESSFILE
    pst.control_data.numcom = 1
    pst.control_data.jacfile = 0
    pst.control_data.messfile = 0
    pst.parrep(os.path.join(DW, PAR_CAL))                       # = PARREP
    pst.set_res(os.path.join(DW, REI_CAL))
    phi = pst.phi_components
    nobs = pst.observation_data.loc[pst.nnz_obs_names].groupby("obgnme").size()
    target = {g: float(nobs[g]) for g in nobs.index if phi[g] > nobs[g]}
    print("[5] phi by group before:", {g: round(v, 2) for g, v in phi.items() if g in nobs})
    sig_cal = {n: 1.0 / pst.observation_data.loc[n, "weight"] for n in pst.nnz_obs_names}
    # the weights of the control file are NOT changed; the re-scaled alternative (= PWTADJ2,
    # only groups with phi_g > n_g) is computed on a copy and stored in dw_sigma.csv
    p_rs = pst.get()
    p_rs.adjust_weights(obsgrp_dict=target)
    print("    alternative sigma with phi_g = n_g for groups:", target)
    pst.prior_information = pst.null_prior                     # = SUBREG1
    pst.control_data.pestmode = "estimation"
    pst.control_data.noptmax = -2
    pst.control_data.jcosave = "jcosave"
    pst.parameter_groups.loc[:, "forcen"] = FORCEN
    pst.parameter_groups.loc[:, "derinc"] = 0.01
    pst.parameter_groups.loc[:, "inctyp"] = "relative"
    pst.parameter_groups.loc[:, "dermthd"] = "parabolic"

    # noise of the calibration data (1/weight after the re-scaling)
    obs = pst.observation_data
    sig = {n: 1.0 / p_rs.observation_data.loc[n, "weight"] for n in pst.nnz_obs_names}
    f19 = np.sqrt(phi["conc19"] / nobs["conc19"]) if phi["conc19"] > nobs["conc19"] else 1.0

    # new observations (weight 0) --------------------------------------------
    rows = []
    for r in cand.itertuples():
        rows += [(f"c27_{r.cid}", r.c27_sim, "cand_c27"), (f"h27_{r.cid}", r.h27_sim, "cand_h27"),
                 (f"c40_{r.cid}", r.c40_sim, "fore_c40")]
        sig[f"c27_{r.cid}"] = f19 * max(2.0, 0.2 * r.c27_sim)
        sig[f"h27_{r.cid}"] = 0.5
        sig_cal[f"c27_{r.cid}"] = max(2.0, 0.2 * r.c27_sim)
        sig_cal[f"h27_{r.cid}"] = 0.5
    for r in fore.itertuples():
        rows.append((f"c40_{r.cid}", r.c40_sim, "fore_c40"))
    sim19 = {n.upper(): pst.res.loc[n, "modelled"] for n in pst.nnz_obs_names}
    for n in new_names:
        if n.startswith(("c27_", "h27_", "c40_")):
            continue
        grp = "well_c27" if n.endswith("_27") else "well_c40"
        if n.startswith(("bp", "vi", "varfc", "bart", "vino")):
            grp = "abst_c27" if n.endswith("_27") else "abst_c40"
        rows.append((n, 0.0, grp))
        if grp == "well_c27":   # noise of a 2027 sample at an existing well (2019 value as proxy)
            s = sim19.get(n[:-3] + "_19", 20.0)
            sig[n.lower()] = f19 * max(2.0, 0.2 * s)
            sig_cal[n.lower()] = max(2.0, 0.2 * s)
    rows = [(n.lower(), v, g) for n, v, g in rows]
    nd = pd.DataFrame(rows, columns=["obsnme", "obsval", "obgnme"]).set_index("obsnme", drop=False)
    nd["weight"] = 0.0
    for c in obs.columns:
        if c not in nd.columns:
            nd[c] = np.nan
    pst.observation_data = pd.concat([obs, nd[obs.columns]])
    assert pst.observation_data.index.is_unique
    pst.write(os.path.join(DW, "DW_final.pst"), version=1)
    pst.control_data.noptmax = 0
    pst.write(os.path.join(DW, "DW_final0.pst"), version=1)
    strip_split("DW_final.pst"); strip_split("DW_final0.pst")
    import json
    json.dump({"f19": float(f19), "T27": T27, "T40": T40, "forcen": FORCEN,
               "bartolovec": BARTOLOVEC, "vinokovscak": VINOKOVSCAK, "varfc_cell": vc[0]},
              open(os.path.join(DW, "dw_settings.json"), "w"), indent=1)
    # sigma_cal: noise implied by the calibration weights (sigma = max(2, 0.2 c) mg/L; 0.5 m)
    # sigma_rescaled: after phi_g = n_g. The Jacobian does not depend on this choice.
    pd.DataFrame({"sigma_cal": pd.Series(sig_cal), "sigma_rescaled": pd.Series(sig)}).rename_axis(
        "obsnme").to_csv(os.path.join(DW, "dw_sigma.csv"))
    print(f"[6] DW_final.pst written: {pst.npar} parameters, {pst.nobs} observations "
          f"({pst.nnz_obs} with weight), NOPTMAX=-2, {FORCEN}")
    print("    sigma of future nitrate samples: max(2, 0.2 c) mg/L (x %.3f in the re-scaled test)" % f19)


if __name__ == "__main__":
    main()
