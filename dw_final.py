# -*- coding: utf-8 -*-
"""
dw_final.py - el data worth "a mano", paso a paso, con numpy.
Sirve para entender y verificar lo que hace pyemu.Schur. No reemplaza a dw_analysis.py.

Uso:  python dw_final.py "D:\\...\\FinalFinalFinalNitr\\DW_Final"
"""
import os, sys
import numpy as np
import pandas as pd
import pyemu                      # solo para LEER los archivos de PEST (jco, pst, Cov.txt)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1] if len(sys.argv) > 1 else "."

# ---------------------------------------------------------------- 1. leer los ingredientes
pst = pyemu.Pst(os.path.join(D, "DW_final.pst"))
J = pyemu.Jco.from_binary(os.path.join(D, "DW_final.jco")).to_dataframe()  # filas = salidas, columnas = 231 parámetros
sim = pyemu.pst_utils.read_resfile(os.path.join(D, "DW_final0.rei"))["modelled"]
pars = list(J.columns)

# C(k): prior de parámetros (231 x 231)
#  - parámetros normales: sigma = (log10(sup) - log10(inf)) / 4   (límites = +/- 2 sigma)
#  - pilot points: matrices Cov.txt de PPCOV_SVA (variograma, sill = 1)
pdata = pst.parameter_data.loc[pars]
sig_par = (np.log10(pdata.parubnd) - np.log10(pdata.parlbnd)) / 4.0
Ck = pd.DataFrame(np.diag(sig_par.values ** 2), index=pars, columns=pars)
for f in ["NitrFinalvF.Kx.kl1.1.Cov.txt", "NitrFinalvF.Kx.kl3.3.Cov.txt"]:
    c = pyemu.Cov.from_ascii(os.path.join(D, f))
    names = [n.lower() for n in c.row_names]
    Ck.loc[names, names] = c.x

# sigma del ruido de cada dato
def sigma(obs):
    if obs.startswith(("_", "h27_")):                 # cargas: 0.5 m
        return 0.5
    if obs in pst.nnz_obs_names:                      # datos de calibración: 1 / peso
        return 1.0 / pst.observation_data.loc[obs, "weight"]
    return max(2.0, 0.2 * sim[obs])                   # nitrato futuro: max(2, 20 % del valor simulado)


# ---------------------------------------------------------------- 2. LA FORMULA
def varianza_prediccion(datos, prediccion):
    """sigma^2 = y^T [ J^T C(e)^-1 J + C(k)^-1 ]^-1 y    (PEST book ec. 10.4.2)"""
    Jd = J.loc[datos].values                                  # sensibilidades de los datos usados
    Ce_inv = np.diag([1.0 / sigma(o) ** 2 for o in datos])    # C(e)^-1 (diagonal)
    C_post = np.linalg.inv(Jd.T @ Ce_inv @ Jd + np.linalg.inv(Ck.values))   # C'(k)
    y = J.loc[prediccion].values                              # sensibilidad de la predicción
    return y @ C_post @ y

def varianza_prior(prediccion):
    y = J.loc[prediccion].values
    return y @ Ck.values @ y


# ---------------------------------------------------------------- 3. un ejemplo completo
pred = "psd_7_40"                                     # NO3 en PSD-7 a fines de 2040
S0 = list(pst.nnz_obs_names)                          # los 49 datos de calibración
S1 = S0 + ["c27_s007", "h27_s007"]                    # + un pozo nuevo (cand_007) en 2027
Sm = [o for o in S0 if not o.startswith("psd_7_")]    # - los datos de PSD-7 (2006 y 2019)

v_prior = varianza_prior(pred)
v0, v1, vm = (varianza_prediccion(s, pred) for s in (S0, S1, Sm))
print(f"Prediccion {pred}: valor simulado {sim[pred]:.1f} mg/L")
print(f"  prior          sigma = {np.sqrt(v_prior):6.2f} mg/L")
print(f"  S0 (49 datos)  sigma = {np.sqrt(v0):6.2f} mg/L")
print(f"  S1 (+cand_007) sigma = {np.sqrt(v1):6.2f} mg/L   UVR = {100*(v1-v0)/v0:+.1f} %")
print(f"  S0 sin PSD-7   sigma = {np.sqrt(vm):6.2f} mg/L   UVR = {100*(vm-v0)/v0:+.1f} %")

# ---------------------------------------------------------------- 4. comparar con pyemu
sc = pyemu.Schur(jco=pyemu.Jco.from_dataframe(J.loc[S0 + [pred]]), pst=pst.get(obs_names=S0 + [pred]),
                 parcov=pyemu.Cov(Ck.values, names=pars), forecasts=[pred], verbose=False)
print(f"  pyemu S0       sigma = {np.sqrt(sc.posterior_forecast[pred]):6.2f} mg/L   (debe coincidir)")

# ---------------------------------------------------------------- 5. de la formula al grafico
cands = [o[4:] for o in pst.observation_data.index if o.startswith("c27_")]
uvr = pd.Series({c: 100 * (varianza_prediccion(S0 + [f"c27_{c}", f"h27_{c}"], pred) - v0) / v0
                 for c in cands}).sort_values()
top = uvr.head(15)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(top.index[::-1], -top.values[::-1], color="#3b7dd8")
ax.set_xlabel("Reducción de la varianza de NO$_3$ en PSD-7 (2040) con un pozo nuevo (%)")
ax.set_title("Los 15 mejores candidatos (un pozo a la vez)")
fig.tight_layout(); fig.savefig(os.path.join(D, "explicado_barras_psd7.png"), dpi=200)
uvr.to_csv(os.path.join(D, "explicado_uvr_psd7.csv"), header=["uvr_pct"])
print("grafico: explicado_barras_psd7.png")
