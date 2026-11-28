# Data worth analysis – Varaždin aquifer nitrate model

Python scripts used for the linear (FOSM) data worth analysis of the MODFLOW 6 groundwater flow and nitrate transport model of the Varaždin alluvial aquifer (Croatia), calibrated with PEST. The uncertainty calculations use pyEMU (White et al., 2016).

## Run order

| Step | Script | Purpose |
|---|---|---|
| 1 | `prep_dw_final.py` | Builds the Jacobian run: copies the calibrated model, adds zero-weight observations (candidate wells, existing wells in 2027, forecasts), tightens solver settings and writes `DW_final.pst` (NOPTMAX = -2, central derivatives, 1 % increment). |
| 2 | `check_base.py` | Checks that the NOPTMAX = 0 test run reproduces the calibrated model. |
| 3 | `dw_analysis.py` | Data worth analysis with pyEMU: forecast uncertainty, worth of existing data, re-sampling of existing wells in 2027, new monitoring wells (single and sequential ranking) and parameter contribution. UVR as in Suescun et al. (2025), Eq. 4. |
| 4 | `dw_figures.py` | Figures of the data worth results. |
| 5 | `dw_final.py` | Optional verification of the pyEMU results with numpy (comments in Spanish). |

Usage: `python <script>.py <path to DW_Final folder>` (see the header of each script).

The model files and observation data are not included in this repository.

## Requirements

See `requirements.txt`. External programs: MODFLOW 6, PEST / BEOPEST, Mf6ObsExtractor (ModelMuse utilities).

## References

- Suescun, L. C., Cook, P., Partington, D., Hugman, R., & Wallis, I. (2025). Influence of aquifer properties on optimal location and duration of groundwater level monitoring to predict aquifer recovery after mine closure. *Journal of Hydrology, 661*, 133686. https://doi.org/10.1016/j.jhydrol.2025.133686
- White, J. T., Fienen, M. N., & Doherty, J. E. (2016). A python framework for environmental model uncertainty analysis. *Environmental Modelling & Software, 85*, 217–228. https://doi.org/10.1016/j.envsoft.2016.08.017
