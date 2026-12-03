"""So khop Python (statsmodels) vs R (lme4) cho mo hinh chinh. Dung nguong tuyet doi."""
import os, sys, numpy as np, pandas as pd
OUT = os.environ.get("S6_OUT", r"C:\Users\PC\Downloads\Parkinson\Stage6_Outputs"); TOL_B, TOL_SE, TOL_P = 1e-4, 1e-4, 1e-4; TOL_B, TOL_SE, TOL_P = 1e-4, 1e-4, 1e-4
py = pd.read_csv(f"{OUT}/lmm_PRIMARY_strict_avg_1-40.csv")
py = py[py["var"].isin(set(pd.read_csv(f"{OUT}/lme4_primary_results.csv")["var"]))]
r = pd.read_csv(f"{OUT}/lme4_primary_results.csv")
m = py.merge(r, on=["dataset", "var", "contrast"])
m["d_beta"] = (m.beta_z - m.beta_R).abs(); m["d_se"] = (m.se - m.se_R).abs(); m["d_p"] = (m.p - m.p_R).abs()
m["ok"] = (m.d_beta < TOL_B) & (m.d_se < TOL_SE) & (m.d_p < TOL_P)
m.to_csv(f"{OUT}/crosscheck_python_vs_R.csv", index=False)
print(m[["dataset","var","contrast","beta_z","beta_R","se","se_R","p","p_R","ok"]].round(6).to_string())
print("\nMAX |d_beta|=%.2e |d_se|=%.2e |d_p|=%.2e | %d/%d khop" % (m.d_beta.max(), m.d_se.max(), m.d_p.max(), m.ok.sum(), len(m)))
sys.exit(0 if m.ok.all() else 1)
