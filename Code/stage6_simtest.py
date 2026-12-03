"""Kiem thu bang du lieu gia lap (khong can du lieu that): TOST dung nguong, LMM phuc hoi hieu ung da biet,
BH-FDR dung. Chay: python stage6_simtest.py  (LMM can statsmodels)."""
import numpy as np, pandas as pd, os, tempfile
from scipy.stats import norm
import stage6_tost as T
from stage6_common import bh
rng = np.random.default_rng(1)
# 1) TOST: beta=0, se=0.1 -> p_tost(d=0.3) nho; beta=0.3 -> ~0.5 tai bien
assert T.tost_p(0, .1, .3) < 5e-3 and abs(T.tost_p(.3, .1, .3) - .5) < 1e-9 and T.tost_p(.5, .1, .3) > .95
# 2) TOST bao phu: khi true=0, ty le tuong duong tai d=0.5 ~ 1 voi n lon
se = 0.15; b = rng.normal(0, se, 2000); print("coverage equiv@0.5:", (T.tost_p(b, se, .5) < .05).mean())
# 3) BH vs thuat toan tham chieu
p = rng.uniform(size=50) ** 2; q = bh(p); o = np.argsort(p); ref = np.minimum.accumulate((p[o] * 50 / np.arange(1, 51))[::-1])[::-1]
assert np.allclose(q[o], ref)
print("TOST/BH OK")
try:
    import statsmodels.formula.api as smf
    n = 40; s = np.repeat(np.arange(n), 2); u = rng.normal(0, .8, n)[s]; g = np.tile([0, 1], n)
    y = 0.5 * g + u + rng.normal(0, .5, 2 * n); d = pd.DataFrame(dict(y=y, g=g, subject=s))
    r = smf.mixedlm("y ~ g", d, groups=d.subject).fit(reml=True)
    print("beta_hat=%.3f (true 0.5)" % r.fe_params["g"]); assert abs(r.fe_params["g"] - .5) < .25
    print("LMM OK")
except ImportError:
    print("statsmodels khong co -> bo qua LMM sim (chay tren may cua ban)")
