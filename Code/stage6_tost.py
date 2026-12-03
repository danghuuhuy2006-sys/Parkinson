"""6.3 TOST tuong duong + duong cong do nhay SESOI (d = 0.1..0.5, mo rong toi 1.0).
Dung beta_z, se tu LMM (y da z-score nen beta ~ d chuan hoa). Wald TOST: H0: |beta| >= delta.
Ngoai ra bao cao 'delta_min' = SESOI nho nhat ma CI 90% nam gon trong [-delta, +delta]."""
import os, sys, numpy as np, pandas as pd
from scipy.stats import norm
from stage6_common import OUT_DIR

OUT = OUT_DIR  # Sử dụng trực tiếp đường dẫn đã cấu hình từ stage6_common
src = os.path.join(OUT, "lmm_main_all_branches.csv")
GRID = np.round(np.arange(0.10, 0.501, 0.05), 2)
GRID_EXT = np.round(np.arange(0.10, 1.001, 0.05), 2)

def tost_p(beta, se, delta):
    p_lo = 1 - norm.cdf((beta + delta) / se)     # H0: beta <= -delta
    p_hi = norm.cdf((beta - delta) / se)         # H0: beta >=  delta
    return np.maximum(p_lo, p_hi)

def run(lmm_csv, out_prefix, only_primary=False):
    r = pd.read_csv(lmm_csv).dropna(subset=["beta_z", "se"])
    if only_primary: r = r[r.primary]
    rows = []
    for _, x in r.iterrows():
        dmin = max(abs(x.beta_z - 1.645 * x.se), abs(x.beta_z + 1.645 * x.se))
        row = dict(dataset=x.dataset, contrast=x.contrast, var=x["var"], family=x.family, branch=x.branch,
                   freq=x.freq, beta_z=x.beta_z, se=x.se, p_diff=x.p, delta_min_90CI=dmin, primary=x.primary)
        for d in GRID_EXT: row[f"p_tost_d{d:.2f}"] = tost_p(x.beta_z, x.se, d)
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(f"{out_prefix}_tost_curve_long.csv", index=False)
    # tom tat: moi dac trung -> SESOI nho nhat (trong GRID_EXT) dat p_tost<0.05, o nhanh chinh va ty le nhanh
    def smallest(s):
        for d in GRID_EXT:
            if s[f"p_tost_d{d:.2f}"] < 0.05: return d
        return np.nan
    t["smallest_sesoi_equiv"] = t.apply(smallest, axis=1)
    t["equiv_at_d0.3"] = t["p_tost_d0.30"] < 0.05
    t["equiv_at_d0.5"] = t["p_tost_d0.50"] < 0.05
    t.to_csv(f"{out_prefix}_tost_summary.csv", index=False)
    return t

def plot(t, path, contrast="PD_ON_vs_PD_OFF"):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    s = t[(t.contrast == contrast) & t.primary]
    fig, axes = plt.subplots(1, s.dataset.nunique(), figsize=(6 * s.dataset.nunique(), 4.2), squeeze=False)
    for ax, (ds, g) in zip(axes[0], s.groupby("dataset")):
        for _, x in g.iterrows():
            ax.plot(GRID_EXT, [x[f"p_tost_d{d:.2f}"] for d in GRID_EXT], lw=1.4, label=x["var"])
        ax.axhline(0.05, color="k", ls="--", lw=1); ax.axvspan(0.1, 0.5, color="grey", alpha=.08)
        ax.set_xlabel("SESOI (|d|)"); ax.set_ylabel("p TOST"); ax.set_title(f"{ds} - {contrast}"); ax.set_ylim(0, 1)
    axes[0][0].legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(path, dpi=200)

if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else f"{OUT}/lmm_main_all_branches.csv"
    t = run(src, f"{OUT}/stage6_6.3")
    plot(t, f"{OUT}/stage6_6.3_sensitivity_curve.png")
    print(t[t.primary][["dataset","contrast","var","beta_z","delta_min_90CI","smallest_sesoi_equiv"]].round(3).to_string())
