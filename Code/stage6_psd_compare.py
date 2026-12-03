# -*- coding: utf-8 -*-
"""So sanh ket qua LMM giua cac bien the PSD voi duong co so (Welch-mean).

Dau vao: thu muc ket qua cua tung bien the, moi thu muc co lmm_PRIMARY_strict_avg_1-40.csv va lmm_robustness.csv
(chay stage6_lmm.py voi FEAT_DIR/S6_OUT rieng cho tung bien the).
  python stage6_psd_compare.py <baseline_dir> welch_median=<dir> mt_mean=<dir> mt_median=<dir>
Dau ra (trong thu muc hien tai): psd_variants_comparison.csv, psd_variants_summary.csv, psd_variants_robust.csv
"""
import sys, os
import numpy as np, pandas as pd
KEY = ["dataset", "var", "contrast"]

def load(d):
    p = pd.read_csv(os.path.join(d, "lmm_PRIMARY_strict_avg_1-40.csv"))
    return p[KEY + ["beta_z", "se", "p", "q_bh"]]

def main(argv):
    base_dir, variants = argv[0], dict(a.split("=", 1) for a in argv[1:])
    base = load(base_dir).rename(columns=lambda c: c if c in KEY else c + "_base")
    comp, summ, rob = [], [], []
    for name, d in variants.items():
        v = load(d).rename(columns=lambda c: c if c in KEY else c + "_var")
        m = base.merge(v, on=KEY, how="inner"); m["variant"] = name
        m["d_beta"] = m.beta_z_var - m.beta_z_base
        m["same_sign"] = np.sign(m.beta_z_var) == np.sign(m.beta_z_base)
        m["sig_base"] = m.q_bh_base < 0.05; m["sig_var"] = m.q_bh_var < 0.05
        comp.append(m)
        summ.append(dict(variant=name, n_rows=len(m),
                         corr_beta=m.beta_z_base.corr(m.beta_z_var),
                         max_abs_d_beta=m.d_beta.abs().max(),
                         n_sign_flip=int((~m.same_sign).sum()),
                         n_sig_base=int(m.sig_base.sum()), n_sig_var=int(m.sig_var.sum()),
                         n_decision_change=int((m.sig_base != m.sig_var).sum()),
                         n_sig_flip_with_sign_change=int(((m.sig_base | m.sig_var) & ~m.same_sign).sum())))
        rp = os.path.join(d, "lmm_robustness.csv")
        if os.path.exists(rp):
            r = pd.read_csv(rp)[["dataset", "contrast", "var", "frac_sig", "robust"]]; r["variant"] = name; rob.append(r)
    rp = os.path.join(base_dir, "lmm_robustness.csv")
    if os.path.exists(rp):
        r = pd.read_csv(rp)[["dataset", "contrast", "var", "frac_sig", "robust"]]; r["variant"] = "baseline"; rob.append(r)
    pd.concat(comp).to_csv("psd_variants_comparison.csv", index=False)
    S = pd.DataFrame(summ); S.to_csv("psd_variants_summary.csv", index=False)
    print(S.to_string(index=False))
    if rob:
        R = pd.concat(rob)
        piv = R.pivot_table(index=["dataset", "contrast", "var"], columns="variant", values="robust", aggfunc="first")
        piv = piv[piv.astype(bool).any(axis=1)]
        piv.to_csv("psd_variants_robust.csv"); print("\nDac trung 'vung' o it nhat mot bien the:"); print(piv.to_string())
    ch = pd.concat(comp); ch = ch[ch.sig_base != ch.sig_var]
    if len(ch):
        print("\nDong doi quyet dinh q<0.05:"); print(ch[KEY + ["variant", "beta_z_base", "q_bh_base", "beta_z_var", "q_bh_var"]].round(4).to_string(index=False))

if __name__ == "__main__":
    if len(sys.argv) < 3: sys.exit(__doc__)
    main(sys.argv[1:])
