"""So sanh ket qua chay lai (repro) voi ket qua goc (baseline).

Cach dung:
  python repro_compare.py BASELINE_DIR REPRO_DIR [--rtol 1e-6] [--atol 1e-9] [--out repro_report]

Voi moi tep .csv / .npz co mat o BASELINE_DIR (tim de quy), tim tep cung duong dan tuong doi o REPRO_DIR:
  - IDENTICAL : giong het tung ky tu/so
  - WITHIN_TOL: khac nhung trong dung sai (np.isclose)
  - DIFF      : vuot dung sai (hoac khac hinh dang/ten cot)
  - MISSING   : khong co o REPRO_DIR
Rieng cac cot q-value (ten bat dau bang q hoac chua 'fdr'), dem so dong doi quyet dinh q < 0.05.
Ma thoat: 0 = moi tep trong dung sai va khong doi quyet dinh; 1 = co tep DIFF/MISSING; 2 = co doi quyet dinh.
"""
import argparse, os, re, sys
import numpy as np
import pandas as pd

QCOL = re.compile(r"^(q|q_|qval|p_fdr|.*fdr.*)", re.I)

def rel_files(root, exts=(".csv", ".npz")):
    out = []
    for dp, _, fn in os.walk(root):
        for f in fn:
            if f.lower().endswith(exts):
                out.append(os.path.relpath(os.path.join(dp, f), root))
    return sorted(out)

def cmp_arrays(a, b, rtol, atol):
    a = np.asarray(a); b = np.asarray(b)
    if a.shape != b.shape:
        return "DIFF", f"khac hinh dang {a.shape} vs {b.shape}", np.nan, 0
    if a.dtype.kind in "fiu" and b.dtype.kind in "fiu":
        a = a.astype(float); b = b.astype(float)
        both_nan = np.isnan(a) & np.isnan(b)
        diff = np.abs(a - b); diff[both_nan] = 0
        ok = np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
        mx = np.nanmax(diff) if diff.size else 0.0
        if np.array_equal(a, b, equal_nan=True):
            return "IDENTICAL", "", 0.0, 0
        return ("WITHIN_TOL" if ok.all() else "DIFF"), "", float(mx), int((~ok).sum())
    eq = (a.astype(str) == b.astype(str))
    return ("IDENTICAL" if eq.all() else "DIFF"), "", np.nan, int((~eq).sum())

def cmp_csv(pa, pb, rtol, atol):
    A = pd.read_csv(pa); B = pd.read_csv(pb)
    if list(A.columns) != list(B.columns):
        miss = set(A.columns) ^ set(B.columns)
        return "DIFF", f"khac cot: {sorted(miss)[:6]}", np.nan, 0, 0
    if A.shape != B.shape:
        return "DIFF", f"khac so dong {A.shape[0]} vs {B.shape[0]}", np.nan, 0, 0
    worst, state, nbad, why, flips = 0.0, "IDENTICAL", 0, [], 0
    for c in A.columns:
        s, _, mx, nb = cmp_arrays(A[c].to_numpy(), B[c].to_numpy(), rtol, atol)
        if s == "DIFF":
            state = "DIFF"; why.append(c)
        elif s == "WITHIN_TOL" and state == "IDENTICAL":
            state = "WITHIN_TOL"
        if not np.isnan(mx): worst = max(worst, mx)
        nbad += nb
        if A[c].dtype.kind == "f" and QCOL.match(str(c)):
            fl = int(((A[c] < 0.05) != (B[c] < 0.05)).sum())
            flips += fl
            if fl: why.append(f"{c}:doi quyet dinh x{fl}")
    return state, "; ".join(why[:6]), worst, nbad, flips

def cmp_npz(pa, pb, rtol, atol):
    A = np.load(pa, allow_pickle=True); B = np.load(pb, allow_pickle=True)
    if sorted(A.files) != sorted(B.files):
        return "DIFF", "khac danh sach mang", np.nan, 0, 0
    worst, state, nbad, why = 0.0, "IDENTICAL", 0, []
    for k in A.files:
        s, _, mx, nb = cmp_arrays(A[k], B[k], rtol, atol)
        if s == "DIFF": state = "DIFF"; why.append(k)
        elif s == "WITHIN_TOL" and state == "IDENTICAL": state = "WITHIN_TOL"
        if not np.isnan(mx): worst = max(worst, mx)
        nbad += nb
    return state, "; ".join(why[:6]), worst, nbad, 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline"); ap.add_argument("repro")
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--atol", type=float, default=1e-9)
    ap.add_argument("--out", default="repro_report")
    a = ap.parse_args()
    rows = []
    for rel in rel_files(a.baseline):
        pb, pr = os.path.join(a.baseline, rel), os.path.join(a.repro, rel)
        if not os.path.exists(pr):
            rows.append(dict(file=rel, status="MISSING", max_abs_diff=np.nan, n_cells_out_of_tol=0, decision_flips=0, note="")); continue
        try:
            fn = cmp_npz if rel.lower().endswith(".npz") else cmp_csv
            st, note, mx, nb, fl = fn(pb, pr, a.rtol, a.atol)
        except Exception as e:
            st, note, mx, nb, fl = "DIFF", f"loi doc tep: {e}", np.nan, 0, 0
        rows.append(dict(file=rel, status=st, max_abs_diff=mx, n_cells_out_of_tol=nb, decision_flips=fl, note=note))
    R = pd.DataFrame(rows)
    R.to_csv(a.out + ".csv", index=False, encoding="utf-8-sig")
    cnt = R.status.value_counts().to_dict()
    flips = int(R.decision_flips.sum())
    with open(a.out + ".md", "w", encoding="utf-8") as f:
        f.write(f"# Bao cao tai lap\n\nBaseline: `{a.baseline}`  \nRepro: `{a.repro}`  \nDung sai: rtol={a.rtol}, atol={a.atol}\n\n")
        f.write(f"Tong {len(R)} tep: {cnt}. Tong so dong doi quyet dinh q<0,05: {flips}.\n\n")
        bad = R[R.status.isin(["DIFF", "MISSING"]) | (R.decision_flips > 0)]
        f.write("## Tep can xem lai\n\n" + ("```\n" + bad.to_string(index=False) + "\n```" if len(bad) else "Khong co.") + "\n")
    print(f"{len(R)} tep:", cnt, "| doi quyet dinh:", flips)
    print(f"Da ghi {a.out}.csv va {a.out}.md")
    sys.exit(2 if flips else (1 if (R.status.isin(['DIFF', 'MISSING'])).any() else 0))

if __name__ == "__main__":
    main()
