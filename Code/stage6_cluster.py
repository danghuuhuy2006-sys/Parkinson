"""6.2 Cluster-based permutation test kenh x tan so (MNE). Hai buoc:
 (1) python stage6_cluster.py export  -> PSD tung kenh (1 Hz) cho 4 nhanh tien xu ly, luu NPZ
 (2) python stage6_cluster.py test    -> permutation test, cluster-forming p<0.05, 5000 hoan vi
Moi truong: EPO_ROOT_UNM / EPO_ROOT_UCSD (thu muc chua *-epo.fif cua tung nhanh, vd .../strict_avg).
Nhom: ON vs OFF = paired (1-sample tren hieu); PD vs Control = 2 mau doc lap (trung binh ON/OFF khong dung -> chay rieng ON, OFF).
Gop 1-30 Hz de dong bo voi band power; doc lap voi specparam."""
import os, sys, glob, re, numpy as np
FMIN, FMAX, NPERM, P_FORM = 1, 30, 5000, 0.05
# Che do kiem tra (khong can export lai neu chi doi FMAX voi NORM=rel):
#   CLUSTER_FMAX = tran tan so cua phep thu (mac dinh 30). 25 -> loai vung nhieu co 25-30 Hz
#   CLUSTER_NORM = rel (PSD tuong doi, mac dinh) | abs (log PSD tuyet doi; can export lai de co du lieu abs)
TEST_FMAX = float(os.environ.get("CLUSTER_FMAX", FMAX))
NORM = os.environ.get("CLUSTER_NORM", "rel")
# Uu tien tham so dong lenh:  python stage6_cluster.py test [FMAX] [rel|abs]   (vd: test 25 rel)
if len(sys.argv) > 2: TEST_FMAX = float(sys.argv[2])
if len(sys.argv) > 3: NORM = sys.argv[3]
TAG = ("" if (TEST_FMAX == FMAX and NORM == "rel") else f"_fmax{int(TEST_FMAX)}_{NORM}")
OUT = os.environ.get("S6_OUT", r"C:\Users\PC\Downloads\Parkinson\Stage6_Outputs")
BRANCHES = ["strict_avg", "strict_orig", "loose_avg", "loose_orig"]
BASE_DIR = r"C:\Users\PC\Downloads\Parkinson\Data"
ROOTS = {
    "UNM": os.environ.get("EPO_ROOT_UNM", BASE_DIR),
    "UCSD": os.environ.get("EPO_ROOT_UCSD", BASE_DIR)
}

def group_of(path):
    p = path.replace("\\", "/")
    for g in ("PD_ON", "PD_OFF", "Control"):
        if f"/{g}/" in p: return g
    return None

def export():
    import mne
    os.makedirs(OUT, exist_ok=True)
    for ds, root in ROOTS.items():
        for br in BRANCHES:
            folder_name = f"Cleaned_{ds}_{br}"
            files = sorted(glob.glob(os.path.join(root, folder_name, "**", "*-epo.fif"), recursive=True))
            if not files: print("KHONG co file:", ds, br); continue
            X, XA, meta, chn = [], [], [], None
            for f in files:
                ep = mne.read_epochs(f, preload=True, verbose=False)
                sp = ep.compute_psd(method="welch", fmin=FMIN, fmax=FMAX, n_fft=int(ep.info["sfreq"]),
                                    n_overlap=int(ep.info["sfreq"]) // 2, verbose=False)
                psd = sp.get_data().mean(0)                  # (kenh, tan so)
                XA.append(np.log(psd))                       # log PSD tuyet doi
                psd = psd / psd.sum(axis=1, keepdims=True)  # tuong doi (gan voi *_rel)
                X.append(np.log(psd)); freqs = sp.freqs
                chn = sp.ch_names;   # CHI cac kenh co trong PSD (EEG), khong dung ep.ch_names
                meta.append((os.path.basename(f), group_of(f)))
            np.savez(f"{OUT}/channel_psd_{ds}_{br}.npz", X=np.array(X), Xabs=np.array(XA), freqs=freqs, ch=np.array(chn),
                     files=np.array([m[0] for m in meta]), groups=np.array([str(m[1]) for m in meta]))
            print("saved", ds, br, np.array(X).shape)

def _direction(kind, D, fi, ci):
    """Huong hieu ung trong cluster: F-test khong co dau -> lay hieu trung binh log-PSD tuong doi trong cluster.
    paired: ON - OFF ; ind: nhom 1 - nhom 2 (OFF/ON - Control). >0 nghia la nhom dau CAO hon."""
    if kind == "paired":
        return float(D[:, fi, ci].mean())
    return float(D[0][:, fi, ci].mean() - D[1][:, fi, ci].mean())

def test():
    import mne
    from mne.stats import spatio_temporal_cluster_test, spatio_temporal_cluster_1samp_test
    from mne.channels import find_ch_adjacency
    import pandas as pd
    import numpy as np
    import re, os

    rows = []
    for ds in ROOTS:
        for br in BRANCHES:
            fn = f"{OUT}/channel_psd_{ds}_{br}.npz"
            if not os.path.exists(fn): continue
            
            z = np.load(fn, allow_pickle=True)
            X, g, ch, fr = z["X"], z["groups"], list(z["ch"]), z["freqs"]
            files = z["files"]
            if NORM == "abs":
                if "Xabs" not in z.files:
                    print(f"[BO QUA] {ds} {br}: npz cu, chua co PSD tuyet doi -> chay lai 'export'"); continue
                X = z["Xabs"]
            keep = fr <= TEST_FMAX + 1e-9
            if NORM == "rel" and keep.sum() < len(fr):
                P = np.exp(X)[:, :, keep]; X = np.log(P / P.sum(axis=2, keepdims=True))   # chuan hoa lai trong dai da chon
            else:
                X = X[:, :, keep]
            fr = fr[keep]
            if len(ch) != X.shape[1]:
                print(f"[LOI] {ds} {br}: {len(ch)} ten kenh nhung X co {X.shape[1]} kenh -> chay lai 'export' (da sua)")
                continue

            # X có shape chuẩn từ export: (n_subjects, n_channels, n_freqs)
            # Không dùng transpose -> giữ nguyên chiều 1: Kênh, chiều 2: Tần số

            # 1. Tạo ma trận kề cho Kênh
            info = mne.create_info(ch, 100., "eeg")
            info.set_montage("standard_1020", on_missing="ignore")
            ch_adj, _ = find_ch_adjacency(info, "eeg")
            
            # 2. spatio_temporal_* chi nhan adjacency THEO KENH (n_kenh x n_kenh); lien thong theo tan so
            #    ham tu xu ly. Du lieu phai co dang (n_obs, n_tan_so, n_kenh) -> kenh o chieu cuoi.
            adj = ch_adj
            T = lambda a: np.transpose(a, (0, 2, 1))     # (obs, kenh, tan so) -> (obs, tan so, kenh)

            sid = np.array([re.search(r"(sub-[A-Za-z0-9]+)", f).group(1) for f in files])
            on, off, ctl = (g == "PD_ON"), (g == "PD_OFF"), (g == "Control")

            def paired():
                s = sorted(set(sid[on]) & set(sid[off]))
                a = np.array([X[on & (sid == i)][0] for i in s])
                b = np.array([X[off & (sid == i)][0] for i in s])
                return T(a - b)  # (n_paired, n_freqs, n_channels)

            tests = {}
            tests["PD_ON_vs_PD_OFF"] = ("paired", paired())
            tests["PD_OFF_vs_Control"] = ("ind", [T(X[off]), T(X[ctl])])
            tests["PD_ON_vs_Control"] = ("ind", [T(X[on]), T(X[ctl])])

            for name, (kind, D) in tests.items():
                if kind == "paired":
                    t_obs, cl, p, _ = spatio_temporal_cluster_1samp_test(
                        D, adjacency=adj, n_permutations=NPERM,
                        threshold=None, tail=0, seed=42, n_jobs=1, out_type="indices", verbose=False
                    )
                else:
                    t_obs, cl, p, _ = spatio_temporal_cluster_test(
                        D, adjacency=adj, n_permutations=NPERM,
                        threshold=None, seed=42, n_jobs=1, out_type="indices", verbose=False
                    )

                for c, pv in zip(cl, p):
                    # Do shape dữ liệu là (n_channels, n_freqs) -> c gồm (ci: index kênh, fi: index tần số)
                    fi, ci = c   # out_type="indices": (chi so tan so, chi so kenh) - t_obs co dang (tan so, kenh)
                    rows.append(dict(
                        dataset=ds, branch=br, contrast=name, p_cluster=pv,
                        f_lo=float(fr[fi.min()]), f_hi=float(fr[fi.max()]), n_ch=len(set(ci)),
                        channels=",".join(sorted({ch[i] for i in ci})[:12]),
                        direction=_direction(kind, D, fi, ci)
                    ))
                if not len(cl):
                    rows.append(dict(dataset=ds, branch=br, contrast=name, p_cluster=np.nan, note="khong co cluster"))

    r = pd.DataFrame(rows)
    r.to_csv(f"{OUT}/cluster_permutation_results{TAG}.csv", index=False)
    if len(r) and "p_cluster" in r:
        r[r.p_cluster < 0.1].to_csv(f"{OUT}/cluster_permutation_results{TAG}_p01.csv", index=False)
    print(f"[{TAG or 'chinh: rel, 1-30 Hz'}]")
    print(r[r.get("p_cluster", 1) < 0.05].to_string() if len(r) else "Khong co cluster p < 0.05")

if __name__ == "__main__":
    {"export": export, "test": test}[sys.argv[1]]()
