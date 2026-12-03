"""Stage 7.1 - trich dac trung phi tuyen + ket noi tren epoch DA LAM SACH (cung *_clean-epo.fif voi Giai doan 4).
Chay:  python stage7_nl_extract.py [strict_avg] [strict_orig] [loose_avg] [loose_orig]    (mac dinh: chi strict_avg = nhanh chinh)
Tuy chon: NO_LZ=1 (bo LZ cho nhanh), NO_CONN=1.
Dau ra: Features_NL/nl_features_{dataset}_{epoch}_{ref}.csv  (1 dong / subject-session, cung khoa voi band_power_global_*.csv)"""
import stage7_paths  # noqa: dat duong dan mac dinh truoc khi doc os.environ
import os, sys, glob, numpy as np, pandas as pd, mne
from stage7_nl_core import all_features
mne.set_log_level("ERROR")
PREPRO_ROOT = os.environ.get("PREPRO_ROOT", r"C:\Users\PC\Downloads\Parkinson")
OUT = os.environ.get("NL_OUT", os.path.join(PREPRO_ROOT, "Features_NL")); os.makedirs(OUT, exist_ok=True)
DO_LZ = os.environ.get("NO_LZ", "0") != "1"; DO_CONN = os.environ.get("NO_CONN", "0") != "1"
N_WORKERS = int(os.environ.get("N_WORKERS", max(1, min(4, (os.cpu_count() or 4) // 2))))
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

def one(fp):
    import time; t0 = time.time()
    fn = os.path.basename(fp); parts = fn.replace("_clean-epo.fif", "").split("_")
    sub, ses = parts[0], (parts[1] if len(parts) > 1 else "NA")
    try:
        ep = mne.read_epochs(fp, preload=True, verbose=False)
        ep = ep.pick(picks="eeg") if hasattr(ep, "pick") else ep.pick_types(eeg=True)
        x = ep.get_data() * 1e6
        row = dict(subject=sub, session=ses, group=os.path.basename(os.path.dirname(fp)),
                   n_epochs_used=len(ep), n_channels=len(ep.ch_names), sfreq=ep.info["sfreq"],
                   **all_features(x, ep.info["sfreq"], DO_LZ, DO_CONN))
        return row, f"{fn} xong {time.time()-t0:.0f}s"
    except Exception as ex:
        import traceback
        return None, f"{fn} LOI {type(ex).__name__}: {ex}\n" + traceback.format_exc()

def run(ds, e, r):
    from concurrent.futures import ProcessPoolExecutor
    files = sorted(glob.glob(os.path.join(PREPRO_ROOT, f"Cleaned_{ds}_{e}_{r}", "**", "*_clean-epo.fif"), recursive=True))
    print(f"[{ds} {e}_{r}] {len(files)} file, {N_WORKERS} tien trinh", flush=True)
    if not files:
        raise SystemExit(f"Khong tim thay file trong {PREPRO_ROOT}\\Cleaned_{ds}_{e}_{r} -> dat PREPRO_ROOT dung")
    rows = []
    with ProcessPoolExecutor(N_WORKERS) as ex:
        for k, (row, msg) in enumerate(ex.map(one, files), 1):
            print(f"  {k}/{len(files)} {msg}", flush=True)
            if row: rows.append(dict(dataset=ds, **row))
    if not rows:
        raise SystemExit(f"[{ds}] TAT CA {len(files)} file deu LOI -> khong ghi CSV. Xem traceback o tren (dong LOI dau tien).")
    df = pd.DataFrame(rows)
    nan_cols = [c for c in df.columns if df[c].isna().all()]
    if nan_cols: print(f"  CANH BAO: cot toan NaN: {nan_cols} (NO_LZ/NO_CONN?)")
    print(f"  -> {len(df)}/{len(files)} file thanh cong")
    df.to_csv(os.path.join(OUT, f"nl_features_{ds}_{e}_{r}.csv"), index=False)

if __name__ == "__main__":
    for b in (sys.argv[1:] or ["strict_avg"]):
        e, r = b.split("_")
        for ds in ("UNM", "UCSD"): run(ds, e, r)
