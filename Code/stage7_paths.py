"""Duong dan Stage 7 - tu do, KHONG can go bien moi truong. Import file nay DAU TIEN trong moi script stage7_*.
Muon ep duong dan khac: sua danh sach CANDIDATE_ROOTS ben duoi (hoac dat bien moi truong, bien moi truong luon uu tien)."""
import os
CANDIDATE_ROOTS = [r"C:\Users\PC\Downloads\Parkinson\Data", r"C:\Users\PC\Downloads\Parkinson"]

def _first(cands, test, default):
    for c in cands:
        if test(c): return c
    return default

ROOT = _first(CANDIDATE_ROOTS, lambda r: os.path.isdir(os.path.join(r, "Features_NL")) or os.path.isdir(os.path.join(r, "Cleaned_UNM_strict_avg")), CANDIDATE_ROOTS[0])
os.environ.setdefault("PREPRO_ROOT", ROOT)
os.environ.setdefault("NL_DIR", os.path.join(ROOT, "Features_NL"))
os.environ.setdefault("NL_OUT", os.environ["NL_DIR"])
_FEAT_PREFERRED = [r"C:\Users\PC\Downloads\Parkinson\Multiverse_features"]

def _find_feat():
    for d in _FEAT_PREFERRED:
        if os.path.exists(os.path.join(d, "band_power_global_UNM_strict_avg.csv")): return d
    """Tim thu muc chua band_power_global_UNM_strict_avg.csv (Stage 4) duoi cac goc ung vien, ke ca thu muc con."""
    import glob
    for r in CANDIDATE_ROOTS:
        hits = glob.glob(os.path.join(r, "**", "band_power_global_UNM_strict_avg.csv"), recursive=True)
        hits = [h for h in hits if "_OLD" not in h and "Features_PSD_" not in h and os.path.exists(os.path.join(os.path.dirname(h), "band_power_global_UCSD_strict_avg.csv"))]
        if hits: return os.path.dirname(sorted(hits, key=os.path.getmtime)[-1])
    return os.path.join(ROOT, "Features_Multiverse")
_feat = _find_feat()
os.environ.setdefault("FEAT_DIR", _feat)
os.environ.setdefault("S7_OUT", os.path.join(ROOT, "Stage7_Outputs"))
print(f"[paths] ROOT={ROOT}\n[paths] FEAT_DIR={os.environ['FEAT_DIR']}\n[paths] NL_DIR={os.environ['NL_DIR']}\n[paths] S7_OUT={os.environ['S7_OUT']}")