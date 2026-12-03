"""Tao ban sao ma nguon (Code_repro) tro dau ra sang thu muc moi, KHONG sua ma goc va KHONG dong vao du lieu tho.

Cach dung:
  python repro_make_copy.py CODE_DIR NEW_ROOT
vi du:
  python repro_make_copy.py "C:\\Users\\PC\\Documents\\NCKH\\Parkinson\\Code" "D:\\Parkinson_repro"

Chi sua cac dong gan bien dau ra (OUT_ROOT, PREPRO_ROOT, INPUT_DIR, OUTPUT_DIR, OUT_DIR) tro toi
C:\\Users\\PC\\Downloads\\Parkinson...; cac bien du lieu tho (UNM_RAW_DIR, UCSD_RAW_DIR) giu nguyen.
Cac tep stage6_* doc duong dan tu bien moi truong (S6_OUT, FEAT_DIR...), xem HUONG_DAN.
"""
import os, re, shutil, sys

OLD = r"C:\Users\PC\Downloads\Parkinson"
VARS = ("OUT_ROOT", "PREPRO_ROOT", "INPUT_DIR", "OUTPUT_DIR", "OUT_DIR", "QC_OUT_DIR")
PAT = re.compile(r'^(\s*(?:%s)\s*=\s*r?")%s' % ("|".join(VARS), re.escape(OLD)), re.M)

def main(code_dir, new_root):
    dst = os.path.join(new_root, "Code_repro")
    os.makedirs(dst, exist_ok=True)
    changed = []
    for f in sorted(os.listdir(code_dir)):
        if not f.lower().endswith((".py", ".r")):
            continue
        txt = open(os.path.join(code_dir, f), encoding="utf-8", errors="replace").read()
        new, n = PAT.subn(lambda m: m.group(1) + new_root, txt)
        open(os.path.join(dst, f), "w", encoding="utf-8", newline="\n").write(new)
        if n: changed.append((f, n))
    print(f"Da tao {dst}")
    for f, n in changed:
        print(f"  {f}: sua {n} dong duong dan dau ra")
    print("Kiem tra bang tay cac duong dan con lai:  Select-String -Path Code_repro\\*.py -Pattern 'Downloads'")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2].rstrip("\\/"))
