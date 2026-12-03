# repro_run.ps1 - Chay lai quy trinh vao thu muc moi roi so sanh voi ket qua goc.
# Chay trong PowerShell:  .\repro_run.ps1 -Tier A
# Tier A: chi thong ke Giai doan 6 (nhanh, vai phut-vai chuc phut). Doc dac trung va epoch da co.
# Tier B: trich dac trung + QC + thong ke (vai chuc phut den vai gio). Doc epoch da lam sach cua ban goc.
# Tier C: chay lai tu tien xu ly (nhieu gio). Chi doc du lieu tho.
# Ban goc KHONG bi ghi de: moi dau ra nam o -Root.
param(
  [ValidateSet("A","B","C")][string]$Tier = "A",
  [string]$Code     = "C:\Users\PC\Documents\NCKH\Parkinson\Code",   # SUA: thu muc chua ma nguon
  [string]$Baseline = "C:\Users\PC\Downloads\Parkinson",              # SUA: thu muc ket qua goc
  [string]$Root     = "D:\Parkinson_repro",                           # SUA: thu muc dau ra moi (trong, du dung luong)
  [string]$UnmParticipants  = "C:\Users\PC\Downloads\Parkinson\participants_UNM.tsv",   # SUA
  [string]$UcsdParticipants = "C:\Users\PC\Downloads\Parkinson\participants_UCSD.tsv",  # SUA
  [switch]$Twice      # chay Tier A hai lan de kiem tra chinh seed (so sanh lan 1 voi lan 2)
)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $Root | Out-Null
$Log = Join-Path $Root "repro_log.txt"
function Say($m) { $l = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m; Write-Host $l; Add-Content $Log $l }
function Step($name, $cmd) {
  Say "BAT DAU: $name"; $t = Get-Date
  Push-Location (Join-Path $Root "Code_repro")
  try { Invoke-Expression $cmd; if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne $null) { throw "ma thoat $LASTEXITCODE" } }
  finally { Pop-Location }
  Say ("XONG: {0} ({1:N0} giay)" -f $name, ((Get-Date) - $t).TotalSeconds)
}

# 0) Ghi lai moi truong va ma nguon
Say "Tier $Tier | Code=$Code | Baseline=$Baseline | Root=$Root"
python --version 2>&1 | Tee-Object -Append $Log
python -m pip freeze | Out-File (Join-Path $Root "env_pip_freeze.txt") -Encoding utf8
try { Rscript -e "sessionInfo(); packageVersion('lme4')" | Out-File (Join-Path $Root "env_R.txt") -Encoding utf8 } catch { Say "Khong goi duoc Rscript (bo qua)" }
Get-ChildItem $Code -Include *.py,*.R -Recurse | Get-FileHash | Select-Object @{n="file";e={$_.Path}}, Hash |
  Export-Csv (Join-Path $Root "code_hashes.csv") -NoTypeInformation -Encoding utf8

# 1) Tao ban sao ma tro dau ra sang $Root (khong sua ma goc)
python (Join-Path $PSScriptRoot "repro_make_copy.py") $Code $Root | Tee-Object -Append $Log
# stage6_* khong nam trong danh sach tu dong sua: chung doc bien moi truong
$env:S6_OUT = Join-Path $Root "Stage6_Outputs"
$env:UNM_PARTICIPANTS = $UnmParticipants
$env:UCSD_PARTICIPANTS = $UcsdParticipants
$env:PERM_SEED = "2026"

# 2) Chuan bi dau vao theo Tier
if ($Tier -eq "B" -or $Tier -eq "A") {
  # Epoch da lam sach cua ban goc duoc noi vao $Root bang junction (chi doc)
  Get-ChildItem $Baseline -Directory -Filter "Cleaned_*" | Where-Object { $_.Name -notmatch "_OLD" } | ForEach-Object {
    $link = Join-Path $Root $_.Name
    if (-not (Test-Path $link)) { New-Item -ItemType Junction -Path $link -Target $_.FullName | Out-Null }
  }
}
if ($Tier -eq "A") {
  # Giai doan 6 doc dac trung va nhat ky QC cua ban goc
  $env:FEAT_DIR = Join-Path $Baseline "Features_Multiverse"
  $qc = Join-Path $Baseline "multiverse_qc_live.csv"
}

# 3) Chay cac buoc
if ($Tier -eq "C") {
  Step "Tien xu ly da vu tru" "python multiverse_prepro.py"
}
if ($Tier -eq "C" -or $Tier -eq "B") {
  Step "Trich dac trung"      "python multiverse_features.py"
  Step "Kiem soat chat luong" "python multiverse_qc.py"
  Step "Thong ke theo nhanh"  "python multiverse_stats.py"
  $env:FEAT_DIR = Join-Path $Root "Features_Multiverse"
  $qc = Join-Path $Root "multiverse_qc_live.csv"
  if (-not (Test-Path $qc)) { $qc = Join-Path $Baseline "multiverse_qc_live.csv" }   # SUA neu nhat ky QC nam cho khac
}
# Giai doan 6 (moi Tier)
Step "Giai doan 6.1 LMM"         "python stage6_lmm.py"
Step "Giai doan 6 cum hoan vi (xuat)" "python stage6_cluster.py export"
Step "Giai doan 6 cum hoan vi (test)" "python stage6_cluster.py test"
Step "Giai doan 6 LRT va hoan vi"     "python stage6_perm_lrt.py"
Step "Giai doan 6 kich ban do nhay"   "python stage6_sensitivity.py `"$qc`""
Step "Giai doan 6 simtest"            "python stage6_simtest.py"
# THEM vao day cac tep khac cua ban (vd stage6_psd_compare.py, tost, stage7_*.py) theo dung thu tu ban da chay.
# Doi chieu lme4 (R):  Step "lme4" "Rscript stage6_lme4_check.R"

# 4) Tuy chon: chay Tier A lan 2 de kiem tra tinh tat dinh cua seed
if ($Twice -and $Tier -eq "A") {
  $first = $env:S6_OUT
  $env:S6_OUT = Join-Path $Root "Stage6_Outputs_run2"
  Step "Lan 2: LMM"          "python stage6_lmm.py"
  Step "Lan 2: LRT/hoan vi"  "python stage6_perm_lrt.py"
  Step "Lan 2: cum (export)" "python stage6_cluster.py export"
  Step "Lan 2: cum (test)"   "python stage6_cluster.py test"
  python (Join-Path $PSScriptRoot "repro_compare.py") $first $env:S6_OUT --out (Join-Path $Root "report_run1_vs_run2") | Tee-Object -Append $Log
}

# 5) So sanh voi ket qua goc
$pairs = @(
  @("Stage6_Outputs", "Stage6_Outputs"),
  @("Features_Multiverse", "Features_Multiverse"),
  @("Multiverse_QC", "Multiverse_QC"),
  @("Stage5_Multiverse_Outputs", "Stage5_Multiverse_Outputs")
)
foreach ($p in $pairs) {
  $b = Join-Path $Baseline $p[0]; $r = Join-Path $Root $p[1]
  if ((Test-Path $b) -and (Test-Path $r) -and -not (Get-Item $r).LinkType) {
    Say "SO SANH $($p[0])"
    python (Join-Path $PSScriptRoot "repro_compare.py") $b $r --out (Join-Path $Root ("report_" + $p[0])) | Tee-Object -Append $Log
  }
}
Say "HOAN TAT. Xem cac tep report_*.md trong $Root"
