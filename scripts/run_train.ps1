param(
  [Parameter(Mandatory=$true)][string]$SaveDir,          # e.g. output_b_s0 (relative to SEATrack)
  [string]$Config = "not156_full",
  [int]$Seed = 0,
  [string]$WarmStart = "D:/DataMining/2026NOTFusion/SEATrack/output/checkpoints/rgbt/SEATrack_ep0060.pth.tar"
)
# Fine-tune from the official SEATrack RGB-T checkpoint on NOT-156 train split.
# Usage:  .\run_train.ps1 -SaveDir output_b_s0 -Config not156_full -Seed 0
$py   = "C:\Users\chen\AppData\Local\Programs\Python\Python312\python.exe"
$root = "D:\DataMining\2026NOTFusion"
Set-Location "$root\SEATrack"
$env:LOCAL_RANK = "-1"
$env:WARMSTART_CKPT = $WarmStart
$env:NOT156_TRAIN_DIR = "$root\NOT156_train_lasher"
$logName = "train_" + ($SaveDir -replace '^output_', '') + ".log"
& $py lib/train/run_training.py --script seatrack --config $Config --save_dir "./$SaveDir" --seed $Seed *> "$root\$logName"