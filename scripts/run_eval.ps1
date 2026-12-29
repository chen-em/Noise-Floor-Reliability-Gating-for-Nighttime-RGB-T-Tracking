param(
  [Parameter(Mandatory=$true)][string]$Name,
  [Parameter(Mandatory=$true)][string]$Ckpt,
  [string]$Yaml = "rgbt_full",
  [string]$ModAblate = "",
  [switch]$NoGate
)
# Single evaluation of a checkpoint on the NOT-156 test split (all 50 sequences).
# Usage:  .\run_eval.ps1 -Name b_s0 -Ckpt D:/.../SEATrack_ep0015.pth.tar [-Yaml rgbt_full] [-ModAblate noise_vis_2.0] [-NoGate]
# -NoGate disables the modulation of cross-modal guidance by the reliability
# gate at inference time (ablation "w/o NFRG"); no retraining needed.
$py  = "C:\Users\chen\AppData\Local\Programs\Python\Python312\python.exe"
$root = "D:\DataMining\2026NOTFusion"
Set-Location "$root\SEATrack"
$env:LOCAL_RANK = "-1"
$env:TEST_CKPT = $Ckpt
$env:MOD_ABLATE = $ModAblate
if ($NoGate) { $env:GATE_GUIDANCE = "0" } else { Remove-Item Env:\GATE_GUIDANCE -ErrorAction SilentlyContinue }
& $py RGBT_workspace/test_not156.py --script_name seatrack --dataset_name NOT156 --yaml_name $Yaml `
    --mode sequential --threads 1 --variants $Name --hmoe_rank 4 --amglora_rank 8 *> "$root\eval_$Name.log"
if ($NoGate) { Remove-Item Env:\GATE_GUIDANCE -ErrorAction SilentlyContinue }
Remove-Item Env:\MOD_ABLATE -ErrorAction SilentlyContinue