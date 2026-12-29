# Follow-up experiments (items 1,2,3,5,6 of the revision-strengthening list).
# Runs unattended in the background; progress is appended to pipeline2.log.
# Design: sequential "waves" of up to 4 concurrent GPU evaluations; a wave
# finishes before the next one starts (each eval ~15-20 GPU-min, ~4-5 GB VRAM).
$ErrorActionPreference = "Continue"
$root = "D:\DataMining\2026NOTFusion"
$S    = "$root\SEATrack"
$pwshExe = (Get-Process -Id $PID).Path
$log  = "$root\pipeline2.log"

function Log($m) { "$(Get-Date -Format 'MM-dd HH:mm:ss')  $m" | Out-File -FilePath $log -Append -Encoding utf8 }

function Count-Results($name, $ds) {
    $d = "$S\RGBT_workspace\$name\$ds"
    if (-not (Test-Path $d)) { return 0 }
    return (Get-ChildItem $d -Filter *.txt -ErrorAction SilentlyContinue | Measure-Object).Count
}

function Start-Eval($name, $ckpt, $yaml, $mod, $nogate, $ds) {
    $need = if ($ds -eq "RGBT234") { 234 } else { 50 }
    if ((Count-Results $name $ds) -ge $need) { Log "skip  $name ($ds already complete)"; return $null }
    $a = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "$root\run_eval.ps1",
           "-Name", $name, "-Ckpt", $ckpt, "-Yaml", $yaml)
    if ($mod -ne "") { $a += @("-ModAblate", $mod) }
    if ($nogate)    { $a += "-NoGate" }
    $p = Start-Process -FilePath $pwshExe -ArgumentList $a -WindowStyle Hidden -PassThru
    Log "start eval  $name  ($ds) pid=$($p.Id)"
    return $p
}

function Start-RGBT234($name, $ckpt, $yaml) {
    if ((Count-Results $name "RGBT234") -ge 234) { Log "skip  $name (RGBT234 already complete)"; return $null }
    $cmd = @"
`$env:LOCAL_RANK='-1'
`$env:TEST_CKPT='$ckpt'
Remove-Item Env:\MOD_ABLATE -ErrorAction SilentlyContinue
Remove-Item Env:\GATE_GUIDANCE -ErrorAction SilentlyContinue
Set-Location '$S'
& 'C:\Users\chen\AppData\Local\Programs\Python\Python312\python.exe' RGBT_workspace\test_not156.py --script_name seatrack --dataset_name RGBT234 --yaml_name $yaml --mode sequential --threads 1 --variants $name --hmoe_rank 4 --amglora_rank 8 *> '$root\eval_$name.log'
"@
    $tmp = "$root\_rgbt234_run.ps1"
    Set-Content -Path $tmp -Value $cmd -Encoding UTF8
    $p = Start-Process -FilePath $pwshExe -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $tmp) -WindowStyle Hidden -PassThru
    Log "start eval  $name  (RGBT234) pid=$($p.Id)"
    return $p
}

function Start-Train($save, $cfg, $seed) {
    $logName = "train_" + ($save -replace '^output_', '') + ".log"
    if (Test-Path "$root\$logName") {
        if (Select-String -Path "$root\$logName" -Pattern "\[DONE\]|training complete|Save checkpoint" -Quiet) {
            # still start if checkpoint missing
        }
    }
    $ck = Get-ChildItem "$S\$save\checkpoints" -Recurse -Filter "*.pth.tar" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($ck) { Log "skip  train $save (checkpoint exists: $($ck.Name))"; return $null }
    $a = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "$root\run_train.ps1",
           "-SaveDir", $save, "-Config", $cfg, "-Seed", "$seed")
    $p = Start-Process -FilePath $pwshExe -ArgumentList $a -WindowStyle Hidden -PassThru
    Log "start train $save ($cfg) pid=$($p.Id)"
    return $p
}

function Wait-Wave($procs, $label) {
    foreach ($p in $procs) { if ($p -ne $null) { while (-not $p.HasExited) { Start-Sleep -Seconds 15 } } }
    Log "wave done: $label"
}

$bs0 = "$S\output_b_s0\checkpoints\not156_full\SEATrack_ep0015.pth.tar"
$bs1 = "$S\output_b_s1\checkpoints\not156_full\SEATrack_ep0015.pth.tar"
$bs2 = "$S\output_b_s2\checkpoints\not156_full\SEATrack_ep0015.pth.tar"
$fs1 = "$S\output_ft_s1\checkpoints\not156_ft\SEATrack_ep0015.pth.tar"
$fs2 = "$S\output_ft_s2\checkpoints\not156_ft\SEATrack_ep0015.pth.tar"
$off = "$S\output\checkpoints\rgbt\SEATrack_ep0060.pth.tar"
$ftn = "$S\output_ft_nfrg\checkpoints\not156_ft_nfrg\SEATrack_ep0015.pth.tar"

Log "===== pipeline2 start ====="

# ---------------- Stage 1: multi-seed FT / w/o-NFRG degradation results
$wave = @()
$wave += Start-Eval "ft_s1_noise_vis_2.0" $fs1 "rgbt_ft" "noise_vis_2.0" $false "NOT156"
$wave += Start-Eval "ft_s2_noise_vis_2.0" $fs2 "rgbt_ft" "noise_vis_2.0" $false "NOT156"
$wave += Start-Eval "ft_s1_drop_vis"      $fs1 "rgbt_ft" "drop_vis"      $false "NOT156"
$wave += Start-Eval "ft_s2_drop_vis"      $fs2 "rgbt_ft" "drop_vis"      $false "NOT156"
Wait-Wave $wave "stage1a"

$wave = @()
$wave += Start-Eval "b_s1_nogate"               $bs1 "rgbt_full" ""              $true "NOT156"
$wave += Start-Eval "b_s1_nogate_noise_vis_2.0" $bs1 "rgbt_full" "noise_vis_2.0" $true "NOT156"
$wave += Start-Eval "b_s1_nogate_drop_vis"      $bs1 "rgbt_full" "drop_vis"      $true "NOT156"
$wave += Start-Eval "b_s2_nogate"               $bs2 "rgbt_full" ""              $true "NOT156"
Wait-Wave $wave "stage1b"

$wave = @()
$wave += Start-Eval "b_s2_nogate_noise_vis_2.0" $bs2 "rgbt_full" "noise_vis_2.0" $true "NOT156"
$wave += Start-Eval "b_s2_nogate_drop_vis"      $bs2 "rgbt_full" "drop_vis"      $true "NOT156"
Wait-Wave $wave "stage1c"
Log "stage1 complete"

# ---------------- Stage 2: realistic degradations (gamma / Poisson / combined)
$wave = @()
$wave += Start-Eval "seatrack_gamma_vis_4.0"    $off "rgbt"     "gamma_vis_4.0" $false "NOT156"
$wave += Start-Eval "seatrack_poisson_vis_8"    $off "rgbt"     "poisson_vis_8" $false "NOT156"
$wave += Start-Eval "seatrack_lowlight_vis"     $off "rgbt"     "lowlight_vis"  $false "NOT156"
$wave += Start-Eval "ft_s1_gamma_vis_4.0"       $fs1 "rgbt_ft"  "gamma_vis_4.0" $false "NOT156"
Wait-Wave $wave "stage2a"

$wave = @()
$wave += Start-Eval "ft_s1_poisson_vis_8"       $fs1 "rgbt_ft"  "poisson_vis_8" $false "NOT156"
$wave += Start-Eval "ft_s1_lowlight_vis"        $fs1 "rgbt_ft"  "lowlight_vis"  $false "NOT156"
$wave += Start-Eval "b_s0_gamma_vis_4.0"        $bs0 "rgbt_full" "gamma_vis_4.0" $false "NOT156"
$wave += Start-Eval "b_s0_poisson_vis_8"        $bs0 "rgbt_full" "poisson_vis_8" $false "NOT156"
Wait-Wave $wave "stage2b"

$wave = @()
$wave += Start-Eval "b_s0_lowlight_vis"              $bs0 "rgbt_full" "lowlight_vis"  $false "NOT156"
$wave += Start-Eval "b_s0_nogate_gamma_vis_4.0"      $bs0 "rgbt_full" "gamma_vis_4.0" $true  "NOT156"
$wave += Start-Eval "b_s0_nogate_poisson_vis_8"      $bs0 "rgbt_full" "poisson_vis_8" $true  "NOT156"
$wave += Start-Eval "b_s0_nogate_lowlight_vis"       $bs0 "rgbt_full" "lowlight_vis"  $true  "NOT156"
Wait-Wave $wave "stage2c"
Log "stage2 complete"

# ---------------- Stage 3: RGBT234 zero-shot with new recipe + train FT+NFRG
$wave = @()
$wave += Start-RGBT234 "rgbt234_b_s0" $bs0 "rgbt_full"
$wave += Start-Train "output_ft_nfrg" "not156_ft_nfrg" 0
Wait-Wave $wave "stage3 (RGBT234 + FT+NFRG training)"
Log "stage3 complete"

# ---------------- Stage 4: FT+NFRG evaluation
$wave = @()
$wave += Start-Eval "ft_nfrg"                $ftn "rgbt_ft_nfrg" ""              $false "NOT156"
$wave += Start-Eval "ft_nfrg_noise_vis_2.0"  $ftn "rgbt_ft_nfrg" "noise_vis_2.0" $false "NOT156"
$wave += Start-Eval "ft_nfrg_drop_vis"       $ftn "rgbt_ft_nfrg" "drop_vis"      $false "NOT156"
$wave += Start-Eval "ft_nfrg_lowlight_vis"   $ftn "rgbt_ft_nfrg" "lowlight_vis"  $false "NOT156"
Wait-Wave $wave "stage4"

Log "PIPELINE2_DONE"