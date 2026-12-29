# NOTFusion

Code accompanying the paper:

> **Noise-Floor Reliability Gating Against Cross-Modal Contamination in Nighttime Visible-Thermal Tracking**

This repository is the reference implementation for the above paper, prepared for submission to *Neurocomputing*. It builds on the official SEATrack RGB-T tracker and provides the NDA, NFRG, and AGHM components, training configurations, evaluation scripts, and analysis code used in the paper.

The method is a **parameter-efficient fine-tuning (PEFT)** wrapper on top of a
frozen RGB-T tracker backbone (SEATrack, ViT-B). Starting from the official
SEATrack RGB-T checkpoint, only **1.08 M** new parameters are trained on the
NOT-156 low-illumination night-time dataset:

| Component | What it does | Trainable params |
|---|---|---|
| **NDA** — Noise-Decoupled Alignment | per-token residual adapter (`Linear(C→C/16)→GELU→Linear(C/16→C)`, last layer zero-initialised) applied to the layer-normalised visible tokens of the six alignment layers before their QKV projections; trained end-to-end by the tracking objective | 0.44 M |
| **NFRG** — Noise-Floor Reliability Gate | **parameter-free, closed-form** per-frame modality reliability `u = (u_v, u_t)`; `u_v` combines an Immerkaer noise-floor estimate (white-noise sensitive by construction, `u_snr = S²/(S²+(4σ̂)²)`), an 8×8 pooled structure-energy term `S` and an exposure term `d/(d+0.02)`; `u_t` is a thermal center-vs-border contrast term `c/(c+0.02)`. `u` directly scales the cross-modal guidance of both streams and is fed to the HMoE quality router; `GATE_GUIDANCE=0` disables the scaling at inference (the "w/o NFRG" ablation) | 0 |
| **AGHM** — Attribute-Guided Hard Sample Mining | attribute-reweighted sequence sampling (`not156_attributes.json`, `b = 2.0`) + symmetric attention-consistency loss `L_mc` (`λ_mc = 0.05`) on the last alignment layer | 0 |

Total trainable during fine-tuning: **1.08 M** (0.64 M base PEFT + 0.44 M NDA), i.e. ~0.28% of the ViT-B backbone.

## Repository layout

```
.
├── lib/                         # model, training and test code (from SEATrack, extended)
│   ├── models/layers/reliability_head.py   # NFRG: ReliabilityGate (parameter-free)
│   ├── models/layers/noise_decoupling.py   # NDA residual adapter blocks
│   ├── models/seatrack/vit_ci.py           # backbone: gate → guidance, NDA, HMoE
│   ├── test/tracker/seatrack.py            # tracker with inference-time modality ablation
│   └── train/actors/seatrack.py            # losses, AGHM consistency term
├── experiments/seatrack/
│   ├── not156_full.yaml         # Ours (NDA + NFRG + AGHM)
│   ├── not156_ft.yaml           # FT baseline (pure fine-tuning, all modules off)
│   ├── not156_ft_noiseaug.yaml  # robust-training baseline: FT + visible Gaussian-noise augmentation
│   ├── not156_ft_moddrop.yaml   # robust-training baseline: FT + symmetric modality dropout
│   ├── not156_ab_no_noise.yaml  # w/o NDA
│   ├── not156_ab_no_attr.yaml   # w/o AGHM
│   ├── not156_ft_nfrg.yaml      # minimal recipe: FT + NFRG only (no NDA / AGHM)
│   ├── rgbt_full.yaml           # test-time config of Ours
│   ├── rgbt_ft.yaml             # test-time config of FT
│   └── rgbt_ft_nfrg.yaml        # test-time config of FT + NFRG
├── scripts/
│   ├── convert_not156.py        # official NOT-156 test → LasHeR layout
│   ├── convert_not156_train.py  # official NOT-156 train → LasHeR layout
│   ├── test_not156.py           # sequential evaluation on NOT-156 (all 50 sequences)
│   ├── eval_not156.py           # SR_AUC / PR@20 / PR@0.05 / SR@0.5 / mean IoU
│   ├── paired_stats.py          # per-sequence metrics + paired Wilcoxon tests
│   ├── modality_strata.py       # attribute-stratified analysis
│   ├── summarize_planb.py       # aggregate all variants → planb_stats.txt / planb_metrics.json
│   ├── planb_tables.py          # seed aggregates, degradation, attribute table
│   ├── reliability_stats.py     # frame-level NFRG statistics (CPU, Table 6 of the paper)
│   ├── round2_report.py         # round-2 experiments: multi-seed stress, realistic degradations, RGBT234
│   ├── baseline_report.py       # robust-training baselines (noise augmentation, modality dropout)
│   └── pipeline2.ps1            # Windows batch driver for the round-2 experiments
│   └── not156_attributes.json   # 18 sequence attributes for the 50 test sequences
├── not156_attributes.json       # same file at repo root (default path used by training)
├── requirements.txt
├── environment.yaml             # original SEATrack conda environment
└── LICENSE                      # MIT (inherited from SEATrack)
```

## 1. Environment

```bash
pip install -r requirements.txt      # torch>=2.6, timm, scipy, opencv-python, ...
```

Tested with Python 3.12, PyTorch 2.8.0 + CUDA 12.9, one RTX 4090 (24 GB).

## 2. Data

1. Download the official **NOT-156** dataset (night-time RGB-T, 50 test + 106 train
   sequences) from its public release.
2. Convert it to the LasHeR directory layout (`<seq>/visible/*.jpg`,
   `<seq>/infrared/*.jpg`, `<seq>/visible.txt`, `<seq>/infrared.txt`):

```bash
python scripts/convert_not156.py       --zip <NOT156_test.zip>  --out data/NOT156_test
python scripts/convert_not156_train.py --src <raw NOT156 train> --dst data/NOT156_train
```

3. Download the official **SEATrack RGB-T checkpoint**
   (`SEATrack_ep0060.pth.tar`) and the OSTrack ViT-B init (`OSTrack_ep0300.pth.tar`)
   as described in the SEATrack repository. Put the SEATrack checkpoint anywhere
   and pass it through `WARMSTART_CKPT` (training) / `TEST_CKPT` (testing).

All paths are read from environment variables, there are no hard-coded paths:

| Variable | Used by | Meaning |
|---|---|---|
| `NOT156_DIR` | test, eval | NOT-156 test split (LasHeR layout) |
| `RGBT234_DIR` | test | RGBT234 (LasHeR layout) |
| `NOT156_TRAIN_DIR` | training | NOT-156 train split (LasHeR layout) |
| `NOT156_ATTR_JSON` | training | attribute json (default: `./not156_attributes.json`) |
| `WARMSTART_CKPT` | training | official SEATrack RGB-T checkpoint |
| `TEST_CKPT` | test | checkpoint to evaluate |
| `MOD_ABLATE` | test | `drop_vis` \| `drop_tir` \| `noise_vis_1.0` \| `noise_vis_2.0` \| `gamma_vis_4.0` \| `poisson_vis_8` \| `lowlight_vis` |
| `GATE_GUIDANCE` | test | `0` = inference-time ablation "w/o NFRG" |
| `SEATRACK_WORKSPACE` | training | output root (default: `./output`) |

## 3. Training

Training is a 15-epoch fine-tune on NOT-156 train (8,000 samples/epoch, batch 8,
lr 2e-4, AdamW, bf16; 40 min per run on one RTX 4090; seeds 0/1/2 reported in the paper).

```bash
cd SEATrack_repo_root                                   # this directory
export LOCAL_RANK=-1
export NOT156_TRAIN_DIR=/path/to/NOT156_train
export NOT156_ATTR_JSON=./not156_attributes.json
export WARMSTART_CKPT=/path/to/SEATrack_ep0060.pth.tar

# Ours (NDA + NFRG + AGHM); seeds 0, 1, 2 → output_b_s0 / output_b_s1 / output_b_s2
python lib/train/run_training.py --script seatrack --config not156_full \
       --save_dir ./output_b_s0 --seed 0
# FT baseline (all modules off, same schedule / data / warm start); seeds 0, 1, 2
python lib/train/run_training.py --script seatrack --config not156_ft \
       --save_dir ./output_ft_s1 --seed 1
# ablations (seed 0)
python lib/train/run_training.py --script seatrack --config not156_ab_no_noise --save_dir ./output_b_nonda  --seed 0
python lib/train/run_training.py --script seatrack --config not156_ab_no_attr  --save_dir ./output_b_noaghm --seed 0
# robust-training baselines (reviewer controls, seed 1; see TRAIN.BASELINE_AUG in config.py)
python lib/train/run_training.py --script seatrack --config not156_ft_noiseaug --save_dir ./output_ft_noiseaug_s1 --seed 1
python lib/train/run_training.py --script seatrack --config not156_ft_moddrop  --save_dir ./output_ft_moddrop_s1  --seed 1
```

Checkpoints are written to `<save_dir>/checkpoints/<config>/SEATrack_ep0015.pth.tar`.
Windows users: `scripts/run_train.ps1 -SaveDir output_b_s0 -Config not156_full -Seed 0`
wraps the same command.

## 4. Evaluation on NOT-156 (all 50 sequences)

```bash
export LOCAL_RANK=-1
cd SEATrack_repo_root
export NOT156_DIR=/path/to/NOT156_test
export TEST_CKPT=./output_b_s0/checkpoints/not156_full/SEATrack_ep0015.pth.tar

# clean
python scripts/test_not156.py --script_name seatrack --dataset_name NOT156 \
       --yaml_name rgbt_full --mode sequential --threads 1 \
       --variants b_s0 --hmoe_rank 4 --amglora_rank 8
# stress tests (same checkpoint, corrupted input at test time)
MOD_ABLATE=noise_vis_2.0 python scripts/test_not156.py ... --variants b_s0_noise_vis_2.0 ...
MOD_ABLATE=noise_vis_1.0 python scripts/test_not156.py ... --variants b_s0_noise_vis_1.0 ...
MOD_ABLATE=drop_vis      python scripts/test_not156.py ... --variants b_s0_drop_vis ...
MOD_ABLATE=drop_tir      python scripts/test_not156.py ... --variants b_s0_drop_tir ...
# FT baseline uses --yaml_name rgbt_ft and its own checkpoint
# "w/o NFRG" ablation: same Full checkpoint, add GATE_GUIDANCE=0
GATE_GUIDANCE=0 python scripts/test_not156.py ... --variants b_s0_nogate ...
```

Predictions are stored in `RGBT_workspace/<variants>/NOT156/<seq>.txt`.
Metrics and statistics:

```bash
python scripts/eval_not156.py --res_dir RGBT_workspace/b_s0/NOT156 --gt_dir $NOT156_DIR
# aggregate all variants (means, paired Wilcoxon tests, stress-test contrasts)
python scripts/summarize_planb.py     # writes planb_stats.txt and planb_metrics.json
python scripts/planb_tables.py        # seed aggregates, degradation, attribute table
```

`MOD_ABLATE` options (applied to the search-region visible stream at test time,
identical to the paper):
`drop_vis` (zero visible), `drop_tir` (zero thermal), `noise_vis_1.0`,
`noise_vis_2.0` (additive Gaussian noise N(0, σ²) on the visible image, σ ∈ {1.0, 2.0}),
`gamma_vis_4.0` (deterministic gamma darkening p→p⁴), `poisson_vis_8` (photon-limited
Poisson noise Poisson(8p)/8), `lowlight_vis` (gamma 4 followed by Poisson(8·p⁴)/8).
Each evaluation takes ~20 GPU-min on one RTX 4090.

## 5. Main results (NOT-156 test, 50 sequences, SR_AUC)

| Variant | Clean | Visible + N(0, 2.0) | Visible removed |
|---|---|---|---|
| SEATrack (zero training, official ckpt) | 0.6363 | 0.5440 | 0.4759 |
| FT (plain fine-tuning), seed 0 / 3-seed mean±std | 0.6896 / 0.6944±0.0042 | 0.5866 / 0.5783±0.0115 | 0.5954 / 0.5981±0.0231 |
| **Ours (NDA + NFRG + AGHM)**, seed 0 / 3-seed mean±std | **0.6981 / 0.6927±0.0059** | **0.6462 / 0.6405±0.0063** | 0.6460 / 0.6193±0.0234 |
| Ours w/o NFRG (same ckpt, `GATE_GUIDANCE=0`) | 0.7009 / 0.6954±0.0089 | 0.5654 / 0.5675±0.0080 | 0.5772 / 0.5878±0.0093 |
| Ours w/o NDA (seed 0) | 0.6894 | 0.6320 | --- |
| Ours w/o AGHM (seed 0) | 0.6900 | 0.6394 | --- |
| FT + NFRG only (minimal recipe, seed 0) | 0.6813 | 0.6284 | 0.5939 |

Clean accuracy of Ours matches FT (three-seed difference −0.0018, p=0.84); the gain appears when the
visible stream is unreliable: pooled over three seeds full beats FT by +0.0622 SR_AUC under white noise
(p = 1.0e-4, 38/12 sequences) and by +0.0730 over the gate-off variant (p = 1.6e-4), while gate-off is
statistically at the FT level (−0.0108, p = 0.36). Under visible removal full beats FT by +0.0212
(p = 0.0074) and gate-off by +0.0315 (p = 0.0119). The minimal recipe (plain FT + NFRG only) recovers
about 70% of the white-noise gap (+0.0418 over FT seed 0, p = 0.0016).

Realistic low-light proxies (fixed checkpoints, visible stream modified in pixel space):

| Visible condition | SEATrack | FT (seed 1) | Ours (seed 0) | w/o NFRG (seed 0) |
|---|---|---|---|---|
| Clean | 0.6363 | 0.6970 | 0.6981 | 0.7009 |
| gamma = 4 (p -> p^4) | 0.5705 | 0.6469 | 0.6381 | 0.6407 |
| Poisson (8 photons) | 0.5694 | 0.5898 | **0.6478** | 0.5835 |
| gamma 4 + Poisson | 0.5831 | 0.6313 | **0.6521** | 0.6168 |

The gate helps under photon-limited noise (+0.058 over FT, p=4.5e-4) and combined low light
(+0.021 over FT; +0.035 over gate-off, p=0.042), but not under deterministic gamma darkening
(−0.009 vs FT, p=0.84), where the noise floor is unchanged and only the exposure term responds.
Frame-level gate statistics: `reliability_stats.txt` (Table 6). Sequence-level median `u_v` does not
rank visible usefulness (Spearman rho=+0.006, p=0.97 against the visible-removal drop).

Zero-shot RGBT234 (234 sequences, 116,649 frames): SEATrack 0.6276 SR_AUC / 0.8623 PR@20 / 0.6251 mIoU;
Ours seed 0 0.6305 / 0.8430 / 0.6278 — parity on success AUC, slightly lower centre precision.

All numbers and paired Wilcoxon tests: `round2_report.py` -> `round2_report.txt` / `round2_metrics.json`.

Robust-training baselines (`baseline_report.py` -> `baseline_report.txt` / `baseline_metrics.json`),
seed 1, same warm start / 15-epoch recipe / 0.64M trainable parameters:

| Variant (seed 1) | Clean | Noise sigma=2 | Visible removed | Poisson (8) | gamma=4 + Poisson |
|---|---|---|---|---|---|
| FT | 0.6970 | 0.5831 | 0.6224 | 0.5898 | 0.6313 |
| FT + visible-noise augmentation | 0.6942 | 0.6137 | 0.6010 | 0.6197 | 0.6360 |
| FT + modality dropout | 0.6832 | 0.5770 | 0.6148 | 0.5920 | 0.6218 |
| Ours (seed 1; realistic proxies not evaluated) | 0.6864 | 0.6337 | 0.6027 | --- | --- |

Noise augmentation preserves clean accuracy and recovers about half of the white-noise gap
(+0.0306 over FT, p=0.0076) and a similar Poisson gain (+0.0299, p=9.5e-5), but does not improve
visible removal or combined low light. Symmetric modality dropout is slightly below FT on every
condition (all p>=0.19). Ours stays numerically above noise augmentation under white noise
(seed 1 +0.020, p=0.50; seed 0 +0.033, p=0.089) and Poisson (+0.028, p=0.20), not resolved on one seed.
## 6. License and acknowledgement

This code is released under the MIT license (see `LICENSE`), inherited from the
SEATrack repository (<https://github.com/.../SEATrack>). The backbone and the
HMoE / AMGLoRA modules are from SEATrack; the NDA adapter, the NFRG gate, the
AGHM training scheme, the evaluation scripts and the NOT-156 protocol are ours.

