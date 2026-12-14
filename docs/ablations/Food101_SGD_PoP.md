# SGD proof of problem on Food101 and STL-10

**Food101 protocol frozen 7 December 2026 · STL-10 extension completed 14 December 2026**

**Closed 14 December 2026 · PoP successful.** The hard-accuracy deficit persisted under SGD with zero momentum.

## Question and prediction

Does SoftStairs W2 trail Torch W2 in hard validation accuracy under momentum-free SGD when the floating-weight control learns successfully? The proposed mechanism is that SoftStairs changes which weights contribute gradients as the derivative varies across each cell and over training. AdamW accumulates first and second moments of those **latent-weight gradients**. Persistent moments can affect the update after the gate changes. Plain SGD removes both optimizer moment buffers. Torch's separate EMA observer continues updating the extrema of the detached, pre-quantization weights on training forwards. The existing SoftStairs arm uses fixed ranges, and the optional SoftStairs range observer, when enabled, also reads latent weights. This study keeps that option disabled and tests the optimizer explanation indirectly.

## Food101 randomized complete block

One training seed (`42`), three independently launched models, one model per arm, and no reruns. The run is the experimental unit. The block holds initialization, pretrained weights, head seed, stratified split, data shuffle and augmentation seeds, and the device constant. The same loaders, SGD recipe, loss, batch sizes, training length and evaluation examples apply across arms. The schedule comes from `experimental-design/scripts/randomization.py` with `block_randomization(3, ['float', 'torch_qat', 'softstairs'], block_size=3, seed=20261207)`. A single local RTX 5080 runs the arms sequentially in this order.

| Order | Arm | Weights during training | Weights for primary evaluation |
|---:|---|---|---|
| 1 | Torch QAT W2 | Hard fake quantization with per-output-channel EMA min/max, coefficient 0.01, and stock backward | Hard fake quantization with observer frozen |
| 2 | Floating control | Floating weights | Floating weights |
| 3 | SoftStairs QAT W2 | Standard soft forward with the normalized gate, async factor 10 and the existing exponential temperature schedule from 0.4 toward 0.05 | Hard-rounded weights on its fixed grid |

Both W2 arms use four codes `[-2, 1]` and the same quantized `Linear` and `Conv2d` targets. The recipe uses pretrained `deit_small_patch16_224`, 30 epochs, BF16 autocast on CUDA, microbatch 16 with accumulation 4, and zero weight decay. The proposed common SGD learning rate is **0.01**, constant, with **zero momentum**. The Food101 run uses 45,450 training images and 30,300 disjoint validation images from a single stratified split (`split_seed=42`). The official test partition is reserved. [Resolved SGD recipe](../../experiments/CV/logs/food101_sgd_pop/2026-12-07_seed42/03_softstairs/.hydra/config.yaml)

## Outcomes and interpretation

- **Primary** is epoch-30 hard validation micro top-1 and the difference `SoftStairs − Torch`, in percentage points. The floating-weight comparison is a concurrent control for whether SGD fine-tunes this backbone effectively. Secondary outcomes are epoch-30 hard validation cross-entropy, hard training top-1 and cross-entropy on the same stratified 5,050-image training subset with validation transforms, and the SoftStairs validation soft-to-hard gap. The per-epoch training cross-entropy and validation curves provide descriptive trajectory checks.
- **Proof of problem.** A sizeable SoftStairs deficit with both concurrent controls learning shows that the deficit can persist without optimizer moment buffers.
- **Replication and stopping.** The one-seed budget is descriptive, so report endpoint values, differences, and completion status. Images, batches, and epochs do not provide independent training replications. There is no across-seed confidence interval or significance claim. Use epoch 30 even if an earlier checkpoint scores higher. A failed or interrupted arm is reported with its last logged epoch and remains a single attempt.

## DeiT-S/16 on Food101

All three arms finished epoch 30 on 7 December 2026 in the prespecified order, one attempt each. Torch QAT ran from 13:33 to 14:55, floating weights from 14:55 to 15:27, and SoftStairs from 15:27 to 16:18 Moscow time. A concurrent GPU process was observed during part of the Torch arm and the epoch intervals increased. The evaluation uses the prescribed epochs and data. The environment used an NVIDIA GeForce RTX 5080, PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128, and timm 1.0.31. The manifest contains the resolved commands, source hashes and pretrained checkpoint revision. [Launch manifest](../../experiments/CV/logs/food101_sgd_pop/2026-12-07_seed42/plan.json) · [Completion record](../../experiments/CV/logs/food101_sgd_pop/2026-12-07_seed42/status.json)

| Arm | Online train CE | Hard train top-1 | Hard train CE | Hard val top-1 | Hard val CE | Best hard val top-1 |
|---|---:|---:|---:|---:|---:|---:|
| [Floating weights](../../experiments/CV/logs/food101_sgd_pop/2026-12-07_seed42/02_float/metrics.csv) | 0.435 | 97.68% | 0.103 | **80.27%** | 0.783 | 80.34% (28) |
| [Torch QAT W2](../../experiments/CV/logs/food101_sgd_pop/2026-12-07_seed42/01_torch_qat/metrics.csv) | 1.334 | 76.73% | 0.849 | **67.10%** | 1.263 | 67.76% (29) |
| [SoftStairs W2](../../experiments/CV/logs/food101_sgd_pop/2026-12-07_seed42/03_softstairs/metrics.csv) | 0.989 | 69.19% | 1.198 | **59.62%** | 1.583 | 59.98% (25) |

![Seed-42 QAT trajectories under SGD](../../figures/food101_deit_sgd_qat_curves.svg)

The primary SoftStairs − Torch difference was **−7.48 percentage points**. At the same epoch SoftStairs scored **73.72%** before rounding, with soft validation CE **1.001**. Rounding cost **14.10 points**. SoftStairs had lower online training CE than Torch, while scoring **7.54 points lower** and having **0.350 higher CE** when both were evaluated with hard weights on the same training examples. The hard-weight fit was already weaker on the training subset.

## Inception-v3 on STL-10

In both Inception tables, **forward val top-1** is validation accuracy with the weights used in the training forward pass. **Hard val top-1** and **hard val CE** use hard fake-quantized weights for W2. Torch already uses these weights in its forward pass. The floating control uses ordinary floating weights for both columns.

The completed extension uses the same three SGD arms as the Food101 study on the existing seed-42 STL-10 split (4,000 training and 1,000 validation images). Each arm ran once for 30 epochs with learning rate 0.01, zero momentum and zero decay. Both W2 arms target the same 95 main-path weights and use four codes. The SoftStairs arm uses the standard normalized fixed grid and advances the quantizer after each optimizer commit. The primary endpoint is epoch-30 hard validation top-1.

### STL-10 SGD results

| Arm | Epochs completed | Train loss | Forward val top-1 | Hard val top-1 | Hard val CE |
|---|---:|---:|---:|---:|---:|
| [Floating weights](../../experiments/CV/logs/inception_w2/stl10_sgd_seed42/float/metrics.csv) | 30/30 | 0.014 | 97.10% | 97.10% | 0.103 |
| [Torch W2](../../experiments/CV/logs/inception_w2/stl10_sgd_seed42/torch_qat/metrics.csv) | 30/30 | 0.196 | 70.20% | 70.20% | 1.193 |
| [SoftStairs W2](../../experiments/CV/logs/inception_w2/stl10_sgd_seed42/softstairs/metrics.csv) | 30/30 | 1.207 | 57.30% | 13.90% | 47.964 |

At epoch 30, hardening SoftStairs reduced validation top-1 by **43.40 percentage points**. Torch led hard SoftStairs by **56.30 points** on the same 1,000 images. This comparison uses one seed and the normalized fixed-grid SoftStairs recipe. [Resolved SGD recipe](../../experiments/CV/logs/inception_w2/stl10_sgd_seed42/softstairs/.hydra/config.yaml) · [Checkpoint validation](../../experiments/CV/logs/inception_w2/stl10_sgd_seed42/reloaded_validation.json)

## Inception-v3 on Food101

The three seed-42 arms use the Inception Food101 split with 45,450 training and 30,300 validation images. Each runs for 30 epochs in FP32 with batch size 64, learning rate 0.01, zero momentum and zero weight decay. Both W2 arms target the same 95 main-path weights. Normalized SoftStairs uses a fixed per-row grid and steps its schedule after every optimizer commit. The primary endpoint is epoch-30 hard validation top-1. [Resolved SGD recipe](../../experiments/CV/logs/inception_w2/food101_sgd_seed42/softstairs/.hydra/config.yaml)

Torch W2 stopped after epoch 10. Its authorized seed-42 replacement stopped after epoch 18. Both launchers received SIGTERM before an epoch-30 checkpoint was produced. [Original attempt](../../experiments/CV/logs/inception_w2/food101_sgd_seed42/torch_qat/status.txt) · [Replacement record](../../experiments/CV/logs/inception_w2/food101_sgd_seed42/torch_qat_replacement/status.txt)

### Food101 Inception-v3 SGD results

| Arm | Last completed epoch | Train loss | Forward val top-1 | Hard val top-1 | Hard val CE |
|---|---:|---:|---:|---:|---:|
| [Floating weights](../../experiments/CV/logs/inception_w2/food101_sgd_seed42/float/metrics.csv) | 30/30 | 0.129 | 76.04% | 76.04% | 1.119 |
| [SoftStairs W2](../../experiments/CV/logs/inception_w2/food101_sgd_seed42/softstairs/metrics.csv) | 30/30 | 1.507 | 62.24% | 2.25% | 28.518 |
| [Torch W2, interrupted](../../experiments/CV/logs/inception_w2/food101_sgd_seed42/torch_qat/metrics.csv) | 10/30 | 2.365 | 20.74% | 20.74% | 3.713 |
| [Torch W2 replacement, interrupted](../../experiments/CV/logs/inception_w2/food101_sgd_seed42/torch_qat_replacement/metrics.csv) | 18/30 | 1.664 | 37.60% | 37.60% | 2.621 |

SoftStairs lost **59.99 percentage points** upon hardening at epoch 30. The two interrupted Torch measurements are interim results. The primary epoch-30 SoftStairs–Torch difference remains unavailable.

Reloading the final checkpoints reproduced 23,040 correct predictions for floating weights, 18,860 for soft SoftStairs weights and 683 for hard SoftStairs weights on the same 30,300 images. All 95 targeted hard weight tensors passed the per-row four-level check. [Checkpoint validation](../../experiments/CV/logs/inception_w2/food101_sgd_seed42/reloaded_validation.json)

## Historical AdamW comparison

The table compares epoch-30 hard validation top-1 at seed 42. For floating weights it uses ordinary validation top-1. Each change is SGD minus AdamW, in percentage points, calculated from the original CSV values before rounding. SGD used learning rate 0.01, AdamW used 0.0001 on DeiT and 0.001 on Inception, and both used zero weight decay. The historical STL-10 runner maps its configuration label `Adam` to `torch.optim.AdamW`.

| Backbone and dataset | Arm | AdamW | SGD | Change | Epoch logs |
|---|---|---:|---:|---:|---|
| DeiT-S/16 · Food101 | Floating | 78.13% | 80.27% | +2.14 | [AdamW](../../experiments/CV/logs/food101_vit_study/full_2026-12-03_18-22-12_674428/01_42_float/metrics.csv) · [SGD](../../experiments/CV/logs/food101_sgd_pop/2026-12-07_seed42/02_float/metrics.csv) |
| DeiT-S/16 · Food101 | Torch W2 | 69.96% | 67.10% | -2.86 | [AdamW](../../experiments/CV/logs/food101_vit/torch_qat_w2_seed42_20261204_182207/metrics.csv) · [SGD](../../experiments/CV/logs/food101_sgd_pop/2026-12-07_seed42/01_torch_qat/metrics.csv) |
| DeiT-S/16 · Food101 | SoftStairs W2 | 67.10% | 59.62% | -7.48 | [AdamW](../../experiments/CV/logs/food101_vit_study/full_2026-12-03_18-22-12_674428/03_42_w2_soft/metrics.csv) · [SGD](../../experiments/CV/logs/food101_sgd_pop/2026-12-07_seed42/03_softstairs/metrics.csv) |
| Inception-v3 · STL-10 | Torch W2 | 79.20% | 70.20% | -9.00 | [AdamW](../../experiments/CV/logs/inception_w2/correction_seed42/stl10_torch_qat/metrics.csv) · [SGD](../../experiments/CV/logs/inception_w2/stl10_sgd_seed42/torch_qat/metrics.csv) |
| Inception-v3 · Food101 | SoftStairs W2 | 2.48% | 2.25% | -0.22 | [AdamW](../../experiments/CV/logs/inception_w2/correction_seed42/food101_softstairs/metrics.csv) · [SGD](../../experiments/CV/logs/inception_w2/food101_sgd_seed42/softstairs/metrics.csv) |
| Inception-v3 · Food101 | Torch W2 | 63.68% | Incomplete | — | [AdamW](../../experiments/CV/logs/inception_w2/correction_seed42/food101_torch_qat_20261209/metrics.csv) · [SGD replacement](../../experiments/CV/logs/inception_w2/food101_sgd_seed42/torch_qat_replacement/metrics.csv) |

At epoch 18, the last epoch available for the Food101/Inception Torch replacement, AdamW reached 60.60% and SGD 37.60% (-23.00 points). The Inception floating controls have no verified historical AdamW endpoint on the corresponding PoP splits.

On Food101/DeiT the SoftStairs deficit relative to Torch widened from 2.86 points with AdamW to 7.48 with SGD. SoftStairs forward accuracy changed from 74.23% to 73.72%. On Food101/Inception the fixed-grid SoftStairs forward score fell from 68.27% to 62.24%, while both hard endpoints stayed below 2.5%.

**STL-10 SoftStairs has a cross-protocol reference.** The historical normalized warped run reached 66.10% hard top-1 with AdamW. The fixed-grid SGD arm reached 13.90% (-52.20 points). The historical arm learned a warp and cooled once per epoch to a target of 0.0005. The SGD arm cooled after each optimizer step to a target of 0.05. These differences prevent attribution of that drop to the optimizer. [Historical metrics](../../experiments/CV/logs/InceptionNet_STL10_strexp_af1_b2_tstandard_majNone_normTrue_wd0.0_optAdam_perrowTrue_warpTrue/version_0/metrics.csv) · [Historical settings](../../experiments/CV/logs/InceptionNet_STL10_strexp_af1_b2_tstandard_majNone_normTrue_wd0.0_optAdam_perrowTrue_warpTrue/version_0/hparams.yaml)

## Conclusion

**The completed SGD runs meet the proof-of-problem criterion.** At epoch 30, fixed-grid SoftStairs W2 trailed Torch W2 in hard validation top-1 by **7.48 percentage points on DeiT/Food101** and **56.30 points on Inception/STL-10**. The floating controls reached 80.27% and 97.10%, respectively. Both deficits occurred with momentum-free SGD, ruling out AdamW’s moment buffers as a necessary cause.

On DeiT/Food101, the SGD recipe improved floating top-1 by 2.14 points over AdamW, while the SoftStairs hard-accuracy gap behind Torch widened from **2.86 to 7.48 points**. On Inception/Food101, SoftStairs hard top-1 stayed below 2.5% with either optimizer. Hardening the SGD model cost **59.99 points**. The interrupted Torch runs leave the epoch-30 comparison open for that setting.

The mechanism remains unresolved. Each recipe used one seed, the optimizers used different learning rates, and the historical STL-10 SoftStairs run also changed the warp and cooling schedule. The results establish that the deficit can occur under SGD. Its typical size across seeds and the contributions of optimizer moments, range estimation and the SoftStairs derivative remain open.
