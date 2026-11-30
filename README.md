# Condition-Aware Vehicle Detection from Traffic Cameras

Fine-tuning YOLO26 to detect and count vehicles reliably across sunny, cloudy, rainy and night conditions on the UA-DETRAC benchmark.

**Avasarala Lakshmi Vineesha** · M.S. Computational Data Science, UC Riverside · CS279 Capstone, Fall 2026

![AP by condition](figures/ap-by-condition.png)

---

## Highlights

- **Beat a modern YOLO26 baseline** with a new fine-tuning method, under a controlled comparison where only the fine-tuning method differs: **79.94 vs 78.90 AP** (all-point AP **81.97 vs 80.88**) on all 56,340 test frames.
- **Both models outperform the published YOLOv3 result** (76.17 AP) from the UA-DETRAC benchmark paper, scored with a comparable protocol.
- **Fewer missed small vehicles in every condition** (3 to 7 percentage points) and **lower counting error** (2.51 → 2.23 vehicles per frame, 4.55 → 3.86 in rain).
- **Statistically checked:** a bootstrap over test videos gives a 95% interval of **+0.20 to +1.97 AP** for the gain.
- **Ablation study** of three extensions, selected on validation and scored once on test, including an honest analysis of what did not transfer.
- **Reimplemented the benchmark's scoring** (IoU 0.7, 11-point and all-point AP, ignored regions, truncation rule) from the paper's description.

## Problem

Roadside cameras can count traffic, but detectors trained on mixed footage perform worst in exactly the conditions that matter most: rain, crowding and darkness. In UA-DETRAC, the baseline scores 89.41 AP on sunny video but only 70.13 AP in rain. Rainy test videos are the most crowded (14.84 vehicles per frame) and the most occluded (40.68% of vehicles at least partly hidden), even though they are as bright as sunny videos.

**Goal:** a fine-tuning method that improves detection where standard fine-tuning is weakest, measured against a strong, identical baseline.

## Method: condition-aware fine-tuning

Both models start from the same COCO-pretrained **YOLO26 small** weights, use the same 7,433 training frames (every 10th frame of 54 training videos), 640-pixel images, batch size 16 and seed. Only the fine-tuning differs.

| Step | Baseline (standard fine-tuning) | Proposed (condition-aware fine-tuning) |
|---|---|---|
| Sampling | Frames as they occur | Conditions rebalanced by repeating frames, and frames with vans or "others" shown twice as often. Nothing removed (17,099 images) |
| Augmentation | Library defaults | Each extra copy augmented for its condition: rain streaks and motion blur for rainy copies, darkening for sunny copies (synthetic night), either for cloudy. Wider zoom range for more small vehicles |
| Training | One stage | Stage 1 on the balanced set, then Stage 2 for 10 epochs at one tenth of the learning rate on the weakest validation condition (night), mixed with other conditions to avoid forgetting |
| Model selection | Best validation checkpoint | Stage chosen by benchmark AP on all 9,597 validation frames. The test set is never used for any choice |

The proposed model saw **fewer** training images in total (~280,000) than the baseline (~297,000), so the gain does not come from extra training.

## Results

Benchmark AP at IoU 0.7 on the full UA-DETRAC test set (40 videos, 56,340 frames):

| Condition | YOLOv3 [1] | YOLO26 baseline | **Proposed** | All-point AP: baseline → proposed |
|---|---|---|---|---|
| **Overall** | 76.17 | 78.90 | **79.94** | 80.88 → **81.97** |
| Sunny | 87.88 | 89.41 | **89.51** | 91.19 → 91.21 |
| Cloudy | 81.16 | 80.57 | **86.87** | 87.00 → **88.62** |
| Rainy | 65.04 | 70.13 | **70.81** | 73.50 → **75.08** |
| Night | 78.94 | 76.35 | **76.44** | 77.38 → 77.65 |

**Counting** (mean absolute error in vehicles per frame, lower is better):

| | Overall | Sunny | Cloudy | Rainy | Night |
|---|---|---|---|---|---|
| Baseline | 2.51 | 0.89 | 2.09 | 4.55 | 2.44 |
| **Proposed** | **2.23** | **0.74** | 2.07 | **3.86** | **2.18** |

**Small vehicles (under 50 px) missed:**

| | Sunny | Cloudy | Rainy | Night |
|---|---|---|---|---|
| Baseline | 30.2% | 33.7% | 61.6% | 65.9% |
| **Proposed** | **22.9%** | **30.9%** | **54.5%** | **59.6%** |

![Small vehicles missed](figures/small-vehicle-miss-rate.png)

### What the results show

- The gain is real but modest (about 1 AP), consistent across resampled test videos, and strongest in cloudy and rainy scenes.
- 11-point AP can jump by up to 9 points when a model just crosses one recall level. The cloudy 11-point gain (+6.30) is mostly such a step, and all-point AP shows the true cloudy gain is about +1.6. Both metrics are reported for every result.
- Night remains below YOLOv3. Testing at 960 pixels (without retraining) raised night AP for both models, which motivates the high-resolution retraining below.

## Ablation: three targeted extensions

To address the remaining weaknesses (vans mistaken for cars, heavily occluded vehicles), I trained three variants with the same budget and a selection rule fixed before training.

| Variant | Change | Key test finding |
|---|---|---|
| V1 | Classification loss weight 0.5 → 1.0 | Higher van accuracy on validation, but fewer occluded vehicles found |
| V2 | Occlusion augmentation (parts of vehicles covered by background patches) | Cloudy: heavily occluded vehicles missed fell from 33.7% to **24.5%**. Lowest counting error of all models (**2.18**). But night AP dropped from 76.44 to 70.84 |
| V3 | Both | No improvement over V1 or V2 |

Validation selected V2, but it did not transfer at night: the 6 validation videos include only 2 night videos against 12 in the test set. The original condition-aware model therefore remains the final model. **Lesson:** augmentation itself must be condition-aware, and close variants need a larger validation design, such as cross-validation over training videos.

## Dataset

[UA-DETRAC](https://arxiv.org/abs/1511.04136v4): 100 videos (60 train, 40 test) from 24 locations in Beijing and Tianjin, 960×540 at 25 fps, 140,131 frames, about 1.27 million vehicle boxes labeled as car, bus, van or others, with a per-video condition label. Accessed through the [Kaggle copy](https://www.kaggle.com/datasets/bratjay/ua-detrac-orig).

- The benchmark train/test split is kept, with 6 training videos held out for validation (no video appears in two splits).
- Every 10th frame is used for training, since neighboring frames are near-duplicates.
- Ignored regions are grayed out, and boxes more than 50% truncated are removed, following the benchmark rules.

## Repository structure

```
├── README.md
├── requirements.txt
├── src/
│   ├── detrac_utils.py        # XML parsing, masking of ignored regions, YOLO label conversion
│   └── detrac_eval.py         # Benchmark scoring: prediction, IoU 0.7 matching, 11-point AP
├── data/
│   ├── video-meta.json        # Per-video condition, split and ignored regions
│   ├── val-video-ids.json     # The 6 validation videos (fixed seed)
│   └── detrac.yaml            # YOLO dataset config (car, bus, van, others)
├── notebooks/
│   ├── 01-data-preparation.ipynb
│   ├── 02-eda-initial.ipynb
│   ├── 03-baseline-training.ipynb
│   ├── 04-eda-by-condition.ipynb
│   └── 05-proposed-model.ipynb   # Proposed method, evaluation, ablation, 960-pixel tests
├── results/                   # CSV tables behind every number in this README
├── figures/                   # Charts and example detections
└── reports/                   # Proposal and progress reports
```

## Reproducing

1. Open the notebooks in **Google Colab** with a T4 GPU, in numbered order.
2. Notebook 01 downloads UA-DETRAC from Kaggle (needs a Kaggle API token) and builds the YOLO-format dataset.
3. Notebooks 03 and 05 train the baseline and the proposed model (about 2 to 5 GPU hours each) and save weights and predictions to Google Drive.
4. All scoring uses `src/detrac_eval.py`, so both models are evaluated with identical code.

## Tech stack

Python · PyTorch · Ultralytics YOLO26 · OpenCV · NumPy · pandas · SciPy · Matplotlib · Google Colab (T4 GPU)

## In progress

- Retraining both models at 960 pixels
- Gradio demo: upload a traffic image and get detections, counts by vehicle type, a density level (low, medium, high) and an automatic day/night label (brightness rule, 97.4% accurate on test frames)

## Limitations

- One training run per model, so run-to-run variation is not measured.
- The YOLOv3 comparison uses a reimplementation of the benchmark scoring, so it is a comparable protocol, not an identical one.
- Vans are still often classified as cars, and heavily occluded vehicles remain hard for both models.

## References

[1] L. Wen et al. UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking. *Computer Vision and Image Understanding*, 2020. [arXiv:1511.04136v4](https://arxiv.org/abs/1511.04136v4)

[2] L. Wang et al. Evolving Boxes for Fast Vehicle Detection. *IEEE ICME*, 2017. [arXiv:1702.00254](https://arxiv.org/abs/1702.00254)
