# Every Car Counts, Rain or Shine

**Condition-aware vehicle detection and traffic counting from roadside cameras**

Traffic cameras are a cheap way to count vehicles, but detection models fail most in rain, heavy traffic and darkness, which is exactly when accurate counts matter. I fine-tuned YOLO26 in a way that targets those hard conditions, compared it against an identically trained baseline on the UA-DETRAC benchmark, and deployed both models side by side in a public web app.

**[Try the live demo](https://capstone-project-xj3v87vlnvzvfoq53v5wj7.streamlit.app/)**

**Avasarala Lakshmi Vineesha** · M.S. Computational Data Science, UC Riverside · CS279 Capstone, Fall 2026

![AP by condition](figures/ap-by-condition.png)

---

## Highlights

- **Beat a modern YOLO26 baseline** in a controlled comparison where only the way of fine-tuning differs: **79.94 vs 78.90 AP** (all-point AP **81.97 vs 80.88**) on all 56,340 test frames.
- **Both models beat the published YOLOv3 result** of 76.17 AP from the UA-DETRAC benchmark paper.
- **Fewer missed small vehicles in every condition** (3 to 7 percentage points) and **more accurate counts** (off by 2.23 vehicles per frame instead of 2.51, and 3.86 instead of 4.55 in rain).
- **Checked for luck:** a bootstrap over the 40 test videos puts the gain between **+0.20 and +1.97 AP**, positive in 98% of resamples.
- **Stress-tested the result** with three targeted variants, scoring without masking, test-time augmentation and full-resolution retraining, all chosen on validation and scored once on test.
- **Reimplemented the benchmark's scoring** (IoU 0.7, 11-point and all-point AP, ignored regions, truncation rule) from the paper.
- **Deployed** both models in an interactive Streamlit app that shows exactly where they disagree and explains why.

## The problem

In UA-DETRAC, the baseline scores 89.41 AP on sunny video but only 70.13 AP in rain. My exploratory analysis showed why:

- **Rain is crowded, not dark.** Rainy test frames hold 14.84 vehicles on average and 40.68% of vehicles are at least partly hidden, yet they are as bright as sunny frames.
- **Night is dark,** about 30 gray levels below daytime, so vehicles are often just headlights.
- **The training data is unbalanced.** Rain is only 16% of training frames, 85% of vehicles are cars, and small vehicles make up 30% of rainy test vehicles but only 13% of rainy training vehicles.

**Goal:** a fine-tuning method that improves detection where standard fine-tuning is weakest, measured against a strong, identical baseline.

## Method: condition-aware fine-tuning

Both models start from the same COCO-pretrained **YOLO26 small** weights and use the same 7,433 training frames (every 10th frame of 54 training videos), 640-pixel images, batch size 16 and random seed. Only the fine-tuning differs.

| | Standard model (baseline) | Condition-aware model (mine) |
|---|---|---|
| **What it trains on** | Frames as they were recorded | Conditions rebalanced by repeating frames, and frames with vans or "others" shown twice as often. Nothing is removed (17,099 images) |
| **How images are changed** | Library defaults | Each extra copy is changed to match its weather: rain streaks and motion blur for rainy copies, darkening for sunny copies (extra night practice), either one for cloudy |
| **Small vehicles** | Zoom range 0.5 to 1.5 | Zoom range 0.3 to 1.7, so many more vehicles look small |
| **Training** | One stage | Stage 1 on the balanced set, then a short Stage 2 at one tenth of the learning rate on the weakest validation condition (night), mixed with other conditions so it does not forget them |
| **Model selection** | Best validation checkpoint | Stage chosen by benchmark AP on all 9,597 validation frames. The test set is never used for any choice |

The condition-aware model saw **fewer** training images in total (about 280,000) than the baseline (about 297,000), so its gain does not come from extra training.

## Results

Benchmark AP at IoU 0.7 on the full UA-DETRAC test set (40 videos, 56,340 frames):

| Condition | YOLOv3 [1] | YOLO26 baseline | **Condition-aware** | All-point AP: baseline → condition-aware |
|---|---|---|---|---|
| **Overall** | 76.17 | 78.90 | **79.94** | 80.88 → **81.97** |
| Sunny | 87.88 | 89.41 | **89.51** | 91.19 → 91.21 |
| Cloudy | 81.16 | 80.57 | **86.87** | 87.00 → **88.62** |
| Rainy | 65.04 | 70.13 | **70.81** | 73.50 → **75.08** |
| Night | 78.94 | 76.35 | **76.44** | 77.38 → 77.65 |

**Counting error** (vehicles per frame, lower is better):

| | Overall | Sunny | Cloudy | Rainy | Night |
|---|---|---|---|---|---|
| Baseline | 2.51 | 0.89 | 2.09 | 4.55 | 2.44 |
| **Condition-aware** | **2.23** | **0.74** | 2.07 | **3.86** | **2.18** |

**Small vehicles (under 50 pixels) missed:**

| | Sunny | Cloudy | Rainy | Night |
|---|---|---|---|---|
| Baseline | 30.2% | 33.7% | 61.6% | 65.9% |
| **Condition-aware** | **22.9%** | **30.9%** | **54.5%** | **59.6%** |

![Small vehicles missed](figures/small-vehicle-miss-rate.png)

### What the results show

- The gain is real but modest (about 1 AP), it holds across resampled test videos, and it is strongest in cloudy and rainy scenes.
- The clearest effect is on small vehicles, which matches the wider zoom-out range.
- 11-point AP can jump by up to 9 points when a model just crosses one recall level. The cloudy 11-point gain (+6.30) is mostly such a step, and all-point AP shows the true cloudy gain is about +1.6. Both metrics are reported throughout.
- Night barely improves and stays below YOLOv3, and vans are still often called cars by both models.

## Stress tests and extensions

Every extension was chosen on validation and scored once on test.

| Experiment | What I did | What happened |
|---|---|---|
| **Three targeted variants** | V1 raised the classification loss weight, V2 added occlusion augmentation, V3 did both. Selection rule fixed before training | Validation picked V2. It cut missed heavily hidden vehicles in cloudy scenes from 33.7% to **24.5%** and had the lowest counting error (**2.18**), but night AP fell by 5.6 points. The original model stays final |
| **Scoring without masking** | Ran both models on the original frames, with nothing grayed out | The condition-aware model still leads (margin 0.93 all-point AP instead of 1.64), so the masking is not what makes it win |
| **Test-time augmentation** | Averaged predictions over flipped and resized copies | No overall gain at three times the cost. Helped at night, hurt in rain |
| **Full resolution (960 px)** | Ran the 640-trained models on full-size frames, and retrained both at 960 | Running the condition-aware model trained at 640 on 960-pixel images gave the **best result of the project: 83.17 all-point AP** on the test subset. Retraining at 960 helped the baseline but not the condition-aware model |
| **Count smoothing** | Median of counts over a sliding window of frames | Lowered the error by only 0.01 to 0.03, so counting errors come from the same vehicles being missed frame after frame, not random noise |
| **Day/night detection** | One brightness threshold chosen on training frames | Labels 97.4% of test frames and all 40 test videos correctly. Used in the web app |

**Main lessons:** condition-aware training helps, but the augmentation itself must also suit each condition, and 6 validation videos (only 2 at night) are too few to choose reliably between close variants.

## Traffic questions from the labels

UA-DETRAC also answers some classic traffic questions directly from its annotations:

- **Most congested locations:** the five busiest camera views average 21 to 30 vehicles per frame, against a median of 7.6, and vehicles cover 27% to 44% of the image. All five are rainy or cloudy, the conditions where an accurate count is hardest to get.
- **Speed vs volume:** speed stays steady up to about 30 vehicles in the frame, then drops by about 20%, the usual free-flow then congestion pattern.
- **Not answerable here:** peak hours, busiest days, weekday vs weekend and next-hour forecasting, because clips last about a minute and have no timestamps. These are future work on continuous camera feeds.

## Live demo

**[capstone-project-xj3v87vlnvzvfoq53v5wj7.streamlit.app](https://capstone-project-xj3v87vlnvzvfoq53v5wj7.streamlit.app/)**

Pick one of four test frames (sunny, cloudy, rainy, night) or upload your own traffic image, and both models run on it.

- **Where they differ:** one image with white boxes for vehicles both models found, orange for vehicles only the condition-aware model found and gray for ones only the standard model found.
- **Swipe:** drag a slider across the image to wipe between the two models.
- **Side by side:** both results next to each other, with a panel explaining the disagreements in this image (for example, a car labeled as a van) and what the method improves and does not fix for that weather.
- Vehicle counts by type, a traffic density level (low, medium, high), a day/night label and the test-set results for the chosen condition.
- Optional full-resolution mode (960 pixels), the best setting found in the experiments.

The app also has Results, How It Works and About pages that explain the project for a non-technical visitor.

## Dataset

[UA-DETRAC](https://arxiv.org/abs/1511.04136v4): 100 videos (60 train, 40 test) from 24 locations in Beijing and Tianjin, 960×540 at 25 fps, 140,131 frames and about 1.27 million vehicle boxes labeled car, bus, van or others, with a condition label per video. Accessed through the [Kaggle copy](https://www.kaggle.com/datasets/bratjay/ua-detrac-orig).

- The benchmark train/test split is kept, with 6 training videos held out for validation, so no video appears in two splits.
- Every 10th frame is used for training, since neighboring frames are near-duplicates.
- Ignored regions are grayed out, and boxes more than 50% truncated or more than 50% inside an ignored region are removed, following the benchmark rules.

## Repository structure

```
├── README.md
├── app.py                     # Streamlit web app (Live Demo, Results, How It Works, About)
├── requirements.txt           # Python packages for the app
├── packages.txt               # System packages for Streamlit Community Cloud
├── .streamlit/config.toml     # App theme
├── models/
│   ├── baseline.pt            # Standard YOLO26 model
│   └── proposed.pt            # Condition-aware YOLO26 model
├── examples/                  # The four test frames used in the demo
├── src/
│   ├── detrac_utils.py        # XML parsing, masking of ignored regions, YOLO label conversion
│   └── detrac_eval.py         # Benchmark scoring: prediction, IoU 0.7 matching, 11-point and all-point AP
├── notebooks/                 # Data preparation, EDA, baseline, condition-aware model and all experiments
├── results/                   # CSV tables behind the numbers in this README
├── figures/                   # Charts and example detections
└── reports/                   # Proposal, progress reports and final report
```

## Running it yourself

**The web app** (CPU is enough):

```bash
pip install -r requirements.txt
streamlit run app.py
```

**The experiments:** open the notebooks in Google Colab with a T4 GPU, in order. The first notebook downloads UA-DETRAC from Kaggle (a Kaggle API token is needed) and builds the YOLO-format dataset. Training each model takes a few GPU hours, and all scoring uses `src/detrac_eval.py`, so both models are evaluated with identical code.

## Tech stack

Python · PyTorch · Ultralytics YOLO26 · OpenCV · NumPy · pandas · SciPy · Matplotlib · Altair · Streamlit · Google Colab (T4 GPU)

## Limitations and future work

- One training run per model, so run-to-run variation is not measured.
- The YOLOv3 comparison uses my reimplementation of the benchmark scoring, so it follows the same rules but not an identical training setup.
- Night, van classification and heavily hidden vehicles are not fixed by the method.
- **Next steps:** tracking vehicles across frames to measure flow in vehicles per minute and speed, video input in the web app, tuning the method for 960-pixel training, cross-validation for more reliable model selection, and running the detector on continuous feeds to forecast next-hour traffic.

## References

[1] L. Wen et al. UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking. *Computer Vision and Image Understanding*, 2020. [arXiv:1511.04136v4](https://arxiv.org/abs/1511.04136v4)

[2] L. Wang et al. Evolving Boxes for Fast Vehicle Detection. *IEEE ICME*, 2017. [arXiv:1702.00254](https://arxiv.org/abs/1702.00254)

[3] Ultralytics. Ultralytics YOLO (YOLO26). [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
