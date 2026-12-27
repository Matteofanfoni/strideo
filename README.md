---
title: Strideo
emoji: 🏃
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Strideo

Running gait analysis from one smartphone video. An end-to-end ML system:
pose estimation, a neural network trained and evaluated on a dataset I
collected and hand-annotated, a rules-based contact detector, and a deployed
web app. This repository holds the app and the inference path for the trained
model.

Built by **Matteo Fanfoni** · [GitHub profile](https://github.com/Matteofanfoni)

**[Live demo → strideo.org](https://strideo.org)** · hosted on [Hugging Face Spaces](https://huggingface.co/spaces/fanfonim/strideo)

**Research paper:** [Measuring against a coarser instrument](docs/research/strideo_methodology_paper.md)
([PDF](docs/research/strideo_methodology_paper.pdf)), on what hand annotation of
60 fps video can and cannot certify. A preprint, not peer-reviewed.

![Walkthrough of the live app: a side-on 800 m clip is uploaded with the runner's height, StrideoNet's metrics appear, then the player steps through each foot contact on the video, followed by the comparison of both estimators and the elite reference bands](docs/assets/strideo_walkthrough.gif)

*One 800 m clip, start to finish on the live app (waiting for upload and analysis sped up). [Watch it as video](docs/assets/strideo_walkthrough.mp4).*

## At a glance

| | |
|---|---|
| **Input** | A side-on 4K 60 fps phone clip of a runner |
| **Output** | Cadence, ground contact time, stride length, vertical oscillation, duty factor |
| **Model** | StrideoNet, a FiLM pace-conditioned 2D CNN (~277K parameters) over pose landmarks, trained in PyTorch, served as ONNX on CPU |
| **Data** | 45 clips, 5 runners, at real 800 m, 1500 m and threshold paces; every clip hand-annotated frame by frame for each foot contact |
| **Headline result** | An honest held-out evaluation, and what it shows. Ground contact time: **7.57 ms** mean absolute error under leave-one-runner-out cross-validation, against a pre-registered ≤ 10 ms target. That matches a baseline that never watches the video (each clip predicted as the training runners' average for its pace: 7.67 ms), so on five runners it does not yet show the network reading contact time from video. The reference is hand annotation of the same 60 fps video, so it resolves to one frame (16.7 ms): the figures are about a clip's average, not single footstrikes |
| **Stack** | Python, PyTorch, ONNX Runtime, MediaPipe, RTMPose (rtmlib), OpenCV, SciPy, Streamlit, Docker, Hugging Face Spaces, Modal (GPU) |

## Architecture

![Architecture: phone video is converted to a constant 60 fps; BlazePose landmarks feed StrideoNet, a pace-conditioned FiLM CNN on CPU, for the default result; RTMPose-x on a cloud GPU feeds the deterministic contact engine alongside; both reach the results page and PDF report](docs/assets/architecture.svg)

**What I built, and what I used.** The pose models are pretrained and used as
they are: [MediaPipe BlazePose](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
and RTMPose-x. Everything after them is Strideo's own: the data collection and
annotation protocol, the StrideoNet architecture, its training and
cross-validation, the contact-detection engine, the evaluation, and the app
and its deployment.

## How it works

1. **Constant-rate conversion.** Variable-frame-rate phone footage is rewritten
   to a constant 60 fps, so every timing measurement shares one clock.
2. **Pose estimation.** BlazePose tracks 33 body landmarks per frame, and
   real-world scale is calibrated from the runner's own height.
3. **StrideoNet.** The landmarks are centred on the hip and scaled by torso
   length, then read by a 2D CNN whose intermediate features are modulated by
   the runner's pace through FiLM (a learned scale and shift per channel). It
   predicts cadence, ground contact time and vertical oscillation directly,
   without detecting individual footstrikes and without a second pose model.
   Stride length follows from the predicted cadence and the measured speed.
   It produces the app's default result and runs on an ordinary CPU.
4. **Deterministic kinematics engine** (runs alongside). RTMPose-x, a second
   and heavier pose model, supplies hip and ankle landmarks on a rented GPU, and a rules-based
   engine detects initial contact and toe-off for each footstrike from leg
   compression, the vertical hip-to-ankle distance. That signal cancels the
   camera's own movement, because a moving camera shifts hip and ankle
   together. It also classifies forefoot against heel strike, and is reported
   next to StrideoNet's estimate rather than replacing it.

## How it was evaluated

Strideo was checked against a purpose-collected dataset of 45 clips, 5 runners
and one session, in a balanced 5 x 3 x 3 design of runner by pace by repeat, at
genuine race paces (800 m, 1500 m and threshold) rather than treadmill or
jogging footage. Every clip was hand-annotated in [Kinovea](https://www.kinovea.org/)
for initial contact and toe-off on each foot. The annotation is never an input
when a clip is analysed: it is StrideoNet's training label and the reference
the engine's constants were tuned against. Camera geometry was fixed and
surveyed: 12.5 m from the running line, with a per-session pixel scale.

Ground contact time is the one metric with a pre-registered target, ≤ 10 ms mean
absolute error:

| Estimator | GCT mean absolute error | How it was measured |
|---|---|---|
| StrideoNet (default) | 7.57 ms | Leave-one-runner-out cross-validation. No fold's model ever saw its test runner. |
| Deterministic engine | 3.99 ± 3.60 ms | The same 45 clips, against the same annotation. |
| Pace-only baseline, no video | 7.67 ms | Each clip predicted as the training runners' average contact time for its pace. |
| Single average, no video | 9.79 ms | Each clip predicted as the training runners' overall average. |

Both estimators clear the target, but so does a single average that ignores
the video: the five runners' contact times differ little, so on this cohort
the target does not separate a good estimator from a constant. What the
figures do support:

- StrideoNet's 7.57 ms matches the pace-only baseline. Its evaluation is
  clean (held out by runner, checked for leakage), but with five runners it
  does not yet show the network extracting contact time from video. A larger
  cohort is the test.

- Every constant producing the engine's lead was fitted on this same cohort.
  Remove its contact filter alone and the two methods come back to a tie.
- The engine's figure is flattered by roughly 0.19 ms. 18 of the 45 clips are
  scored on fewer contacts than they contain, and the contacts that go missing
  are the hard ones.
- StrideoNet's figure is held out runner by runner. The engine's is not.
- Both are measured against hand annotation of the same 60 fps video, which
  resolves to one frame (16.7 ms). They show how well a clip's average agrees,
  not the timing of a single footstrike.

The figures in this paragraph are the deterministic engine's. StrideoNet's
cadence, stride length and vertical oscillation carry no accuracy claim yet,
and neither does duty factor for either method.

**Cadence** comes out clean: a scored-set residual of +0.1%, with all 45 clips
inside ±2%. That is the set matched to the annotation. The raw average the
engine reports without any annotation is +0.2%, with every clip inside ±5%.
**Stride length** shows no significant bias across the cohort (about 0.5% low,
not significant with 5 runners), but single clips can be off by up to about 6%,
so it is not a per-clip accuracy claim. **Vertical oscillation** is the
least settled of the four. Its displayed value carries a correction fitted to
the annotation, and much of the error left over is the annotation's own
cycle-to-cycle spread rather than the estimator's, so no tolerance is claimed
for it yet.

**Scope.** This is a feasibility demonstration on 5 runners, at one venue, one
camera geometry and one frame rate, not a full external validation. It does not
support an accuracy claim for a different runner, venue, geometry or frame rate,
and nothing here is intended for clinical or diagnostic use. More runners is the
clearest lever on all of it, and a second collection round is planned.

![Strideo results page](docs/assets/screenshots/screenshot_results.png)

## Elite reference bands

The app compares each result against elite reference bands drawn from the
published literature, built at the speed you actually ran (between 12 and
28 km/h; outside that range, across the declared pace tier), and exports a PDF
report. The bands are sex specific, and they follow the measured speed rather
than a nominal pace because every one of these metrics moves with speed. At
26 km/h, the low end of elite men's 800 m pace and faster than elite women's,
with the oscillation bands for a 180 cm man and a 170 cm woman:

| Metric | Unit | Elite male | Elite female |
|---|---|---|---|
| Cadence | steps/min | 182.6 – 218.6 | 198.7 – 234.7 |
| Ground contact time | ms | 133.8 – 181.8 | 118.0 – 166.0 |
| Stride length | m | 4.00 – 4.64 | 3.57 – 4.21 |
| Vertical oscillation | cm | 3.96 – 9.72 \* | 3.14 – 8.58 \* |
| Duty factor | | 0.243 – 0.283 | 0.243 – 0.283 |

\* Extrapolated rather than measured. No whole-cycle vertical oscillation
measurement exists above 22 km/h in any published population, so the 800 m and
1500 m oscillation bands are modelled, and the app labels them as such.

Each band spans two standard deviations either side of a modelled centre,
using the spread between elite athletes, so the bands are wide on purpose.
They are modelled estimates drawn from 16 primary sources, chiefly Hanley,
Merlino & Bissas (2022), Hanley et al. (2023), Burns et al. (2021) and Preece,
Bramah & Mason (2019), cited with links in the app beside the comparison. They
are not Strideo measurements, and they are for orientation, not targets or a
diagnosis. The 800 m tier is the weakest evidence behind them:
none of the 16 sources measured a cohort of elite men at 800 m race pace, and
two of them are not peer-reviewed. Strideo targets middle-distance runners
because 800 m and 1500 m form changes with effort: cadence, contact time and
stride length all shift as a runner moves from threshold toward race pace.

## Getting started

### Requirements

- Python 3.11
- `ffmpeg` on your PATH, for video decoding
- Internet access on first run, to fetch the pose model weights

### Install

```bash
git clone https://github.com/Matteofanfoni/strideo.git
cd strideo
pip install -r requirements-app.txt
```

No GPU is required: the app runs on CPU. `requirements-app.txt` pins
GPU-capable packages (`onnxruntime-gpu` and CUDA libraries) that fall back to
CPU when no GPU is present. It is run on Linux (the Space's Docker image) and
Windows; `onnxruntime-gpu` publishes no macOS build, so on a Mac replace it
with `onnxruntime`.

### Model weights

The trained StrideoNet model ships with the repo at `models/strideo_final.onnx`,
so the default analysis path works on a fresh clone.

MediaPipe's **Pose Landmarker Heavy** model is too large to commit; the app
downloads it to `models/pose_landmarker_heavy.task` on first run. Offline,
download it by hand from the
[MediaPipe Models page](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
and place it there. RTMPose-x weights, used only by the kinematics engine, are
also fetched automatically on first run.

### Run

```bash
streamlit run app/app.py
```

Then open [http://localhost:8501](http://localhost:8501), go to **Upload**, and
drop in a 4K 60 fps clip. Pace is entered by hand in the current version.

## Recording guide

For best results:

- **Camera:** iPhone 4K 60 fps, landscape orientation
- **Position:** tripod or stable mount, side-on to the runner, about 12.5 m from
  the running line (the distance the accuracy figures were measured at), at
  roughly hip height
- **Framing:** keep the whole body in frame across the capture zone
- **Clothing:** fitted top and shorts, so the landmarks track cleanly
- **Pace:** steady-state effort, and note the target pace before recording

The app's **Recording Guide** page has the full checklist and a plan view of the
setup.

## Repository layout

```
strideo/
├── app/
│   ├── app.py                  # Streamlit entry point and Home page
│   ├── pipeline_runner.py      # Drives a clip through the pipeline
│   ├── preload.py              # Warms the models at startup
│   ├── pages/
│   │   ├── upload.py           # Clip upload, runner and pace entry
│   │   ├── results.py          # Metrics, elite comparison, PDF export
│   │   ├── recording_guide.py  # Recording protocol
│   │   └── ...                 # Privacy, terms and cookie policy pages
│   ├── ui/                     # Shared components, styles, header and footer
│   ├── utils/                  # Elite reference ranges, session files, analytics consent
│   └── assets/                 # Logo, favicon, legal text, figures
├── src/
│   ├── preprocessing/          # Frame-rate conversion, pose estimation, contact detection
│   ├── inference/              # StrideoNet ONNX runtime path
│   └── utils/                  # Metrics, pace and quality helpers
├── models/
│   └── strideo_final.onnx      # Trained StrideoNet, ~1.1 MB
├── Dockerfile                  # Image used by the Hugging Face Space
├── docker-entrypoint.sh        # Container start-up
├── requirements-app.txt        # App dependencies (GPU-capable, fall back to CPU)
├── packages.txt                # System packages for Hugging Face Spaces
├── pyproject.toml              # Tool configuration
└── run_app.sh                  # Convenience launch script
```

## Privacy

Run locally, video never leaves your machine. On the live demo, an upload is
processed on the Hugging Face Space's server, and the video stream alone (no
audio or embedded metadata) is also sent to a Modal GPU for the RTMPose pass.
Uploads are deleted from the server within an hour of your last activity;
Modal keeps the copy it receives for up to 7 days, then deletes it. Page usage is
recorded with Microsoft Clarity only if you choose "Allow", and the uploaded
video is never recorded. No account or login is required.

Full details: [Privacy Policy](https://fanfonim-strideo.hf.space/privacy_policy) ·
[Terms of Service](https://fanfonim-strideo.hf.space/terms_of_service) ·
[Cookie Policy](https://fanfonim-strideo.hf.space/cookie_policy)

**Not medical advice.** Strideo is a research preview, not validated for
coaching decisions. Results should be interpreted alongside qualified coaching
or sports science support.

## License

[MIT](LICENSE), free to use, modify and distribute.
