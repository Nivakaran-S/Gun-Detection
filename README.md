# 🔫 Gun Detection for CCTV Surveillance

**An end-to-end deep learning system that detects firearms in real-time video feeds, built to give security operators a critical head start during an active-threat incident.**

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/PyTorch-2.13-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/torchvision-0.28-EE4C2C?logo=pytorch&logoColor=white" alt="torchvision">
  <img src="https://img.shields.io/badge/FastAPI-0.141-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/DVC-3.67-13ADC7?logo=dvc&logoColor=white" alt="DVC">
  <img src="https://img.shields.io/badge/TensorBoard-2.21-FF6F00?logo=tensorflow&logoColor=white" alt="TensorBoard">
  <img src="https://img.shields.io/badge/Model-Faster%20R--CNN%20ResNet50--FPN-blueviolet" alt="Faster R-CNN">
</p>

---

## 🎯 The Problem

A typical security agency monitors **dozens to hundreds of CCTV feeds with a handful of operators**. Human attention degrades sharply under this load — research on control-room vigilance consistently shows that operator detection rates fall off within the first 20–40 minutes of monitoring. When a firearm appears on a feed, the window between *visibility* and *first shot* is often measured in **seconds**.

In practice, this means CCTV footage is overwhelmingly used **forensically** — to reconstruct what happened after the fact — rather than **preventively**, to interrupt it.

This project attacks that gap directly. It trains an object-detection model to recognise firearms in a frame and exposes it behind a REST API that any camera-management system can call. The intended operational value:

| Capability | Operational impact |
|---|---|
| 🚨 **Automated threat flagging** | Surfaces the one feed that matters out of hundreds, instead of relying on an operator to be looking at the right monitor |
| ⏱️ **Seconds-level lead time** | Earlier lockdown, earlier law-enforcement dispatch, earlier evacuation |
| 👁️ **Fatigue-immune monitoring** | Consistent detection at hour 8 of a shift, not just hour 1 |
| 📍 **Localisation, not just classification** | Bounding boxes tell responders *where* in the frame the threat is |
| 🏫 **Deployable at scale** | Schools, transit hubs, retail, corporate campuses, government buildings |

> **Scope & intent.** This is a defensive security tool intended for authorised surveillance deployments. It is a decision-support system: it is designed to direct a human operator's attention, **not** to make autonomous decisions or trigger automated responses. Any real deployment must keep a human in the loop and comply with local surveillance, privacy, and data-protection law.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Kaggle Dataset<br/>guns-object-detection] -->|kagglehub| B[Data Ingestion]
    B --> C[(artifacts/raw<br/>Images + Labels)]
    C --> D[GunDataset<br/>torch Dataset]
    D --> E[Faster R-CNN<br/>ResNet50-FPN]
    E --> F[Training Loop<br/>Adam + backprop]
    F --> G[(fasterrcnn.pth<br/>checkpoint)]
    F -.->|scalars| H[TensorBoard]
    G --> I[FastAPI Service]
    I --> J[POST /predict/<br/>annotated image]

    style B fill:#13ADC7,color:#fff
    style F fill:#EE4C2C,color:#fff
    style I fill:#009688,color:#fff
```

The entire path from **raw dataset → trained checkpoint** is expressed as a **DVC DAG**, so the whole thing reproduces from a single command and every stage is cache-aware.

---

## 🛠️ Tech Stack

### Deep Learning & Computer Vision
| Technology | Role |
|---|---|
| **PyTorch 2.13** | Core training framework — autograd, optimisation, checkpointing |
| **torchvision 0.28** | Faster R-CNN ResNet50-FPN architecture and COCO pretrained weights |
| **Faster R-CNN (ResNet50-FPN)** | Two-stage detector: RPN proposes regions, ROI head classifies + refines boxes |
| **Transfer Learning** | COCO-pretrained backbone retained; `FastRCNNPredictor` head swapped for 2 classes (background + gun) |
| **OpenCV (headless)** | Image decoding and BGR→RGB colour-space conversion |
| **Pillow** | Image I/O and bounding-box rendering in the serving layer |
| **NumPy** | Array manipulation and normalisation |

### MLOps & Engineering
| Technology | Role |
|---|---|
| **DVC 3.67** | Pipeline orchestration + data/model versioning — the `data_ingestion → model_training` DAG |
| **TensorBoard 2.21** | Live training telemetry (per-iteration loss scalars) |
| **KaggleHub** | Programmatic, reproducible dataset acquisition |
| **uv** | Fast dependency resolution with a fully pinned `uv.lock` |
| **setuptools** | Package configuration via `find_packages()` |
| **Git** | Source control, with DVC handling large binaries |

### Serving
| Technology | Role |
|---|---|
| **FastAPI** | Async REST API with automatic OpenAPI/Swagger docs |
| **Uvicorn** | ASGI server |
| **StreamingResponse** | Returns annotated PNGs without intermediate disk writes |

### Software Engineering Practices
- **Modular component architecture** — ingestion, preprocessing, architecture, and training are independently testable units
- **Custom exception hierarchy** — `GunDetectionException` captures filename and line number for every failure
- **Centralised structured logging** — timestamped, per-run log files
- **Externalised configuration** — dataset and path config lives outside application code
- **Reproducible environments** — pinned lockfile + `.python-version`

---

## 📊 Dataset

[**Guns Object Detection**](https://www.kaggle.com/datasets/issaisasank/guns-object-detection) — 333 annotated images sourced via `kagglehub`.

Labels use a compact plain-text format — first line is the object count, then one line per bounding box:

```
2
143 45 210 130
310 88 402 165
```
*(`x_min y_min x_max y_max`, absolute pixel coordinates)*

The `GunDataset` class converts these into torchvision-native targets — `boxes`, `labels`, `area`, `image_id` — normalises pixels to `[0,1]`, and permutes to channels-first `CHW` layout.

---

## 🚀 Quickstart

### 1. Install

```bash
git clone <repository-url>
cd Gun-Model

# with uv (recommended — respects the lockfile)
uv sync

# or with pip
pip install -e .
```

### 2. Reproduce the full pipeline

```bash
dvc repro
```

One command runs dataset acquisition and training, and materialises the checkpoint. DVC skips any stage whose dependencies are unchanged.

To run a single stage:

```bash
dvc repro data_ingestion
dvc repro model_training
```

### 3. Inspect training

```bash
tensorboard --logdir tensorboard_logs/
```

### 4. Serve the API

```bash
uvicorn app:app --reload
```

Interactive Swagger docs: **http://127.0.0.1:8000/docs**

---

## 🔌 API Reference

### `GET /`
Health check.

```json
{ "message": "Welcome to the Guns Object Detection API" }
```

### `POST /predict/`
Accepts a `multipart/form-data` image upload, returns the same image as a PNG with detections drawn as red bounding boxes. Detections below a **0.7 confidence threshold** are suppressed to control false positives — a deliberate choice for a security context, where alert fatigue destroys operator trust faster than a missed low-confidence frame.

```bash
curl -X POST "http://127.0.0.1:8000/predict/" \
  -F "file=@surveillance_frame.jpg" \
  --output detected.png
```

---

## 📁 Project Structure

```
Gun-Model/
├── config/
│   └── data_ingestion_config.py    # Dataset identifiers and target paths
├── src/
│   ├── components/
│   │   ├── data_ingestion.py       # KaggleHub download → artifacts/raw
│   │   ├── data_preprocessing.py   # GunDataset: label parsing → tensors
│   │   ├── model_architecture.py   # FasterRCNNModel: backbone + custom head
│   │   └── model_training.py       # ModelTraining: split, loop, checkpoint
│   ├── exception/
│   │   └── custom_exception.py     # GunDetectionException
│   ├── logging/
│   │   └── logger.py               # Centralised logging config
│   └── utils/
├── notebooks/
│   └── Experiments_Guns.ipynb      # Exploratory analysis and prototyping
├── artifacts/                      # DVC-tracked (raw data + checkpoints)
├── app.py                          # FastAPI inference service
├── dvc.yaml                        # Pipeline DAG definition
├── dvc.lock                        # Resolved stage hashes
└── pyproject.toml
```

---

## 🧠 Technical Highlights

**Transfer learning done correctly.** Rather than training a detector from scratch on 333 images — which would badly overfit — the COCO-pretrained ResNet50-FPN backbone is retained for its general visual features, and only the `FastRCNNPredictor` classification head is replaced to target 2 classes. This is what makes a dataset this size viable at all.

**Variable-resolution batching.** Surveillance frames are not uniformly sized. A custom `collate_fn` passes lists of tensors rather than forcing a stacked batch, letting torchvision's `GeneralizedRCNNTransform` handle per-image resizing and normalisation internally.

**Reproducible, cache-aware pipeline.** DVC tracks content hashes of code *and* data. Change `data_preprocessing.py` and only the affected downstream stage re-runs — no wasted compute, no stale artifacts, and any teammate can reproduce the exact checkpoint.

**Device-agnostic execution.** Training and serving both resolve CUDA/CPU at runtime, so the same code runs on a laptop and on a GPU node without modification.

**Diagnosable failures.** Every component wraps its logic in `GunDetectionException`, which reports the exact file and line of origin — a meaningful advantage when debugging a long-running training job from a log file.

---

## 🗺️ Roadmap

Current state and the honest gaps, in priority order:

- [ ] **Wire the fine-tuned checkpoint into the API** — `app.py` currently instantiates base COCO weights rather than loading `artifacts/models/fasterrcnn.pth`, so the served model is not yet the gun detector. This is the highest-priority next step.
- [ ] **Evaluation metrics** — add mAP@0.5 / mAP@0.5:0.95 and a precision-recall curve. No accuracy claims are made in this README because none have been measured yet.
- [ ] **Real validation loss** — the validation pass currently runs under `model.eval()`, which returns detections rather than a loss dict.
- [ ] **Data augmentation** — horizontal flips, colour jitter, and random crops to extend an inherently small dataset.
- [ ] **Extended training schedule** — the pipeline is currently configured for a single epoch; the loop and checkpointing support far longer runs.
- [ ] **Video stream ingestion** — frame-sampled RTSP support for live CCTV rather than single-image upload.
- [ ] **Containerisation & CI** — Dockerfile plus an automated test and training workflow.
- [ ] **Alerting integration** — webhook / SMS / dashboard notification on a confirmed detection.

---

## 🙏 Acknowledgements

- Dataset: [Guns Object Detection](https://www.kaggle.com/datasets/issaisasank/guns-object-detection) by Sasank Yadati
- Architecture: Ren et al., *[Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks](https://arxiv.org/abs/1506.01497)* (2015)
- Pretrained weights: torchvision COCO model zoo

---

## 👤 Author

**Nivakaran S.**

---

<sub>Built for authorised defensive security applications. Deployments must comply with applicable surveillance and privacy regulations, and must retain human oversight of any consequential decision.</sub>
