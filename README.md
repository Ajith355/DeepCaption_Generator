<div align="center">

# 🖼️ DeepCaption

**Automatic Image Captioning with a BLIP Transformer Model**

Generate natural, complete-sentence descriptions of any image using a
[Bootstrap Language-Image Pre-training (BLIP)](https://huggingface.co/Salesforce/blip-image-captioning-base)
model, served through a FastAPI backend and a polished web frontend.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.16-FFD21E?logo=huggingface&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## 📌 Table of Contents

1. [About](#-about)
2. [Features](#-features)
3. [How It Works — User Flow](#-how-it-works--user-flow)
4. [Methodology — How the Model Works](#-methodology--how-the-model-works)
   - [From Images to Words](#from-images-to-words)
   - [Vision-Language Pre-training & Fine-tuning](#vision-language-pre-training--fine-tuning)
   - [Inference at Runtime](#inference-at-runtime)
   - [Post-processing for Natural Sentences](#post-processing-for-natural-sentences)
5. [System Architecture](#-system-architecture)
6. [Tech Stack](#-tech-stack)
7. [Project Structure](#-project-structure)
8. [Getting Started](#-getting-started)
9. [Obtaining the Model](#-obtaining-the-model)
10. [API Reference](#-api-reference)
11. [Limitations](#-limitations)
12. [Future Work](#-future-work)
13. [Citations & References](#-citations--references)
14. [License](#-license)

---

## 📝 About

**DeepCaption** is an end-to-end image captioning web application. A user uploads
(or drags-and-drops) an image, and within seconds the app writes a grammatically
correct, human-readable caption that appears directly on top of the image.

The intelligence comes from **BLIP** — a multimodal transformer pre-trained on
massive image + text pairs. Instead of running in the cloud, the model is loaded
**locally** from a pickled checkpoint, so inference is private and runs entirely
on your own machine (CPU or GPU).

## ✨ Features

- **Drag-and-drop image upload** with live preview (JPG / PNG / WebP).
- **Automatic caption generation** using a BLIP transformer model.
- **On-image caption overlay** — the caption is rendered over the bottom of the
  photo in an elegant, Times New Roman–styled caption bar.
- **One-click Copy button** to send the caption to the clipboard.
- **Post-processed, properly punctuated output** — sentences start with a capital
  letter and end with a period, with duplicate words and repeated phrases cleaned up.
- **GPU-aware inference** — automatically uses CUDA if available, otherwise falls
  back to CPU.
- **Polished, responsive UI** with an animated background, glassmorphism cards,
  and a shared design system across all pages.

## 🚶 How It Works — User Flow

| Step | What the user does | What the app does |
|------|--------------------|-------------------|
| 1 | Upload / drag an image | Shows a live preview on the card |
| 2 | Click **Generate Caption** | Runs the image through the BLIP model |
| 3 | Read the caption | Caption is polished and displayed on the image |
| 4 | Click **Copy** | Caption is copied to the clipboard |

---

## 🧠 Methodology — How the Model Works

This section explains the theory so the project can be presented and defended,
whether in a classroom report or a technical interview.

### From Images to Words

Image captioning is a **multimodal** task — the model must *understand* what is
visually present and then *describe* it in natural language. Modern systems solve
this with a combination of:

1. A **vision encoder** that converts the image into a sequence of visual
   feature vectors (patch features), just as a text model converts words into
   token embeddings.
2. A **language decoder** that autoregressively generates one word at a time,
   at each step attending to the visual features it has seen so far.

The two systems are joined by **cross-attention**: while the decoder predicts the
next word, it also "looks at" the image features, keeping the description grounded
in the actual picture instead of hallucinating.

### Vision-Language Pre-training & Fine-tuning

**BLIP (Bootstrapping Language-Image Pre-training)** is trained in two stages:

- **Pre-training.** The model is trained on hundreds of millions of `(image, text)`
  pairs sampled from the web. It learns three objectives simultaneously:
  - *Image-Text Contrastive Learning* — whether an image and a caption match,
  - *Image-Text Matching* — fine-grained alignment between the two modalities,
  - *Language Modeling* — writing a caption for an image.
  Because web captions are noisy, BLIP also introduces a *captioner + filter*
  mechanism (**CapFilter**) that generates synthetic captions and keeps only
  high-quality ones, bootstrapping better training data.
- **Fine-tuning.** The pre-trained backbone is then fine-tuned on curated
  captioning datasets so its captions are descriptive, accurate, and natural.

For this project we use the **`blip-base`** checkpoint
(`Salesforce/blip-image-captioning-base`), a compact variant well suited to
running locally.

### Inference at Runtime

At inference time (our `/caption` endpoint):

1. The uploaded image is opened and converted to RGB.
2. The **processor** resizes/normalizes it into the tensor inputs the model
   expects (`pixel_values`).
3. `model.generate()` runs **beam search** with `num_beams=4`:
   - it starts from a start-of-sequence token and, at every step, keeps the
     `top-k` partial captions that look most probable,
   - `no_repeat_ngram_size=3` forbids any 3-gram from repeating, which strongly
     reduces the classic "the the the…" / looping failure mode of sequence models.
4. The top beam is decoded from token ids back into words via the processor.

Because the model is loaded once at server startup and reused for every request,
the expensive one-time weight loading is not repeated per image.

### Post-processing for Natural Sentences

Raw transformer output is often lowercase and free of punctuation, and can still
stutter words. A small `polish()` function fixes this deterministically:

- collapses immediate duplicate words (`"a a dog"` → `"a dog"`),
- trims repeated trailing phrases (`"on a beach on a beach"` → `"on a beach"`),
- capitalizes the first letter, and
- ensures the caption ends with a terminal period (or keeps `!` / `?`).

Together with `no_repeat_ngram_size`, this produces clean, complete sentences
instead of raw token dumps.

---

## 🏗️ System Architecture

```
┌─────────────┐     POST /caption     ┌──────────────────────────────┐
│  Browser    │  ─────────────────►   │       FastAPI server          │
│  (frontend) │                       │  served on localhost:8000     │
│             │                       │  • serves static frontend     │
│ index.html  │                       │  • loads BLIP model once      │
│ upload.html │  ◄────── JSON ─────── │  • /caption → caption          │
└─────────────┘                       └──────────────────────────────┘
        ▲                                      │
        │  static files (style.css)            ▼
        └──────────────────────────  models/DL_Project.pkl (BLIP)
```

The FastAPI app **mounts the `frontend/` folder as static files**, so the page and
the API live on the same origin — no CORS configuration or separate server is
needed for development.

## 🛠️ Tech Stack

| Layer      | Technology |
|------------|------------|
| Backend    | Python · FastAPI · Uvicorn |
| ML         | PyTorch · Hugging Face Transformers |
| Model      | BLIP (`blip-image-captioning-base`) |
| Image      | Pillow · python-multipart |
| Frontend   | Vanilla HTML/CSS/JS (no build step) |

## 📁 Project Structure

```
image_caption_generator/
├── backend/
│   ├── app.py              # FastAPI server + /caption endpoint + polish()
│   └── requirements.txt    # Python dependencies
├── frontend/
│   ├── index.html          # Landing page
│   ├── upload.html         # Upload + caption page
│   └── style.css           # Shared design system
├── models/
│   └── DL_Project.pkl      # Pickled BLIP model (NOT committed — 855 MB)
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.11+**
- **Git** (for cloning)

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd image_caption_generator
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r backend/requirements.txt
```

> You may want an **internet connection** on first run so the BLIP processor can
> download `Salesforce/blip-image-captioning-base` (a small tokenizer/preprocessor).
> The caps can be generated offline thereafter.

### 4. Obtain the model

See **[Obtaining the Model](#-obtaining-the-model)** below — the 855 MB pickle is
deliberately **not** in the repository.

### 5. Run the server

```bash
python -m uvicorn backend.app:app --reload
```

Open **http://localhost:8000/upload.html** in your browser.

> **First request is slow.** The model takes several seconds to load at startup and
> each caption takes a short moment on CPU. GPU machines (CUDA) are much faster.

## 🎯 Obtaining the Model

`models/DL_Project.pkl` is a pickled `BlipForConditionalGeneration` (~855 MB) and
is **ignored by git** (see `.gitignore`), because GitHub blocks files over 100 MB.

To reproduce the project on a fresh machine, **either**:

- **Add your own copy** of the pickle to `models/DL_Project.pkl`, or
- **Download the stock model** and pickle it yourself:

```python
# save_model.py — run once
from transformers import BlipForConditionalGeneration
import pickle

model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
with open("models/DL_Project.pkl", "wb") as f:
    pickle.dump(model, f)
print("Saved models/DL_Project.pkl")
```

## 🔌 API Reference

### `POST /caption`

Uploads an image and returns a caption.

| Field | Type   | Required | Notes |
|-------|--------|----------|-------|
| `image` | file   | ✅        | Multipart file, any common image format |

**Request:**

```bash
curl -X POST http://localhost:8000/caption -F "image=@photo.jpg"
```

**Response (200 OK):**

```json
{
  "caption": "A red car parked on a quiet suburban street."
}
```

## ⚠️ Limitations

- Model output quality depends on the uploaded image; very abstract or noisy images
  may produce generic or repetitive captions despite the post-processing.
- The BLIP **base** model is a compact checkpoint — larger variants
  (`large`, `blip2`) are more accurate but heavier.
- CPU-only inference is functional but slower than GPU.
- Run locally — no public hosting/authentication is configured.

## 🚧 Future Work

- Switch to BLIP-2 or a large vision-language model for richer captions.
- Add **generation options** (caption length, temperature, novelty).
- Batch/upload multiple images at once.
- Multilingual captions.
- REST hardening: file-type validation, size limits, and request rate limiting.

## 📚 Citations & References

- **BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation** — Li, Donghao *et al.*, 2022. [arXiv:2201.12086](https://arxiv.org/abs/2201.12086)
- **Hugging Face** — `Salesforce/blip-image-captioning-base` model card: https://huggingface.co/Salesforce/blip-image-captioning-base
- **FastAPI** documentation: https://fastapi.tiangolo.com
- **PyTorch** documentation: https://pytorch.org/docs

## 📄 License

This project is released under the [MIT License](LICENSE).