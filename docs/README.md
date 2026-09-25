# DeepCaption Documentation Hub

Complete documentation for DeepCaption — an automatic image captioning web application powered by BLIP (Bootstrap Language-Image Pre-training).

## Table of Contents

1. [Overview](#overview)
2. [Methodologies](./METHODOLOGY.md)
3. [System Architecture](./ARCHITECTURE.md)
4. [API Reference](./API.md)
5. [Setup & Installation](./SETUP.md)
6. [Project Structure](./PROJECT_STRUCTURE.md)
7. [Limitations & Future Work](./LIMITATIONS.md)
8. [Citations & References](./REFERENCES.md)

---

## Overview

DeepCaption is an end-to-end image captioning application that generates natural, grammatically correct descriptions of images using a BLIP transformer model. The system features:

- **Drag-and-drop image upload** with live preview
- **Automatic caption generation** using BLIP model
- **On-image caption overlay** with frosted caption bar
- **6 caption styles**: Neutral, Formal, Casual, Poetic, Alt-text, Social Media
- **Batch gallery mode** for multiple images
- **Export** as JSON, CSV, Markdown, or TXT
- **GPU-aware inference** with CPU fallback

## Quick Start

```bash
# Clone the repository
git clone <your-repo-url>
cd image_caption_generator

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# Install dependencies
pip install -r backend/requirements.txt

# Run the server
python -m uvicorn backend.app:app --reload

# Open http://localhost:8000/upload.html
```

## Key Features

| Feature | Description |
|---------|-------------|
| Real-time captioning | BLIP model generates captions in seconds |
| Style rewriting | 6 styles applied via text transformation (no re-inference) |
| Batch processing | Multiple images processed simultaneously |
| Export formats | JSON, CSV, Markdown, TXT |
| GPU support | Automatic CUDA detection with CPU fallback |
| Local inference | Model runs entirely on your machine for privacy |