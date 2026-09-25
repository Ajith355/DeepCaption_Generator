# System Architecture — DeepCaption

This document describes the overall system design, component interactions, and data flow.

## High-Level Overview

```
┌─────────────┐   POST /caption-batch   ┌──────────────────────────────┐
│  Browser    │  ─────────────────────► │       FastAPI server          │
│  (frontend) │  POST /caption          │  served on localhost:8000     │
│             │  ─────────────────────► │  • serves static frontend     │
│ index.html  │                         │  • loads BLIP model once      │
│ upload.html │  ◄────── JSON ───────── │  • /caption → caption          │
└─────────────┘                         │  • /caption-batch → captions   │
        ▲                               │    + styles                   │
        │  static files (style.css)     └──────────────────────────────┘
        └──────────────────────────────  models/DL_Project.pkl (BLIP)
```

## Components

### Frontend (Browser)
- **index.html** — Landing page with drag-and-drop upload
- **upload.html** — Batch upload + caption gallery page
- **style.css** — Shared design system (glassmorphism, responsive layout)
- Vanilla HTML/CSS/JS — no build step, no framework

### Backend (FastAPI Server)
- **app.py** — FastAPI application with caption endpoints
- Serves static frontend files directly (same origin, no CORS needed)
- Loads BLIP model once at startup, reuses for all requests

### ML Model
- **BLIP (blip-image-captioning-base)** — Salesforce checkpoint
- Loaded from `models/DL_Project.pkl` (pickled, ~855 MB)
- GPU-aware: uses CUDA if available, otherwise CPU

## Data Flow

### Single Caption (`POST /caption`)
1. Client uploads image (multipart form)
2. Server reads image, converts to RGB PIL Image
3. Processor creates `pixel_values` tensor
4. Model generates caption via beam search (4 beams, max 40 tokens)
5. `polish()` cleans up output (duplicate words, capitalization, punctuation)
6. Returns JSON: `{"caption": "..."}`

### Batch Caption (`POST /caption-batch`)
1. Client uploads one or more images
2. Server processes each image through the same pipeline
3. Optional `style` parameter applies text rewriting
4. Returns JSON with `results[]` containing filename, caption, and styled caption

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Model loaded once at startup | Avoids reloading weights per request |
| Same origin for frontend + API | No CORS configuration needed |
| Pickled model file | Fast loading, no internet required after setup |
| Deterministic style rewriting | Fast string manipulation, no additional model calls |
| Beam search with 4 beams | Balances quality vs. speed |