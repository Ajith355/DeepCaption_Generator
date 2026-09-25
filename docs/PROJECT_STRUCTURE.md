# Project Structure — DeepCaption

Overview of the DeepCaption repository structure and file purposes.

## Directory Tree

```
image_caption_generator/
├── backend/
│   ├── app.py              # FastAPI server + caption endpoints + polish()/apply_style()
│   └── requirements.txt    # Python dependencies (torch, transformers, fastapi, etc.)
├── frontend/
│   ├── index.html          # Landing page (single image upload)
│   ├── upload.html         # Batch upload + caption gallery page
│   └── style.css           # Shared design system (glassmorphism, responsive layout)
├── models/
│   └── DL_Project.pkl      # Pickled BLIP model (~855 MB) — NOT committed to git
├── docs/
│   ├── README.md           # Documentation hub
│   ├── METHODOLOGY.md      # ML approaches and techniques
│   ├── ARCHITECTURE.md     # System design and data flow
│   ├── API.md              # Endpoint specifications
│   ├── SETUP.md            # Installation and running guide
│   ├── PROJECT_STRUCTURE.md # This file
│   ├── LIMITATIONS.md      # Known constraints and caveats
│   └── REFERENCES.md       # Academic citations and resource links
├── .gitignore              # Excludes models/, __pycache__, etc.
├── LICENSE                 # MIT License
└── README.md               # Project overview and quick start
```

## Key Files

### `backend/app.py`
The core application containing:
- FastAPI server initialization
- Model loading at startup (`load_model()`)
- Caption generation endpoints (`/caption`, `/caption-batch`)
- Text post-processing (`polish()`)
- Style rewriting (`apply_style()`)
- Static file serving for frontend

### `backend/requirements.txt`
Dependencies:
```
fastapi
uvicorn
torch
transformers
Pillow
python-multipart
```

### `frontend/index.html`
Landing page with:
- Drag-and-drop single image upload
- Live preview
- Caption style selection
- Generate button
- Result display with copy-to-clipboard

### `frontend/upload.html`
Batch processing page with:
- Multiple image upload
- Style selection
- Generate Captions button
- Visual grid gallery of results
- Export options (JSON, CSV, Markdown, TXT)

### `frontend/style.css`
Shared design system featuring:
- Glassmorphism effects
- Responsive layout
- Animated background
- Consistent typography and spacing
- Dark/light mode considerations

### `models/DL_Project.pkl`
- Pickled `BlipForConditionalGeneration` model
- ~855 MB file size
- Generated once via `save_model.py` script
- Excluded from git by `.gitignore`

## File Responsibilities

| Component | Responsibility |
|-----------|----------------|
| **Backend** | Model inference, API endpoints, text processing |
| **Frontend** | User interface, image handling, display logic |
| **Model** | Vision-language understanding and generation |
| **Docs** | Comprehensive documentation for users and developers |