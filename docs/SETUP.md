# Setup & Installation — DeepCaption

Complete guide to installing and running DeepCaption.

## Prerequisites

- **Python 3.11+**
- **Git** (for cloning)
- **Internet connection** (first run only, to download BLIP processor)

## Installation Steps

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd image_caption_generator
```

### 2. Create and Activate Virtual Environment

```bash
# Create
python -m venv .venv

# Activate (Windows PowerShell)
.venv\Scripts\activate

# Activate (macOS / Linux)
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r backend/requirements.txt
```

> **Note:** On first run, the BLIP processor downloads `Salesforce/blip-image-captioning-base` (tokenizer/preprocessor). Subsequent runs work offline.

### 4. Obtain the Model

The model file `models/DL_Project.pkl` (~855 MB) is **not committed to git** (GitHub blocks files > 100 MB).

**Option A: Download and pickle the stock model**

```python
# save_model.py — run once
from transformers import BlipForConditionalGeneration
import pickle

model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
with open("models/DL_Project.pkl", "wb") as f:
    pickle.dump(model, f)
print("Saved models/DL_Project.pkl")
```

**Option B: Add your own pickled BLIP model** to `models/DL_Project.pkl`

### 5. Run the Server

```bash
python -m uvicorn backend.app:app --reload
```

Open **http://localhost:8000/upload.html** in your browser.

> **First request is slow** — the model takes several seconds to load at startup. GPU machines (CUDA) are much faster.

## Project Layout

```
image_caption_generator/
├── backend/
│   ├── app.py              # FastAPI server + caption endpoints
│   └── requirements.txt    # Python dependencies
├── frontend/
│   ├── index.html          # Landing page
│   ├── upload.html         # Batch upload + caption gallery
│   └── style.css           # Shared design system
├── models/
│   └── DL_Project.pkl      # Pickled BLIP model (NOT in git)
├── docs/                   # Documentation
├── .gitignore
├── LICENSE
└── README.md
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError` | Run `pip install -r backend/requirements.txt` |
| Model file not found | Ensure `models/DL_Project.pkl` exists (see step 4) |
| CUDA out of memory | Use CPU fallback (automatic) or reduce batch size |
| Port 8000 in use | Change with `--port 8001` |

## Development

- Frontend changes: edit `frontend/*.html` or `frontend/style.css` — live reload via `--reload`
- Backend changes: edit `backend/app.py` — auto-reload with `--reload`