import pickle
import re
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "DL_Project.pkl"
FRONTEND_DIR = ROOT / "frontend"

try:
    import torch
    from PIL import Image
    from transformers import BlipProcessor
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "Missing dependencies. Install them with:\n    pip install -r backend/requirements.txt"
    ) from e

app = FastAPI(title="DeepCaption")


def load_model(path: Path):
    with open(path, "rb") as f:
        obj = pickle.load(f)

    if isinstance(obj, (tuple, list)):
        model, stored_processor = obj
    else:
        model, stored_processor = obj, None

    model.eval()
    return model, stored_processor


def get_processor(stored_processor):
    if stored_processor is not None:
        return stored_processor
    return BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")


def polish(caption: str) -> str:
    """Make a raw model caption read like a sentence."""
    ws = caption.split()

    # Collapse immediate duplicate words: "a a dog" -> "a dog"
    res = []
    for w in ws:
        if not res or res[-1].lower() != w.lower():
            res.append(w)

    # Strip repeated suffix phrases: "... on a beach on a beach" -> "... on a beach"
    changed = True
    while changed and len(res) > 2:
        changed = False
        for n in range(1, len(res) // 2 + 1):
            if res[-n:] == res[-2 * n:-n]:
                del res[-n:]
                changed = True
                break

    s = " ".join(res).strip()
    s = re.sub(r"\s+", " ", s)
    if s:
        s = s[0].upper() + s[1:]
    if s and s[-1] not in ".!?":
        s += "."
    return s


def apply_style(caption: str, style: str) -> str:
    """Rewrite the caption in a specific style without re-running the model."""
    styles = {
        "neutral": lambda c: c,
        "poetic": lambda c: "* " + c + " *",
        "alt-text": lambda c: f"Image description: {c.lower()}",
        "social": lambda c: f"{c} #AI #Caption #DeepCaption",
    }
    return styles.get(style, styles["neutral"])(caption)


print("Loading BLIP model...")
_model, _stored_processor = load_model(MODEL_PATH)
_processor = get_processor(_stored_processor)
_device = "cuda" if torch.cuda.is_available() else "cpu"
_model.to(_device)
print(f"Model ready on {_device}.")


@app.post("/caption")
async def caption(image: UploadFile = File(...)):
    data = await image.read()
    pil = Image.open(__import__("io").BytesIO(data)).convert("RGB")

    inputs = _processor(images=pil, return_tensors="pt")
    inputs = {k: v.to(_device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = _model.generate(
            **inputs,
            max_new_tokens=40,
            num_beams=4,
            no_repeat_ngram_size=3,
        )

    raw = _processor.decode(outputs[0], skip_special_tokens=True).strip()
    return {"caption": polish(raw)}


@app.post("/caption-batch")
async def caption_batch(images: list[UploadFile] = File(...), style: str = Form("neutral")):
    results = []
    for img in images:
        data = await img.read()
        pil = Image.open(__import__("io").BytesIO(data)).convert("RGB")

        inputs = _processor(images=pil, return_tensors="pt")
        inputs = {k: v.to(_device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = _model.generate(
                **inputs,
                max_new_tokens=40,
                num_beams=4,
                no_repeat_ngram_size=3,
            )

        raw = _processor.decode(outputs[0], skip_special_tokens=True).strip()
        caption = polish(raw)
        styled = apply_style(caption, style)
        results.append({
            "filename": img.filename,
            "caption": caption,
            "styled": styled,
        })
    return {"results": results}


app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")