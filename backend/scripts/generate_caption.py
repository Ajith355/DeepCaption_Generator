"""Generate an image caption using the pickled BLIP model.

Usage:
    python backend/scripts/generate_caption.py --image path/to/image.jpg
    python backend/scripts/generate_caption.py --image img.png --model models/weights/DL_Project.pkl --max-length 30
"""

import argparse
import pickle
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT / "models" / "weights" / "DL_Project.pkl"
DEFAULT_PROCESSOR_ID = "Salesforce/blip-image-captioning-base"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a caption for an image with the pickled BLIP model."
    )
    parser.add_argument("--image", required=True, help="Path to the input image (jpg/png/webp).")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the pickled BLIP model.",
    )
    parser.add_argument("--max-length", type=int, default=30, help="Max number of caption tokens.")
    parser.add_argument(
        "--processor",
        default=DEFAULT_PROCESSOR_ID,
        help="HuggingFace processor id used when none is stored in the pickle.",
    )
    parser.add_argument("--cuda", action="store_true", help="Use GPU when available.")
    parser.add_argument(
        "--output", type=Path, default=None, help="Optional file path to write the caption to."
    )
    return parser.parse_args()


def load_model(path: Path):
    if not path.exists():
        sys.exit(f"Model file not found: {path}")
    with open(path, "rb") as f:
        obj = pickle.load(f)

    # The pickle may hold a model directly, or a (model, processor) pair.
    if isinstance(obj, (tuple, list)):
        model, stored_processor = obj
    else:
        model, stored_processor = obj, None

    if not hasattr(model, "generate"):
        sys.exit(f"Pickled object is not a captioning model (got {type(model).__name__}).")
    model.eval()
    return model, stored_processor


def get_processor(model, stored_processor, processor_id):
    if stored_processor is not None:
        return stored_processor
    from transformers import BlipProcessor

    return BlipProcessor.from_pretrained(processor_id)


def main() -> None:
    args = parse_args()

    try:
        import torch
    except ImportError:
        sys.exit(
            "Missing dependencies. Install them with:\n"
            "    pip install -r backend/requirements.txt"
        )

    model, stored_processor = load_model(args.model)
    processor = get_processor(model, stored_processor, args.processor)

    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
    model.to(device)

    image = Image.open(args.image).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=args.max_length)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    caption = processor.decode(outputs[0], skip_special_tokens=True).strip()
    print(f"caption: {caption}")
    print(f"inference: {elapsed_ms:.0f} ms")

    if args.output:
        args.output.write_text(caption + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
