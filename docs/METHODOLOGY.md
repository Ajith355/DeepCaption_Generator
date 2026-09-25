# Methodology — DeepCaption

This document explains the machine learning approaches, model architecture, and techniques used in DeepCaption for image captioning.

## From Images to Words

Image captioning is a **multimodal** task — the model must *understand* what is visually present and then *describe* it in natural language. Modern systems solve this with:

1. **Vision encoder** — converts the image into a sequence of visual feature vectors (patch features), similar to how a text model converts words into token embeddings.
2. **Language decoder** — autoregressively generates one word at a time, attending to visual features at each step via cross-attention.

The two systems are joined by **cross-attention**: while the decoder predicts the next word, it also "looks at" the image features, keeping the description grounded in the actual picture instead of hallucinating.

## Vision-Language Pre-training & Fine-tuning

**BLIP (Bootstrapping Language-Image Pre-training)** is trained in two stages:

### Pre-training

The model is trained on hundreds of millions of `(image, text)` pairs from the web with three simultaneous objectives:

- **Image-Text Contrastive Learning** — determines whether an image and a caption match
- **Image-Text Matching** — fine-grained alignment between the two modalities
- **Language Modeling** — generates a caption for an image

Because web captions are noisy, BLIP introduces a **CapFilter** mechanism that generates synthetic captions and keeps only high-quality ones, bootstrapping better training data.

### Fine-tuning

The pre-trained backbone is fine-tuned on curated captioning datasets so outputs are descriptive, accurate, and natural.

For this project we use **`blip-base`** (`Salesforce/blip-image-captioning-base`), a compact variant suited for local execution.

## Inference at Runtime

At the `/caption` endpoint:

1. Uploaded image is opened and converted to RGB
2. **Processor** resizes/normalizes into tensor inputs (`pixel_values`)
3. `model.generate()` runs **beam search** with `num_beams=4`:
   - Starts from a start-of-sequence token
   - At each step, keeps the `top-k` partial captions that look most probable
   - `no_repeat_ngram_size=3` forbids any 3-gram from repeating, reducing the classic "the the the…" looping failure mode
4. Top beam is decoded from token ids back to words

**Key optimization**: The model loads once at server startup and is reused for every request — expensive weight loading is not repeated per image.

## Post-processing for Natural Sentences

Raw transformer output is often lowercase and lacks punctuation, and can still stutter. The `polish()` function fixes this deterministically:

- Collapses immediate duplicate words (`"a a dog"` → `"a dog"`)
- Trims repeated trailing phrases (`"on a beach on a beach"` → `"on a beach"`)
- Capitalizes the first letter
- Ensures caption ends with a terminal period (or keeps `!` / `?`)

Together with `no_repeat_ngram_size`, this produces clean, complete sentences instead of raw token dumps.

## Caption Styles — Rewriting Without Re-inference

Instead of running the expensive model six times, a fast `apply_style()` function rewrites the polished caption with deterministic text rules:

| Style | Transformation | Example |
|-------|---------------|---------|
| Neutral | No change | `A dog running on a beach.` |
| Formal | Adds "appears to be" | `A dog appears to be running on the beach.` |
| Casual | Adds exclamation and "totally" | `A dog is totally running on a beach!` |
| Poetic | Wraps in asterisks | `* A dog running on a beach. *` |
| Alt-text | Prepends "Image description:" | `Image description: a dog running on a beach.` |
| Social | Appends hashtags | `A dog running on a beach. #AI #Caption #DeepCaption` |

This gives the demo a *feature without a cost*: the rewriting is pure string manipulation, so switching styles is instant even on CPU.