# Limitations — DeepCaption

Known constraints, caveats, and areas for improvement.

## Known Limitations

### Model Quality
- **Abstract/noisy images** may produce generic or repetitive captions despite post-processing
- **BLIP base** is a compact checkpoint — larger variants (`large`, `blip2`) are more accurate but heavier
- Output quality depends heavily on the uploaded image content

### Performance
- **CPU-only inference** is functional but slower than GPU
- **First request** is slow — model loads at server startup (several seconds)
- Batch processing time scales linearly with number of images

### Deployment
- **Runs locally** — no public hosting or authentication configured
- Model file (~855 MB) is not in git, requiring manual setup on fresh machines
- No file-type validation or size limits on uploads

### Features
- No generation options (caption length, temperature, novelty)
- No multilingual support
- No PDF/PPTX export (currently JSON, CSV, Markdown, TXT only)
- Style rewriting uses deterministic text rules — not semantically aware

## Future Work

- Switch to BLIP-2 or a large vision-language model for richer captions
- Add generation options (caption length, temperature, novelty)
- Download results as a combined PDF/PPTX report
- Multilingual captions
- REST hardening: file-type validation, size limits, request rate limiting