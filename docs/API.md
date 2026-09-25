# API Reference — DeepCaption

Complete API documentation for the DeepCaption backend.

## Base URL

```
http://localhost:8000
```

## Endpoints

### POST /caption

Uploads a single image and returns a caption.

**Request:**
- `image` (file, required) — Multipart file, any common image format (JPG, PNG, WebP)

**Example:**
```bash
curl -X POST http://localhost:8000/caption -F "image=@photo.jpg"
```

**Response (200 OK):**
```json
{
  "caption": "A red car parked on a quiet suburban street."
}
```

---

### POST /caption-batch

Uploads one or more images and returns a caption (plus a styled version) for each.

**Request:**
- `images` (file[], required) — One or more multipart files
- `style` (string, optional) — Caption style: `neutral`, `formal`, `casual`, `poetic`, `alt-text`, `social` (default: `neutral`)

**Example:**
```bash
curl -X POST http://localhost:8000/caption-batch \
     -F "images=@photo1.jpg" -F "images=@photo2.jpg" -F "style=social"
```

**Response (200 OK):**
```json
{
  "results": [
    {
      "filename": "photo1.jpg",
      "caption": "A red car parked on a quiet suburban street.",
      "styled": "A red car parked on a quiet suburban street. #AI #Caption #DeepCaption"
    }
  ]
}
```

## Response Fields

| Field | Type | Description |
|-------|------|-------------|
| `filename` | string | Original uploaded filename |
| `caption` | string | Polished caption (neutral style) |
| `styled` | string | Caption rewritten in selected style |

## Caption Styles

| Style | Example |
|-------|---------|
| `neutral` | `A dog running on a beach.` |
| `formal` | `A dog appears to be running on the beach.` |
| `casual` | `A dog is totally running on a beach!` |
| `poetic` | `* A dog running on a beach. *` |
| `alt-text` | `Image description: a dog running on a beach.` |
| `social` | `A dog running on a beach. #AI #Caption #DeepCaption` |

## Error Responses

| Status | Description |
|--------|-------------|
| 400 | Missing or invalid file |
| 500 | Model inference error |