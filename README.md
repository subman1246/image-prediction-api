---
title: Image Prediction API
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
---

# Image Prediction API

Classifies images using Google's Vision Transformer (ViT) trained on ImageNet-21k.

## Endpoints

- `GET /health` — Health check
- `POST /predict` — Upload an image, get top-5 predictions with confidence scores

## Usage

### API
```bash
curl -X POST "http://localhost:7860/predict" \
  -F "file=@your_image.jpg"
```

### Response
```json
{
  "predictions": [
    {"label": "golden retriever", "confidence": 0.923},
    {"label": "Labrador retriever", "confidence": 0.043}
  ],
  "top_prediction": "golden retriever"
}
```

## Model

`google/vit-base-patch16-224` — Vision Transformer, 86M parameters, ImageNet-1k labels.
