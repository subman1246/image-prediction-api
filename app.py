import re

import gradio as gr
import torch
import torchvision.transforms as T
from PIL import Image
from transformers import ViTForImageClassification

MODEL_NAME = "google/vit-base-patch16-224"

_transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

model = ViTForImageClassification.from_pretrained(MODEL_NAME)
model.eval()


def predict(image: Image.Image) -> dict:
    pixel_values = _transform(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        logits = model(pixel_values=pixel_values).logits

    probs = torch.softmax(logits, dim=-1)[0]
    top5 = torch.topk(probs, 5)

    results = {}
    for score, idx in zip(top5.values.tolist(), top5.indices.tolist()):
        raw_label = model.config.id2label[idx]
        clean_label = re.sub(r"^[A-Z]+_\d+:\s*", "", raw_label)
        results[clean_label] = round(score, 4)

    return results


with gr.Blocks(title="Image Prediction API") as demo:
    gr.Markdown("## Image Prediction API")
    gr.Markdown(
        "Upload an image to classify it using Google's Vision Transformer (ViT) "
        "trained on ImageNet-1k. Returns the top-5 predicted categories with confidence scores."
    )
    with gr.Row():
        image_input = gr.Image(type="pil", label="Input Image")
        label_output = gr.Label(num_top_classes=5, label="Top-5 Predictions")
    submit_btn = gr.Button("Submit")
    submit_btn.click(fn=predict, inputs=image_input, outputs=label_output)

demo.launch(server_name="0.0.0.0", server_port=7860)
