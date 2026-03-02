"""
api.py
──────
FastAPI REST endpoint for the Egyptian Artifact Recognition model.
Designed to be called from a Flutter mobile app.

Endpoints:
    POST /predict   — accepts a multipart image, returns JSON with
                      character name, confidence, top-3 predictions,
                      and a Gemini-generated historical brief.
    GET  /health    — returns {"status": "ok"}

Environment:
    Set GEMINI_API_KEY in a .env file or as an environment variable.
    The model checkpoint must be at checkpoints/best_model.pth.

Run locally:
    uvicorn api:app --reload --host 0.0.0.0 --port 8000

Example Flutter call:
    var request = http.MultipartRequest('POST', Uri.parse('$BASE_URL/predict'));
    request.files.add(await http.MultipartFile.fromPath('file', imagePath));
    var response = await request.send();
"""

import functools
import json
import os
from io import BytesIO
from pathlib import Path

import albumentations as A
import cv2
import google.genai as genai
import numpy as np
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from model import build_model

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

GEMINI_API_KEY   = os.environ.get("GEMINI_API_KEY", "AIzaSyCMOs-yWHdgy1VQs5AGB5lRnghJ5xhsZA8")
GEMINI_MODEL     = "gemini-3-flash-preview"
CHECKPOINT_PATH  = Path("checkpoints/best_model.pth")
CLASS_NAMES_PATH = Path("class_names.json")
CONFIDENCE_THRESHOLD = 0.45
TTA_VIEWS        = 7
IMAGE_SIZE       = 480
IMAGENET_MEAN    = (0.485, 0.456, 0.406)
IMAGENET_STD     = (0.229, 0.224, 0.225)

# ─────────────────────────────────────────────────────────────────────────────
# Gemini setup
# ─────────────────────────────────────────────────────────────────────────────

try:
    _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    print(f"✓ Gemini configured  (model: {GEMINI_MODEL})")
except Exception as e:
    _gemini_client = None
    print(f"⚠️  Gemini setup failed: {e}")


@functools.lru_cache(maxsize=50)
def get_character_brief(character_name: str) -> str:
    """Generate a short educational brief about the detected artifact via Gemini.
    Cached per character — repeated detections are instant.
    """
    if _gemini_client is None:
        return "Gemini is not available."

    prompt = (
        f"Write a short educational brief (3-4 sentences) about the Egyptian "
        f"artifact or historical figure: '{character_name}'. "
        f"Focus on its historical significance, the era it belongs to, and one "
        f"interesting fact. Keep the language simple and engaging, suitable for "
        f"a mobile app audience visiting Egypt."
    )
    try:
        response = _gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        return response.text.strip()
    except Exception as e:
        return f"Could not generate brief: {e}"


# ─────────────────────────────────────────────────────────────────────────────
# Image preprocessing + TTA transforms
# ─────────────────────────────────────────────────────────────────────────────

_BASE_TRANSFORM = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])

_TTA_TRANSFORMS = [
    A.Compose([A.Resize(IMAGE_SIZE, IMAGE_SIZE), A.HorizontalFlip(p=1.0),
               A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]),
    A.Compose([A.Resize(IMAGE_SIZE, IMAGE_SIZE),
               A.Rotate(limit=(-12, -12), border_mode=cv2.BORDER_REFLECT_101, p=1.0),
               A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]),
    A.Compose([A.Resize(IMAGE_SIZE, IMAGE_SIZE),
               A.Rotate(limit=(12, 12), border_mode=cv2.BORDER_REFLECT_101, p=1.0),
               A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]),
    A.Compose([A.Resize(IMAGE_SIZE, IMAGE_SIZE),
               A.RandomBrightnessContrast(brightness_limit=(0.15, 0.15), contrast_limit=0, p=1.0),
               A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]),
    A.Compose([A.Resize(IMAGE_SIZE, IMAGE_SIZE),
               A.RandomBrightnessContrast(brightness_limit=(-0.15, -0.15), contrast_limit=0, p=1.0),
               A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]),
    A.Compose([A.CenterCrop(height=int(IMAGE_SIZE * 0.85), width=int(IMAGE_SIZE * 0.85), p=1.0),
               A.Resize(IMAGE_SIZE, IMAGE_SIZE),
               A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]),
]


def apply_clahe(image_rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_channel)
    return cv2.cvtColor(cv2.merge([l_eq, a_channel, b_channel]), cv2.COLOR_LAB2RGB)


def preprocess_tta(image_np: np.ndarray, num_views: int) -> list:
    resized = cv2.resize(image_np, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    image_np = apply_clahe(resized)
    tensors = [_BASE_TRANSFORM(image=image_np)["image"].unsqueeze(0)]
    for tf in _TTA_TRANSFORMS[:num_views - 1]:
        tensors.append(tf(image=image_np)["image"].unsqueeze(0))
    return tensors


# ─────────────────────────────────────────────────────────────────────────────
# Model loading (runs once at startup)
# ─────────────────────────────────────────────────────────────────────────────

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model():
    if not CHECKPOINT_PATH.exists():
        raise RuntimeError(
            f"Checkpoint not found: {CHECKPOINT_PATH.resolve()}\n"
            "Copy best_model.pth into the checkpoints/ folder."
        )
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    idx_to_class = {int(k): v for k, v in raw.items()}
    num_classes = len(idx_to_class)

    model = build_model(num_classes=num_classes, pretrained=False)
    ckpt = torch.load(str(CHECKPOINT_PATH), map_location=_device)
    model.load_state_dict(ckpt["model_state"])
    model.eval().to(_device)
    print(f"✓ Model loaded  ({num_classes} classes)  device={_device}")
    return model, idx_to_class


_model, _idx_to_class = _load_model()

# ─────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Egyptian Artifact Recognition API",
    description=(
        "Upload a photo of an Egyptian artifact or monument to get the character name, "
        "confidence score, top-3 predictions, and a Gemini-powered historical brief."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "device": str(_device)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict the Egyptian artifact in the uploaded image.

    Returns:
        recognized (bool): whether confidence meets the threshold
        character  (str):  top-1 predicted class name
        confidence (float): confidence score 0–1
        top3       (list):  [{"name": str, "confidence": float}, ...]
        brief      (str):   Gemini-generated historical brief (empty if not recognized)
    """
    # Validate content type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    # Read and decode image
    contents = await file.read()
    try:
        pil_image = Image.open(BytesIO(contents)).convert("RGB")
        image_np  = np.array(pil_image, dtype=np.uint8)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {e}")

    # TTA inference
    tensors = preprocess_tta(image_np, TTA_VIEWS)
    with torch.no_grad():
        probs_list = []
        for t in tensors:
            logits = _model(t.to(_device))
            probs_list.append(F.softmax(logits, dim=1).squeeze(0))
        probs = torch.stack(probs_list, dim=0).mean(dim=0)

    top3_probs, top3_idxs = probs.topk(3)
    top1_conf  = top3_probs[0].item()
    top1_name  = _idx_to_class.get(top3_idxs[0].item(), "Unknown")
    recognized = top1_conf >= CONFIDENCE_THRESHOLD

    top3 = [
        {"name": _idx_to_class.get(idx.item(), f"Class {idx.item()}"),
         "confidence": round(float(prob), 4)}
        for prob, idx in zip(top3_probs, top3_idxs)
    ]

    brief = get_character_brief(top1_name) if recognized else ""

    return {
        "recognized":  recognized,
        "character":   top1_name,
        "confidence":  round(top1_conf, 4),
        "brief":       brief,
    }
