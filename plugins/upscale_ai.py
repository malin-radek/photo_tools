"""
Plugin: Upscale AI Ultimate
Profesjonalny upscaling zdjęć. Wyłącza skalowanie systemowe aplikacji.
"""

METADATA = {
    "id": "upscale_ai",
    "name": "Powiększanie AI Pro",
    "description": "Zaawansowany upscaling AI. Pracuje na pełnej rozdzielczości oryginału.",
    "version": "1.5.0",
    "author": "Radek",
    "icon": "🔍",
    "disable_scaling": True,  # TA LINIA WYŁĄCZA SKALOWANIE W APP.PY
    "options": {
        "model_type": {
            "type": "select",
            "label": "Model AI",
            "choices": {
                "RealESRGAN_x4plus": "Real-ESRGAN x4 (Plus - gładszy)",
                "RealESRNet_x4plus": "Real-ESRNet x4 (Net - ostrzejszy)",
            },
            "default": "RealESRGAN_x4plus",
        },
        "target_scale": {
            "type": "select",
            "label": "Skala docelowa",
            "choices": {
                "2": "2x (Upscale + Downscale)",
                "4": "4x (Oryginalna jakość AI)",
            },
            "default": "4",
        },
        "sharpness": {
            "type": "slider",
            "label": "Wyostrzenie (%)",
            "min": 0,
            "max": 100,
            "default": 30,
        },
        "restore_grain": {
            "type": "checkbox",
            "label": "Zachowaj naturalne ziarno",
            "default": True,
        },
        "tile_size": {
            "type": "select",
            "label": "Optymalizacja VRAM/RAM",
            "choices": {
                "0": "Brak (Najszybszy)",
                "400": "400x400 (Dla CPU/Słabych GPU)",
                "800": "800x800 (Zalecany)",
            },
            "default": "800",
        }
    },
}

import io
import os
import urllib.request
import threading
import torch
import numpy as np
from PIL import Image, ImageFilter

try:
    from spandrel import ModelLoader
    _AVAILABLE = True
except ImportError:
    _AVAILABLE = False

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_URLS = {
    "RealESRGAN_x4plus": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    "RealESRNet_x4plus": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth",
}

_models_cache = {}
_lock = threading.Lock()

if torch.cuda.is_available():
    _device = torch.device("cuda")
    _is_cpu = False
else:
    _device = torch.device("cpu")
    _is_cpu = True
    torch.set_num_threads(os.cpu_count() or 4)
    if hasattr(torch, 'set_flush_denormal'):
        torch.set_flush_denormal(True)

def _get_model(model_id: str):
    with _lock:
        if model_id not in _models_cache:
            model_path = os.path.join(MODELS_DIR, f"{model_id}.pth")
            if not os.path.exists(model_path):
                os.makedirs(MODELS_DIR, exist_ok=True)
                urllib.request.urlretrieve(MODEL_URLS[model_id], model_path)
            
            loader = ModelLoader()
            model = loader.load_from_file(model_path)
            model.to(_device)
            model.eval()
            if _is_cpu:
                try:
                    dummy = torch.randn(1, 3, 64, 64).to(_device)
                    model = torch.jit.optimize_for_inference(torch.jit.trace(model, dummy))
                except: pass
            _models_cache[model_id] = model
        return _models_cache[model_id]

def process(image_bytes: bytes, options: dict) -> bytes:
    if not _AVAILABLE:
        raise RuntimeError("Brak bibliotek AI.")

    model_name = options.get("model_type", "RealESRGAN_x4plus")
    target_scale = int(options.get("target_scale", 4))
    sharp_pct = float(options.get("sharpness", 30))
    restore_grain = options.get("restore_grain", True)
    tile_size = int(options.get("tile_size", 800))
    if _is_cpu: tile_size = 400

    original_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_array = np.array(original_img).transpose(2, 0, 1) / 255.0
    img_t = torch.from_numpy(img_array).float().unsqueeze(0).to(_device)

    model = _get_model(model_name)
    with torch.no_grad():
        output_t = model(img_t)

    out_arr = output_t.squeeze().clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
    output_img = Image.fromarray((out_arr * 255).astype(np.uint8))

    if restore_grain:
        ref = original_img.resize(output_img.size, Image.Resampling.LANCZOS)
        output_img = Image.blend(output_img, ref, alpha=0.1)

    if sharp_pct > 0:
        output_img = output_img.filter(ImageFilter.UnsharpMask(radius=1, percent=int(sharp_pct * 2), threshold=3))

    if target_scale != 4:
        new_w = int(original_img.width * target_scale)
        new_h = int(original_img.height * target_scale)
        output_img = output_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    output_img.save(buf, format="PNG")
    return buf.getvalue()