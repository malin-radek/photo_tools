"""
Inpaint Web Service - GPU Enhanced Version
Obsługuje SAM (segmentacja) oraz LaMa/MAT (inpainting) na GPU (CUDA).
"""

import io
import os
import uuid
import urllib.request
import threading
import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn.functional as F

# --- Konfiguracja Urządzenia ---
if torch.cuda.is_available():
    _DEVICE = torch.device("cuda")
    print(f"[inpaint_web_service] GPU detected: {torch.cuda.get_device_name(0)}")
else:
    _DEVICE = torch.device("cpu")
    print("[inpaint_web_service] CUDA not found, falling back to CPU. Inpainting will be slow.")

# SAM imports
try:
    from mobile_sam import sam_model_registry, SamPredictor
    SAM_AVAILABLE = True
except ImportError:
    try:
        from segment_anything import sam_model_registry, SamPredictor
        SAM_AVAILABLE = True
    except ImportError:
        SAM_AVAILABLE = False
        print("[inpaint_web_service] SAM library not found.")

# --- Ścieżki i URL ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "plugins", "models")
os.makedirs(MODELS_DIR, exist_ok=True)

MOBILE_SAM_URL = "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt"
MOBILE_SAM_PATH = os.path.join(MODELS_DIR, "mobile_sam.pt")


LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
LAMA_PATH = os.path.join(MODELS_DIR, "big-lama.pt")

MAT_URL = "https://github.com/Sanster/models/releases/download/add_mat/Places_512_FullData_G.pth"
MAT_PATH = os.path.join(MODELS_DIR, "mat_places512.pth")

_dl_lock = threading.Lock()
_model_cache = {}

# --- Funkcje Pomocnicze (Modele) ---

def _ensure_checkpoint(path, url, name):
    if os.path.exists(path):
        return
    print(f"[inpaint_web_service] Downloading {name} model...")
    with _dl_lock:
        if os.path.exists(path): return
        opener = urllib.request.build_opener()
        opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
        with opener.open(url) as response, open(path, 'wb') as out_file:
            out_file.write(response.read())
    print(f"[inpaint_web_service] {name} download complete.")

def _get_sam_model():
    _ensure_checkpoint(MOBILE_SAM_PATH, MOBILE_SAM_URL, "MobileSAM")
    try:
        from mobile_sam import sam_model_registry
        sam = sam_model_registry["vit_t"](checkpoint=MOBILE_SAM_PATH)
    except:
        from segment_anything import sam_model_registry
        sam = sam_model_registry["vit_b"](checkpoint=None)
        state = torch.load(MOBILE_SAM_PATH, map_location="cpu")
        sam.load_state_dict(state.get("model", state), strict=False)
    
    sam.to(_DEVICE)
    sam.eval()
    return sam

def _get_lama():
    if "lama" in _model_cache: return _model_cache["lama"]
    _ensure_checkpoint(LAMA_PATH, LAMA_URL, "LaMa")
    print("[inpaint_web_service] Loading LaMa to GPU...")
    model = torch.jit.load(LAMA_PATH, map_location="cpu").to(_DEVICE)
    model.eval()
    _model_cache["lama"] = model
    return model

# --- Klasa Sesji ---

class InpaintSession:
    def __init__(self, image_bytes: bytes):
        self.session_id = str(uuid.uuid4())[:8]
        self.pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        self.width, self.height = self.pil_image.size
        
        self.red_mask = Image.new("L", (self.width, self.height), 0)
        self.green_mask = Image.new("L", (self.width, self.height), 0)
        
        self.sam = None
        self.sam_predictor = None

    def predict_sam(self, points: list, mode: str = "red") -> dict:
        if not SAM_AVAILABLE: return {"error": "SAM unavailable"}
        
        if self.sam_predictor is None:
            self.sam = _get_sam_model()
            self.sam_predictor = SamPredictor(self.sam)
            
        self.sam_predictor.set_image(np.array(self.pil_image))
        input_point = np.array(points, dtype=np.float32)
        input_label = np.ones(len(points), dtype=np.int32)
        
        masks, scores, _ = self.sam_predictor.predict(input_point, input_label, multimask_output=True)
        mask_np = (masks[np.argmax(scores)] > 0).astype(np.uint8) * 255
        
        mask_img = Image.fromarray(mask_np, mode="L")
        if mode == "red":
            self.red_mask = Image.composite(mask_img, self.red_mask, mask_img)
        else:
            self.green_mask = Image.composite(mask_img, self.green_mask, mask_img)
            
        return {"success": True, "preview": self._image_to_base64(mask_img)}

    def run_inpainting(self, model_name: str = "lama", dilation: int = 15) -> dict:
        try:
            print(f"[inpaint_web_service] Running inpaint ({model_name}) on {_DEVICE}")
            
            # Przygotowanie maski (Dylatacja)
            mask_np = np.array(self.red_mask)
            if dilation > 0:
                mask_pil = Image.fromarray(mask_np).filter(ImageFilter.MaxFilter(dilation * 2 + 1))
                mask_np = np.array(mask_pil)
            
            # Odejmij zieloną maskę (ochrona)
            green_np = np.array(self.green_mask)
            mask_np[green_np > 127] = 0
            
            # Przygotowanie tensorów
            img_tensor = torch.from_numpy(np.array(self.pil_image)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).float() / 255.0
            
            img_tensor = img_tensor.to(_DEVICE)
            mask_tensor = (mask_tensor > 0.5).float().to(_DEVICE)

            if model_name == "lama":
                model = _get_lama()
                with torch.no_grad():
                    result = model(img_tensor, mask_tensor)
            else:
                return {"error": "Only LaMa is currently supported in GPU web mode"}

            # Konwersja z powrotem na PIL
            cur_res = (result[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            self.pil_image = Image.fromarray(cur_res)
            
            # Wyczyść maski po sukcesie
            self.red_mask = Image.new("L", (self.width, self.height), 0)
            self.green_mask = Image.new("L", (self.width, self.height), 0)
            
            return {"success": True}
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {"error": str(e)}

    def get_preview(self, scale: float = 1.0) -> bytes:
        w, h = int(self.width * scale), int(self.height * scale)
        img = self.pil_image.resize((w, h), Image.Resampling.LANCZOS)
        
        # Overlay masek dla edytora
        red_ov = Image.new("RGB", (w, h), (255, 0, 0))
        mask_r = self.red_mask.resize((w, h))
        img = Image.composite(red_ov, img, mask_r)
        
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def get_result_bytes(self) -> bytes:
        buf = io.BytesIO()
        self.pil_image.save(buf, format="PNG")
        return buf.getvalue()

    @staticmethod
    def _image_to_base64(img: Image.Image) -> str:
        import base64
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()

# --- Global API ---
_sessions = {}

def create_session(image_bytes: bytes) -> str:
    s = InpaintSession(image_bytes)
    _sessions[s.session_id] = s
    return s.session_id

def get_session(session_id: str) -> InpaintSession:
    return _sessions.get(session_id)

def delete_session(session_id: str):
    if session_id in _sessions: del _sessions[session_id]