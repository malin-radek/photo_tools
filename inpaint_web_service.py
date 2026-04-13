"""
Inpaint Web Service - Headless inpainting logic
Obsługuje SAM selection, mask management, inpainting
Wyizolowany od app.py - można testować niezależnie
"""

import io
import os
import json
import uuid
import tempfile
import numpy as np
from PIL import Image
from pathlib import Path

# SAM imports
try:
    from mobile_sam import sam_model_registry
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False
    print("[inpaint_web_service] SAM not available")

# Inpainting imports
try:
    from lama_cleaner.model.lama import LaMa
    from lama_cleaner.model.mat import MAT
    INPAINTING_AVAILABLE = True
except ImportError:
    INPAINTING_AVAILABLE = False
    print("[inpaint_web_service] Inpainting models not available")


class InpaintSession:
    """Zarządza sesją edycji inpainting'u"""
    
    def __init__(self, image_bytes: bytes):
        self.session_id = str(uuid.uuid4())[:8]
        self.image_bytes = image_bytes
        self.pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        self.width, self.height = self.pil_image.size
        
        # Maski
        self.red_mask = Image.new("L", (self.width, self.height), 0)
        self.green_mask = Image.new("L", (self.width, self.height), 0)
        
        # SAM cache
        self.sam_mask = None
        self.sam_preview = None
        
        # Historia
        self.history = []
        
        # Modele
        self.sam = None
        self.inpaint_model = None
        
        print(f"[inpaint_web_service] Session {self.session_id} created: {self.width}x{self.height}")
    
    def get_preview(self, scale: float = 1.0) -> bytes:
        """Zwróć preview z nałożonymi maskami"""
        w, h = int(self.width * scale), int(self.height * scale)
        img = self.pil_image.resize((w, h), Image.Resampling.LANCZOS)
        
        # Red mask overlay
        red_np = np.array(self.red_mask.resize((w, h), Image.Resampling.LANCZOS))
        red_overlay = np.zeros((h, w, 3), dtype=np.uint8)
        red_overlay[red_np > 0] = [255, 0, 0]
        
        # Green mask overlay
        grn_np = np.array(self.green_mask.resize((w, h), Image.Resampling.LANCZOS))
        grn_overlay = np.zeros((h, w, 3), dtype=np.uint8)
        grn_overlay[grn_np > 0] = [0, 255, 0]
        
        # Blend
        img_np = np.array(img)
        img_np = np.clip(img_np.astype(np.float32) * 0.7 + red_overlay.astype(np.float32) * 0.3, 0, 255).astype(np.uint8)
        img_np = np.clip(img_np.astype(np.float32) * 0.7 + grn_overlay.astype(np.float32) * 0.3, 0, 255).astype(np.uint8)
        
        result = Image.fromarray(img_np)
        buf = io.BytesIO()
        result.save(buf, format="PNG")
        return buf.getvalue()
    
    def get_preview_with_sam(self, scale: float = 1.0) -> bytes:
        """Zwróć preview z SAM mask podglądem"""
        if self.sam_preview is None:
            return self.get_preview(scale)
        
        w, h = int(self.width * scale), int(self.height * scale)
        img = self.pil_image.resize((w, h), Image.Resampling.LANCZOS)
        sam_np = np.array(self.sam_preview.resize((w, h), Image.Resampling.LANCZOS))
        
        # SAM preview - semi-transparent overlay
        sam_overlay = np.zeros((h, w, 3), dtype=np.uint8)
        sam_overlay[sam_np > 0] = [255, 200, 0]  # Złoty kolor dla SAM
        
        img_np = np.array(img)
        img_np = np.clip(img_np.astype(np.float32) * 0.6 + sam_overlay.astype(np.float32) * 0.4, 0, 255).astype(np.uint8)
        
        result = Image.fromarray(img_np)
        buf = io.BytesIO()
        result.save(buf, format="PNG")
        return buf.getvalue()
    
    def set_red_mask_from_bytes(self, mask_bytes: bytes):
        """Ustaw red_mask z bajtów (PNG grayscale)"""
        mask_img = Image.open(io.BytesIO(mask_bytes)).convert("L")
        self.red_mask = mask_img.resize((self.width, self.height), Image.Resampling.LANCZOS)
        print(f"[inpaint_web_service] Red mask set from bytes: {mask_img.size} -> {self.red_mask.size}")
    
    def set_green_mask_from_bytes(self, mask_bytes: bytes):
        """Ustaw green_mask z bajtów"""
        mask_img = Image.open(io.BytesIO(mask_bytes)).convert("L")
        self.green_mask = mask_img.resize((self.width, self.height), Image.Resampling.LANCZOS)
        print(f"[inpaint_web_service] Green mask set from bytes")
    
    def predict_sam(self, points: list, mode: str = "red") -> dict:
        """
        Predict SAM mask z punktów/linii
        points: lista [x, y] współrzędnych
        mode: "red" (usuń) lub "green" (chroń)
        """
        if not SAM_AVAILABLE:
            return {"error": "SAM not available"}
        
        if self.sam is None:
            print("[inpaint_web_service] Loading MobileSAM...")
            try:
                device = "cuda" if self._has_cuda() else "cpu"
                self.sam = sam_model_registry["mobile_sam"](checkpoint=None).to(device)
                print(f"[inpaint_web_service] SAM loaded on {device}")
            except Exception as e:
                return {"error": f"Failed to load SAM: {e}"}
        
        try:
            # Convert points to SAM format
            input_point = np.array(points)
            input_label = np.ones(len(points), dtype=int)
            
            # Predict
            masks, scores, logits = self.sam.predict(
                point_coords=input_point[np.newaxis, :],
                point_labels=input_label[np.newaxis, :],
                multimask_output=False
            )
            
            # masks shape: (1, H, W)
            mask_np = (masks[0] > 0).astype(np.uint8) * 255
            self.sam_mask = mask_np
            self.sam_preview = Image.fromarray(mask_np, mode="L")
            
            # Apply to appropriate color mask
            if mode == "red":
                # Add SAM to red (to remove)
                red_np = np.array(self.red_mask, dtype=np.int32)
                red_np = np.clip(red_np + mask_np.astype(np.int32), 0, 255).astype(np.uint8)
                self.red_mask = Image.fromarray(red_np, mode="L")
            else:  # mode == "green"
                # Add SAM to green (to protect)
                grn_np = np.array(self.green_mask, dtype=np.int32)
                grn_np = np.clip(grn_np + mask_np.astype(np.int32), 0, 255).astype(np.uint8)
                self.green_mask = Image.fromarray(grn_np, mode="L")
            
            return {
                "success": True,
                "mode": mode,
                "preview": self._image_to_base64(self.sam_preview)
            }
        except Exception as e:
            return {"error": f"SAM prediction failed: {e}"}
    
    def run_inpainting(self, model_name: str = "lama", dilation: int = 12) -> dict:
        """Uruchom inpainting z aktualnym maskami"""
        if not INPAINTING_AVAILABLE:
            return {"error": "Inpainting models not available"}
        
        try:
            # Prepare mask
            red_np = (np.array(self.red_mask) > 0).astype(np.float32)
            grn_np = (np.array(self.green_mask) > 0).astype(np.float32)
            
            # Dilate red mask
            mask_np = self._dilate_mask(red_np, dilation)
            # Remove green-protected areas
            mask_np = np.clip(mask_np - (grn_np > 0.5).astype(np.float32), 0, 1)
            
            # Load inpainting model
            if self.inpaint_model is None:
                print(f"[inpaint_web_service] Loading {model_name} model...")
                device = "cuda" if self._has_cuda() else "cpu"
                if model_name == "mat":
                    self.inpaint_model = MAT(device=device)
                else:
                    self.inpaint_model = LaMa(device=device)
            
            # Run inpainting
            print("[inpaint_web_service] Running inpainting...")
            image_np = np.array(self.pil_image)
            result_np = self.inpaint_model(image_np, mask_np)
            result_img = Image.fromarray(result_np.astype(np.uint8))
            
            # Save to bytes
            buf = io.BytesIO()
            result_img.save(buf, format="PNG")
            result_bytes = buf.getvalue()
            
            print(f"[inpaint_web_service] Inpainting done: {len(result_bytes)} bytes")
            return {
                "success": True,
                "image_base64": self._image_to_base64(result_img),
                "size_bytes": len(result_bytes)
            }
        except Exception as e:
            print(f"[inpaint_web_service] Inpainting error: {e}")
            return {"error": f"Inpainting failed: {e}"}
    
    def get_result_bytes(self) -> bytes:
        """Zwróć final result jako PNG bytes"""
        buf = io.BytesIO()
        self.pil_image.save(buf, format="PNG")
        return buf.getvalue()
    
    @staticmethod
    def _has_cuda() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False
    
    @staticmethod
    def _dilate_mask(mask: np.ndarray, kernel_size: int) -> np.ndarray:
        """Dilate mask z kernel_size"""
        from scipy import ndimage
        if kernel_size <= 0:
            return mask
        kernel = np.ones((kernel_size, kernel_size))
        return ndimage.binary_dilation(mask, structure=kernel).astype(np.float32)
    
    @staticmethod
    def _image_to_base64(img: Image.Image) -> str:
        import base64
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()


# Global session store (w produkcji to byłaby Redis/database)
_sessions = {}

def create_session(image_bytes: bytes) -> str:
    """Utwórz nową sesję edycji"""
    session = InpaintSession(image_bytes)
    _sessions[session.session_id] = session
    return session.session_id

def get_session(session_id: str) -> InpaintSession:
    """Pobierz sesję"""
    return _sessions.get(session_id)

def delete_session(session_id: str):
    """Usuń sesję"""
    if session_id in _sessions:
        del _sessions[session_id]
        print(f"[inpaint_web_service] Session {session_id} deleted")
