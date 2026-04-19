"""
Plugin: Page Curl PRO (Precision Math Engine)
Technologia: Custom Geometric Raycasting (NumPy).
Specyfikacja: Zagięcie 40°, fizyczna krawędź, biały spód.
Naprawy: 
- Automatyczne tło dla plików PNG z przezroczystością (tworzenie "kartki").
- Przywrócony i działający tryb Debug Grid na pełnej powierzchni.
- Eliminacja bibliotek zewnętrznych (Pyglet/Pyrender) dla stabilności.
"""

import io
import numpy as np
import cv2

METADATA = {
    "id": "page_curl_pro_v35",
    "name": "📜 Page Curl PRO (Precision Math)",
    "description": "Fizyczne zagięcie z obsługą przezroczystych grafik i trybem debug",
    "version": "35.0.0",
    "author": "Radek / AI Assistant",
    "icon": "📜",
    "options": {
        "corner": {
            "type": "select",
            "label": "Róg",
            "choices": {"pd": "Prawy Dolny", "pg": "Prawy Górny", "ld": "Lewy Dolny", "lg": "Lewy Górny"},
            "default": "pd",
        },
        "diameter": {
            "type": "select",
            "label": "Średnica walca",
            "choices": {"80": "Ciasne", "140": "Standard", "220": "Łagodne"},
            "default": "140",
        },
        "debug_grid": {
            "type": "select",
            "label": "Siatka Debug (UV Grid)",
            "choices": {"on": "Włączona (Czerwona)", "off": "Wyłączona"},
            "default": "off",
        }
    },
}

def apply_precision_curl(img, corner, diameter_val, debug_on=False):
    h, w = img.shape[:2]
    
    # KRYTYCZNA POPRAWKA: Jeśli obraz ma przezroczyste tło, robimy z niego "odbitkę" na białym papierze.
    # W przeciwnym razie przezroczyste tło zepsuje efekt kartki.
    if img.shape[2] == 4:
        alpha = img[:, :, 3:4] / 255.0
        rgb = img[:, :, :3]
        canvas_paper = np.ones_like(rgb) * 255 # Biały papier
        img_flat = (rgb * alpha + canvas_paper * (1.0 - alpha)).astype(np.float32)
        # Nadajemy pełną nieprzezroczystość dla maski zagięcia
        img = np.concatenate([img_flat, np.full((h, w, 1), 255.0, dtype=np.float32)], axis=2)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA).astype(np.float32)

    # 1. Geometria Sceny
    D = float(diameter_val)
    R = D / 2.0
    L = D * 1.2 # Długość rozwiniętego papieru na zagięciu
    angle_rad = np.radians(40) # 40 STOPNI
    
    cx = float(w) if "p" in corner else 0.0
    cy = float(h) if "d" in corner else 0.0
    sx = -1.0 if cx == w else 1.0
    sy = -1.0 if cy == h else 1.0

    # 2. Silnik Rzutowania (Raycaster)
    xv, yv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    
    vx = np.float32(np.cos(angle_rad))
    vy = np.float32(np.sin(angle_rad))
    
    # Dystans od rogu
    dist_canvas = (xv - cx) * sx * vx + (yv - cy) * sy * vy
    
    v = (L - dist_canvas) / R
    
    # Maski fizyczne
    is_flat = dist_canvas > L
    is_cyl = (dist_canvas <= L) & (v >= 0) & (v <= 1.0)
    
    v_clip = np.clip(v, 0.0, 1.0)
    theta1 = np.arcsin(v_clip)          # Wnętrze zagięcia
    theta2 = np.pi - theta1             # Zewnątrz zagięcia
    theta_max = L / R                   # Krawędź fizyczna
    
    valid_back = is_cyl & (theta2 <= theta_max)
    valid_front = is_cyl & (theta1 <= theta_max) & (~valid_back)
    
    theta = np.zeros_like(v)
    theta[valid_front] = theta1[valid_front]
    theta[valid_back] = theta2[valid_back]
    
    dist_src = np.zeros_like(v)
    dist_src[is_flat] = dist_canvas[is_flat]
    dist_src[valid_front | valid_back] = L - R * theta[valid_front | valid_back]
    
    delta_dist = dist_src - dist_canvas
    
    # Wymuszony float32 dla uniknięcia błędów OpenCV
    map_x = (xv + delta_dist * sx * vx).astype(np.float32)
    map_y = (yv + delta_dist * sy * vy).astype(np.float32)
    
    in_bounds = (map_x >= 0) & (map_x < w) & (map_y >= 0) & (map_y < h)
    valid_back &= in_bounds
    valid_front &= in_bounds
    is_flat &= in_bounds
    
    # 3. Renderowanie
    curled = cv2.remap(img, map_x, map_y, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))
    res_rgba = np.zeros((h, w, 4), dtype=np.float32)
    
    # Front (Wnętrze i stół)
    front_mask = is_flat | valid_front
    res_rgba[front_mask] = curled[front_mask]
    
    # Backface (Biały spód wywinięty na zewnątrz)
    shade = np.ones((h, w), dtype=np.float32)
    shade[valid_front] = 0.6 + 0.4 * np.sin(theta1[valid_front])
    shade[valid_back] = 0.8 + 0.2 * np.sin(theta2[valid_back])
    
    back_color = np.array([250, 250, 250, 255], dtype=np.float32)
    res_rgba[valid_back] = back_color
    res_rgba[valid_back, :3] *= shade[valid_back, None]
    res_rgba[valid_front, :3] *= shade[valid_front, None]
    
    # Grubość papieru
    thickness = 2.5
    is_edge = (dist_src < thickness) & (valid_back | valid_front) & in_bounds
    res_rgba[is_edge] = [170, 170, 170, 255]

    # DEBUG: CZERWONA SIATKA
    if debug_on:
        # Rysujemy czerwoną siatkę, która deformuje się razem ze zdjęciem
        grid_mask = ((map_x % 40 < 2) | (map_y % 40 < 2)) & (is_flat | valid_front | valid_back) & in_bounds
        res_rgba[grid_mask] = [0, 0, 255, 255]

    # Miękki Cień
    shadow_mask = np.zeros((h, w), dtype=np.uint8)
    shadow_mask[(dist_canvas > 0) & in_bounds] = 150 # Cień pod zagięciem
    blur_r = int(R * 0.8) | 1
    shadow_blur = cv2.GaussianBlur(shadow_mask, (blur_r, blur_r), 0)

    return res_rgba.astype(np.uint8), shadow_blur

def process(image_bytes: bytes, options: dict) -> bytes:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_orig = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
    if img_orig is None: return image_bytes
    
    diameter = options.get("diameter", "140")
    corner = options.get("corner", "pd")
    debug_mode = options.get("debug_grid", "off") == "on"

    h_o, w_o = img_orig.shape[:2]
    
    # Skalowanie (tworzymy 80% rozmiar kartki)
    w_80, h_80 = int(w_o * 0.8), int(h_o * 0.8)
    img_80 = cv2.resize(img_orig, (w_80, h_80), interpolation=cv2.INTER_LANCZOS4)
    
    # Otrzymujemy model 3D (już z dodanym białym papierem jeśli było to PNG)
    curled_rgba, shadow_mask = apply_precision_curl(img_80, corner, diameter, debug_on=debug_mode)
    
    # Przygotowanie tła 100% (np. stół roboczy pod spodem)
    final_canvas = np.ones((h_o, w_o, 3), dtype=np.uint8) * 255
    dx, dy = (w_o - w_80) // 2, (h_o - h_80) // 2
    
    roi = final_canvas[dy:dy+h_80, dx:dx+w_80]
    
    # Nakładanie cienia
    s_alpha = (shadow_mask.astype(np.float32) / 255.0)[:, :, None]
    roi[:] = (roi * (1.0 - s_alpha * 0.45)).astype(np.uint8)
    
    # Nakładanie obrazu z zagięciem
    fg_rgb = curled_rgba[:, :, :3].astype(np.float32)
    fg_a = curled_rgba[:, :, 3:4].astype(np.float32) / 255.0
    
    blended = (fg_rgb * fg_a + roi.astype(np.float32) * (1.0 - fg_a)).astype(np.uint8)
    final_canvas[dy:dy+h_80, dx:dx+w_80] = blended

    _, buffer = cv2.imencode(".png", final_canvas)
    return buffer.tobytes()