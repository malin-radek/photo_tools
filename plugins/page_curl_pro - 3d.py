"""
Plugin: Page Curl PRO (Ultimate 3D Raytrace)
Technologia: Trimesh + Pyrender (Perspective Camera)
Specyfikacja: Fizyczny render 3D, poprawne tło dla PNG, głębia perspektywy.
"""

import io
import numpy as np
import cv2

try:
    import trimesh
    import pyrender
except ImportError:
    raise ImportError(
        "BRAK BIBLIOTEK 3D! Upewnij się, że masz zainstalowane: "
        "pip install trimesh pyrender PyOpenGL pyglet"
    )

METADATA = {
    "id": "page_curl_ultimate_3d",
    "name": "📜 Page Curl (Ultimate 3D)",
    "description": "Pełny fizyczny render 3D z poprawną perspektywą i obsługą PNG",
    "version": "36.0.0",
    "author": "Radek / AI Assistant",
    "icon": "📦",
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
            "label": "Siatka Debug",
            "choices": {"on": "Włączona (Czerwona)", "off": "Wyłączona"},
            "default": "off",
        }
    },
}

def generate_3d_paper_model(w, h, D, corner, thickness=3.0):
    """Fizyczne modelowanie bryły z grubością i frontowym mapowaniem UV"""
    res_x, res_y = 80, 80 
    x = np.linspace(0, w, res_x)
    y = np.linspace(0, h, res_y)
    xv, yv = np.meshgrid(x, y)

    R = float(D) / 2.0
    angle_rad = np.radians(40)
    
    cx = float(w) if "p" in corner else 0.0
    cy = float(h) if "d" in corner else 0.0
    sx = -1.0 if cx == w else 1.0
    sy = -1.0 if cy == h else 1.0

    vx, vy = np.cos(angle_rad), np.sin(angle_rad)

    dist = (xv - cx) * sx * vx + (yv - cy) * sy * vy
    dist = -dist 

    fold_len = np.pi * R

    z = np.zeros_like(dist)
    theta = np.zeros_like(dist)
    
    mask_curl = (dist > 0) & (dist <= fold_len)
    theta[mask_curl] = dist[mask_curl] / R
    
    mask_past = dist > fold_len
    theta[mask_past] = np.pi

    dist_proj = np.zeros_like(dist)
    dist_proj[mask_curl] = R * np.sin(theta[mask_curl])
    dist_proj[mask_past] = 0

    z[mask_curl] = R * (1.0 - np.cos(theta[mask_curl]))
    z[mask_past] = 2.0 * R

    shift = dist - dist_proj
    shift[dist < 0] = 0

    X = xv - shift * sx * vx
    Y = yv - shift * sy * vy
    Z = z

    V_front = np.stack([X, -Y, Z], axis=-1).reshape(-1, 3)

    Nx = -np.sin(theta) * sx * vx
    Ny = -np.sin(theta) * sy * vy
    Nz = np.cos(theta)
    
    normals = np.stack([Nx, -Ny, Nz], axis=-1).reshape(-1, 3)
    
    V_back = V_front - normals * thickness

    faces_front = []
    faces_back = []
    
    for i in range(res_y - 1):
        for j in range(res_x - 1):
            p00 = i * res_x + j
            p01 = p00 + 1
            p10 = (i + 1) * res_x + j
            p11 = p10 + 1
            
            faces_front.append([p00, p10, p01])
            faces_front.append([p01, p10, p11])
            
            faces_back.append([p00, p01, p10])
            faces_back.append([p01, p11, p10])

    uvs_front = np.stack([xv / w, yv / h], axis=-1).reshape(-1, 2)

    V_total = np.vstack([V_front, V_back])
    v_offset = len(V_front)
    faces_edges = []
    
    def add_quad(p1, p2):
        faces_edges.append([p1, p2, p1 + v_offset])
        faces_edges.append([p2, p2 + v_offset, p1 + v_offset])

    for j in range(res_x - 1):
        add_quad(j, j + 1)
        idx_bottom = (res_y - 1) * res_x + j
        add_quad(idx_bottom + 1, idx_bottom)

    for i in range(res_y - 1):
        idx_left = i * res_x
        add_quad(idx_left + res_x, idx_left)
        idx_right = i * res_x + (res_x - 1)
        add_quad(idx_right, idx_right + res_x)

    faces_back_total = np.array(faces_back) + v_offset
    faces_solid_back = np.vstack([faces_back_total, faces_edges])

    mesh_front = trimesh.Trimesh(vertices=V_front, faces=faces_front, visual=trimesh.visual.TextureVisuals(uv=uvs_front))
    mesh_back_edges = trimesh.Trimesh(vertices=V_total, faces=faces_solid_back)

    return mesh_front, mesh_back_edges


def process(image_bytes: bytes, options: dict) -> bytes:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_orig = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
    if img_orig is None: return image_bytes
    
    diameter = options.get("diameter", "140")
    corner = options.get("corner", "pd")
    debug_mode = options.get("debug_grid", "off") == "on"

    h_o, w_o = img_orig.shape[:2]
    
    w_80, h_80 = int(w_o * 0.8), int(h_o * 0.8)
    img_80 = cv2.resize(img_orig, (w_80, h_80), interpolation=cv2.INTER_LANCZOS4)
    
    # 1. NAPRAWA TŁA DLA PNG
    # Jeśli plik ma kanał alfa, musimy go spłaszczyć na białym tle,
    # inaczej Pyrender zrobi z niego czarny klocek.
    if img_80.shape[2] == 4:
        alpha = img_80[:, :, 3:4] / 255.0
        rgb = img_80[:, :, :3]
        white_bg = np.ones_like(rgb) * 255
        img_solid = (rgb * alpha + white_bg * (1.0 - alpha)).astype(np.uint8)
    else:
        img_solid = img_80.copy()

    # 2. NAPRAWA DEBUG GRID
    # Rysujemy siatkę bezpośrednio na teksturze zdjęcia przed wysłaniem do silnika
    if debug_mode:
        grid_color = (0, 0, 255) # Czerwony
        step = 30
        for i in range(0, h_80, step):
            cv2.line(img_solid, (0, i), (w_80, i), grid_color, 2)
        for j in range(0, w_80, step):
            cv2.line(img_solid, (j, 0), (j, h_80), grid_color, 2)

    # 3. SILNIK 3D
    trimesh_front, trimesh_back = generate_3d_paper_model(w_80, h_80, diameter, corner)
    
    scene = pyrender.Scene(ambient_light=[0.5, 0.5, 0.5], bg_color=[0, 0, 0, 0])

    img_rgb = cv2.cvtColor(img_solid, cv2.COLOR_BGR2RGB)
    texture = pyrender.Texture(source=img_rgb, source_channels='RGB')
    mat_front = pyrender.MetallicRoughnessMaterial(
        baseColorTexture=texture,
        metallicFactor=0.0,
        roughnessFactor=0.9,
        doubleSided=False
    )
    pr_mesh_front = pyrender.Mesh.from_trimesh(trimesh_front, material=mat_front)
    scene.add(pr_mesh_front)

    mat_back = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[0.95, 0.95, 0.95, 1.0],
        metallicFactor=0.0,
        roughnessFactor=0.8,
        doubleSided=True
    )
    pr_mesh_back = pyrender.Mesh.from_trimesh(trimesh_back, material=mat_back)
    scene.add(pr_mesh_back)

    # 4. NAPRAWA PERSPEKTYWY (Kamera)
    # Zamiast płaskiej kamery ortograficznej, używamy kamery perspektywicznej.
    # Wymusza to naturalną deformację - to co bliżej obiektywu (wygięty róg) wydaje się większe.
    yfov = np.pi / 4.0 # 45 stopni
    camera = pyrender.PerspectiveCamera(yfov=yfov, aspectRatio=w_80/h_80)
    
    # Obliczenie idealnej odległości Z, aby zdjęcie mieściło się w kadrze
    camera_z = (h_80 / 2.0) / np.tan(yfov / 2.0)
    
    camera_pose = np.eye(4)
    camera_pose[0, 3] = w_80 / 2.0
    camera_pose[1, 3] = -h_80 / 2.0
    camera_pose[2, 3] = camera_z * 1.05 # Lekkie oddalenie dla marginesu
    scene.add(camera, pose=camera_pose)

    # Światło
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=5.0)
    light_pose = np.eye(4)
    light_pose[:3, :3] = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.866, 0.5],
        [0.0, -0.5, 0.866]
    ])
    scene.add(light, pose=light_pose)

    # Render
    renderer = pyrender.OffscreenRenderer(w_80, h_80)
    color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    renderer.delete()
    
    color = cv2.flip(color, 0)
    color_bgra = cv2.cvtColor(color, cv2.COLOR_RGBA2BGRA)

    # 5. KOMPOZYCJA KOŃCOWA
    final_canvas = np.ones((h_o, w_o, 3), dtype=np.uint8) * 255
    dx, dy = (w_o - w_80) // 2, (h_o - h_80) // 2
    roi = final_canvas[dy:dy+h_80, dx:dx+w_80]
    
    mask_alpha = color_bgra[:, :, 3]
    shadow_mask = cv2.GaussianBlur(mask_alpha, (41, 41), 0)
    shadow_f = (shadow_mask.astype(np.float32) / 255.0)[:, :, None]
    roi[:] = (roi * (1.0 - shadow_f * 0.4)).astype(np.uint8)
    
    fg_rgb = color_bgra[:, :, :3].astype(np.float32)
    fg_a = (color_bgra[:, :, 3:4].astype(np.float32) / 255.0)
    blended = (fg_rgb * fg_a + roi.astype(np.float32) * (1.0 - fg_a)).astype(np.uint8)
    final_canvas[dy:dy+h_80, dx:dx+w_80] = blended

    _, buffer = cv2.imencode(".png", final_canvas)
    return buffer.tobytes()