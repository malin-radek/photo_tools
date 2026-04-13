# Copilot Instructions - Background Remover API

CPU-only REST API for background removal with plugin-based effects using `rembg` + Flask + Gunicorn.

## High-Level Architecture

This is a **Flask-based REST API** for background removal with a **plugin-based effects system**. The core workflow:

1. **Core processing**: `rembg` AI models remove backgrounds (u2net, birefnet-general, isnet-general-use, u2net_human_seg)
2. **Post-processing effects**: ~15 plugins generate GIFs with animations, filters, or artistic effects
3. **Plugin system**: Each plugin in `plugins/` has:
   - `METADATA`: UI schema (options, labels, choices)
   - `is_available()`: Runtime availability check
   - `process(image_bytes, options)`: Effect logic

**Key files**:
- `app.py`: Flask routes, cache management, model selection
- `plugin_loader.py`: Dynamic plugin discovery and loading
- `plugins/*.py`: ~15 effect plugins (parallax 3D, neon glow, cartoon, silhouette, etc.)
- `plugin_utils.py`: Shared utilities (background preparation, PIL helpers)

**Plugins included**:
- `remove_background.py` - Core rembg integration
- `parallax_3d.py` - 3D parallax iPhone effect
- `neon_glow.py` - Color effects with aurora borealis
- `agif_pulsing.py`, `agif_rotation.py`, `agif_zoom.py` - AGIF animations
- `cartoon_effect.py` - Cartoon/comic book style
- `silhouette.py` - Silhouette extraction
- `pixel_art.py` - Pixel art effect
- `sketch_effect.py` - Sketch/drawing effect
- `chromatic_aberration.py` - RGB channel shift
- `depth_shadow.py` - Depth-based shadow
- `duotone_poster.py` - Two-color poster effect
- `holographic.py` - Holographic effect

## Critical: Python Cache Management

**Problem**: Python bytecode cache (`__pycache__`) causes stale code to run.

**When modifying plugins**:

1. Kill all Python processes first:
   ```powershell
   Get-Process python -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.Id -Force }
   ```

2. Clean cache recursively:
   ```powershell
   Get-ChildItem -Recurse -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
   Get-ChildItem -Recurse -Filter "*.pyc" | Remove-Item -Force -ErrorAction SilentlyContinue
   ```

3. Restart server and **always verify changes** via HTTP:
   ```powershell
   python app.py
   # Then in another shell:
   $resp = Invoke-RestMethod -Uri "http://localhost:5000/plugins"
   $resp.plugin_name.options | ConvertTo-Json
   ```

App enforces cache disabling via `PYTHONDONTWRITEBYTECODE=1` environment variable, but aggressive cleanup on startup is essential.

## Build, Test, and Lint Commands

**Run the server locally**:
```powershell
python app.py
```

**Run in Docker**:
```bash
docker compose up --build
# Accessible at http://localhost:8585 (mapped from container port 5000)
```

**Syntax check for Python files** (before restarting):
```powershell
python -m py_compile plugins/plugin_name.py
```

**No automated tests exist** — verification is manual via HTTP endpoints.

## API Endpoints

### `GET /health`
API health status.

```bash
curl http://localhost:5000/health
```

Response:
```json
{
  "status": "ok",
  "models": ["birefnet-general", "isnet-general-use", "u2net", "u2net_human_seg"],
  "default_model": "u2net"
}
```

### `GET /models`
List available rembg models.

```bash
curl http://localhost:5000/models
```

### `GET /plugins`
List all effect plugins with metadata and options. **Use this for verification after changes**.

```bash
curl http://localhost:5000/plugins | jq '.parallax_3d.options'
```

### `POST /remove-background`
Core background removal (uses `remove_background.py` plugin).

**Parameters (multipart/form-data)**:

| Field         | Type   | Required | Description                               |
|---------------|--------|----------|-------------------------------------------|
| `image`       | file   | ✅       | Image file (JPG, PNG, BMP, GIF, TIFF, WEBP) |
| `model`       | string | ❌       | AI model (default: `u2net`)               |
| `scale`       | int    | ❌       | Output scale: 20–100 (default: `100`)     |
| `return_json` | string | ❌       | `"1"` → JSON with base64 instead of PNG   |

**Examples**:

```bash
# Return PNG directly
curl -X POST http://localhost:5000/remove-background \
  -F "image=@photo.jpg" \
  --output result.png

# With specific model and scale
curl -X POST http://localhost:5000/remove-background \
  -F "image=@photo.jpg" \
  -F "model=birefnet-general" \
  -F "scale=80" \
  --output result.png

# JSON response with base64
curl -X POST http://localhost:5000/remove-background \
  -F "image=@photo.jpg" \
  -F "return_json=1"
```

**JSON Response** (when `return_json=1`):
```json
{
  "image_base64": "<base64 PNG>",
  "format": "png",
  "model": "u2net",
  "scale": 100,
  "elapsed_s": 2.34
}
```

**Response Headers** (PNG return):
- `X-Elapsed-Seconds` – processing time
- `X-Model` – model used

### `POST /process`
Apply effect plugins to an image.

**Parameters (multipart/form-data)**:

| Field   | Type   | Description                    |
|---------|--------|--------------------------------|
| `image` | file   | Input image                    |
| `plugin_id` | string | Plugin ID (from `/plugins`) |
| `options` | JSON   | Plugin options (see metadata)   |

Example:
```bash
curl -X POST http://localhost:5000/process \
  -F "image=@photo.jpg" \
  -F "plugin_id=parallax_3d" \
  -F 'options={"model":"u2net","frames":"12","speed":"100","parallax_intensity":"0.1","object_zoom":"3"}'
```

## Available Models

| Model              | Quality          | Speed  | Description              |
|--------------------|------------------|--------|--------------------------|
| `birefnet-general` | ⭐⭐⭐⭐⭐       | Slow   | Best quality             |
| `isnet-general-use`| ⭐⭐⭐⭐         | Medium | High quality             |
| `u2net`            | ⭐⭐⭐           | Fast   | Default, good balance    |
| `u2net_human_seg`  | ⭐⭐⭐⭐         | Fast   | Optimized for people     |

## Environment Variables

| Variable        | Default       | Description                      |
|-----------------|---------------|----------------------------------|
| `DEFAULT_MODEL` | `u2net`       | Model when parameter not provided |
| `DEFAULT_PLUGIN`| `remove_background` | Plugin when not specified |
| `MAX_UPLOAD_MB` | `20`          | Max upload size in MB            |
| `PORT`          | `5000`        | Listening port                   |
| `U2NET_HOME`    | `/app/models` | Model cache directory            |

## Python Client Example

```python
import requests

# Simple background removal
with open("photo.jpg", "rb") as f:
    resp = requests.post(
        "http://localhost:5000/remove-background",
        files={"image": ("photo.jpg", f, "image/jpeg")},
        data={"model": "u2net", "scale": "100"},
    )

resp.raise_for_status()
with open("result.png", "wb") as out:
    out.write(resp.content)

# Apply effect plugin
with open("photo.jpg", "rb") as f:
    resp = requests.post(
        "http://localhost:5000/process",
        files={"image": ("photo.jpg", f, "image/jpeg")},
        data={
            "plugin_id": "parallax_3d",
            "options": '{"model":"u2net","frames":"12","speed":"100"}'
        },
    )
```

## Testing Endpoints

Use these commands to verify the API is working:

```powershell
# Health check
$r = Invoke-RestMethod -Uri "http://localhost:5000/health"
$r | ConvertTo-Json

# List plugins
$r = Invoke-RestMethod -Uri "http://localhost:5000/plugins"
$r.parallax_3d.options | ConvertTo-Json

# List models
$r = Invoke-RestMethod -Uri "http://localhost:5000/models"
$r | ConvertTo-Json
```

## Configuration & Environment

**Python cache environment** (set automatically in `app.py` lines 10-11):
```python
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
```

**Docker environment** (in Dockerfile):
```dockerfile
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
```

**Runtime configuration** (in `docker-compose.yml` or environment):

| Variable         | Default              | Description                      |
|------------------|----------------------|----------------------------------|
| `DEFAULT_MODEL`  | `u2net`              | Model when parameter not provided |
| `DEFAULT_PLUGIN` | `remove_background`  | Plugin when not specified |
| `MAX_UPLOAD_MB`  | `20`                 | Max upload size in MB            |
| `PORT`           | `5000`               | Listening port                   |
| `U2NET_HOME`     | `/app/models`        | Model cache directory (persistent volumes) |

## Key Conventions

### Plugin Structure

Every plugin **must** export:

```python
METADATA = {
    "id": "unique_id",
    "name": "Display Name",
    "description": "What it does",
    "version": "1.0.0",
    "options": {
        "option_key": {
            "type": "select",  # or "text", "number", "checkbox"
            "label": "UI Label",
            "choices": {"val": "Label", ...},
            "default": "val",
        }
    }
}

def is_available() -> bool:
    """Runtime check (e.g., library installed)."""
    return _AVAILABLE

def process(image_bytes: bytes, options: dict) -> bytes:
    """Core processing. Return bytes (PNG or GIF)."""
    value = options.get("key", METADATA["options"]["key"]["default"])
    # Process image...
    return output_bytes
```

**Always retrieve options with defaults from METADATA**, never hardcode:
```python
# ✓ Correct
model = options.get("model", METADATA["options"]["model"]["default"])

# ✗ Wrong
model = options.get("model", "u2net")  # Hardcoded default
```

### Animation (GIF) Performance Pattern

For multi-frame GIFs, **do NOT call `prepare_background()` in the loop**:

```python
# ✗ Wrong — prepare_background() has cv2.inpaint (2-5s), × num_frames = 40-100s total
for i in range(num_frames):
    frame = create_frame(...)
    bg = prepare_background(...)  # SLOW
    frames.append(bg)

# ✓ Correct — call once, reuse
bg = prepare_background(...)  # 2-5s, once!
for i in range(num_frames):
    frame = create_frame(...)
    bg_frame = bg.copy()  # Shallow copy, fast
    bg_frame.paste(frame, mask=alpha_mask)
    frames.append(bg_frame)
```

**Why?** `prepare_background()` contains `cv2.inpaint()` (2-5s each). If 20 frames × inpaint = 40-100s total! One inpaint outside loop = ~3-5 seconds for 20 frames.

**Checklist for animations**:
- [ ] `prepare_background()` OUTSIDE the `for i in range(num_frames)` loop
- [ ] Inside loop: `bg_frame = bg.copy()` + frame operations
- [ ] Test: 20-frame GIF should take ~3-5s, not 40+ seconds

### Aurora Borealis Effect (neon_glow plugin)

Multi-color aura around foreground object with wave animation:

```python
# Multicolored aurora around foreground
# Use in neon_glow: animation="aurora"

# Aurora parameters:
# - Area: alpha_mask -5% (erosion) to +5% (dilation)
# - Effect: multicolor RGB cycling (cyan→magenta→green)
# - Animation: moving waves + Perlin-like noise for naturalness
# - Foreground: UNCHANGED (RGB only)
# - Performance: ~3.2s for 8-frame GIF
```

**Important**: Aurora does NOT change foreground RGB — only adds RGBA layer around it!

### Repository Structure

```
remove_bg/
├── app.py                    (Flask app + cache cleanup)
├── plugin_loader.py          (Dynamic plugin loading)
├── plugin_utils.py           (Shared: prepare_background, PIL helpers)
├── plugins/                  (15 effect plugins)
│   ├── remove_background.py  (Core: uses rembg)
│   ├── parallax_3d.py        (3D animation)
│   ├── neon_glow.py          (Color effects)
│   └── ...
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── README.md
├── DEVELOPER_GUIDE.md        (Polish developer notes)
├── .github/copilot-instructions.md
└── models/                   (rembg model cache, gitignored)
```

Never place debug files in root. Use `tests/` or `docs/` for those.

### Verification Workflow

After any plugin change:

1. **Syntax check**: `python -m py_compile plugins/plugin_name.py`
2. **Kill + clean**: Stop Python, remove `__pycache__`
3. **Restart**: `python app.py`
4. **HTTP verify**: Check `/plugins` endpoint to confirm changes are visible
5. **Only then report done** — HTTP verification is the **only** reliable proof

### Commit Messages

Format with component prefix:
```
[component] brief description

Detailed explanation if needed.

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>
```

Example:
```
[plugins] Add object_zoom option to parallax_3d

Added configurable zoom (0-5%) for foreground object.
- New "object_zoom" option in METADATA
- Controlled via sine wave
- Default: 3%

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>
```

### Session Documentation

After significant changes, update `plan.md` in session state at:
```
C:\Users\new Radek\.copilot\session-state\{session_id}\plan.md
```

Format:
```markdown
## Changes
- [x] Added object_zoom to parallax_3d (0-5%)
- [x] Extended AGIF frames (4, 8, 16, 20, 24, 50, 75, 100)
- [x] Fixed cache management in app.py and plugin_loader.py

## Status
✓ All changes verified at http://localhost:5000/plugins
✓ Cache automatically cleaned on startup
```

## Quick Reference

**Restart with cache cleanup** (single command):
```powershell
Get-Process python -EA SilentlyContinue | ForEach-Object { Stop-Process -Id $_.Id -Force }; Start-Sleep 1; gci -Recurse -Filter "__pycache__" | rm -Recurse -Force -EA SilentlyContinue; python app.py
```

**Test plugin changes**:
```powershell
$r = Invoke-RestMethod -Uri "http://localhost:5000/plugins"
$r.parallax_3d.options | ConvertTo-Json
```

**Check all plugins loaded**:
```powershell
$r = Invoke-RestMethod -Uri "http://localhost:5000/plugins"
$r | Get-Member -Type NoteProperty | Select-Object Name
```

**Health check**:
```bash
curl http://localhost:5000/health
```

**Docker logs** (if running in Docker):
```bash
docker compose logs -f background-remover
```

**Kill only Python processes** (if needed separately):
```powershell
Get-Process python -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.Id -Force }
```

**Check cache status** (should be empty after cleanup):
```powershell
Get-ChildItem -Recurse -Filter "__pycache__"  # Should return nothing
```

## MCP Server Configuration

For interactive testing and debugging, enable the **Python REPL MCP server**:

```json
// In copilot-setup-steps.yml or your MCP config
{
  "name": "python_repl",
  "type": "builtin"
}
```

This allows:
- Testing PIL/OpenCV image processing logic directly
- Quick plugin syntax validation
- Interactive exploration of `rembg` models
- Debugging animation frame generation

Example usage:
```python
from PIL import Image
import numpy as np

# Test image loading
img = Image.open("test.jpg")
print(f"Size: {img.size}, Mode: {img.mode}")

# Test numpy operations
arr = np.array(img)
print(f"Shape: {arr.shape}")
```

## Notes

- Python cache problem solved via `importlib.invalidate_caches()` + `sys.path_importer_cache.clear()`
- Plugin loader always invalidates cache before loading
- API always returns fresh metadata due to `PYTHONDONTWRITEBYTECODE=1`
- HTTP verification is the only reliable method to confirm code changes
