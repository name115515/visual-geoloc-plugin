# visual-geoloc-plugin (`dsh-geoloc` & `geoloc-tool`)

Self-contained visual geo-localization plugin repository bundling a **single canonical Python MCP core** (`python/geoloc_tool/`), ready to install directly as:

1. **DeepSeek Harness (DSH) Plugin** (`dsh-geoloc`, `package.json` at repo root — supports `github:` repo install & update checking)
2. **Antigravity Standalone Plugin** (`geoloc-tool`, `plugin.json` + `mcp_config.json` at repo root)
3. **Python CLI / MCP Server / Local Web Map Workbench** (`visual-geoloc-tool` via `pyproject.toml`)

> 🔬 Research benchmark code, dataset manifests (`v1` `n=40` / `v2` `n=120`), and evaluation scripts live in the companion repository: **[name115515/visual-geoloc-bench](https://github.com/name115515/visual-geoloc-bench)**.

---

## Architecture: 4-Stage Funnel & 4 Orthogonal Modes

```text
Input Image
  ├─ L0 EXIF inspection (optional shortcut; blind mode strips all metadata)
  ├─ [mode=vlm] Skip local GeoCLIP/OCR ───────────┐
  ├─ L1 Calibrated GeoCLIP retrieval              │
  │    └─ 25 km region aggregation + T=1.4293     │
  │       (>=0.80 fastpath)                       │
  ├─ L1.5 Local RapidOCR (no length truncation)   │
  ├─ L2 Multimodal reasoning (VLM or local) ◄─────┘
  │    ├─ With VLM_API_KEY: Top-3 hypotheses
  │    └─ Local fallback: OCR cleanup + geocoding + POI filtering + 15 km spatial consensus
  └─ L3 Low-confidence (<0.65) satellite / street-view verification (keyless Esri + optional Mapillary)
```

| Mode | Path Behavior | Loads Local GeoCLIP / RapidOCR? | Without `VLM_API_KEY` |
| --- | --- | --- | --- |
| `auto` (default) | L0 → L1 fastpath → L1.5 OCR → L2 VLM or local → L3 | As needed | Falls back to local OCR + geocoding |
| `local` | L0 → L1 fastpath → L1.5 OCR → L2 local OCR + geocoding | Yes | Works offline (never calls VLM) |
| `vlm` | L0 → **Pure-image L2 VLM** → low-conf L3 | **No (0 calls)** | Raises error explicitly |
| `hybrid` | L0 → L1 (**no fastpath**) → L1.5 OCR → L2 fused VLM → L3 | Yes | Falls back to local with note |

All plugin hosts expose the same **8 tools**: `geoloc_runtime_status`, `geoloc_exif_inspect`, `geoloc_geoclip_locate`, `geoloc_ocr_extract`, `geoloc_geocode_place`, `geoloc_fetch_satellite`, `geoloc_fetch_streetview`, and `geoloc_locate_image`.

---

## 1. DeepSeek Harness (DSH) Plugin

Requires DSH `^0.3.0-rc.3`, Node.js `>=22.0.0`, and Python `>=3.10` (with PyPI access on first call unless `pythonPath` / `GEOLOC_PYTHON` is provided). On first tool use, a lightweight managed venv (`Pillow`, `numpy`, `requests`) is created automatically under `~/.dsh-geoloc/venv`.

**Install directly from GitHub repository (supports DSH update checks):**

```powershell
dsh plugin --profile desktop add github:name115515/visual-geoloc-plugin
dsh plugin --profile headless add github:name115515/visual-geoloc-plugin
```

**Install from GitHub Release tarball (v0.4.0):**

```powershell
dsh plugin --profile desktop add https://github.com/name115515/visual-geoloc-plugin/releases/download/v0.4.0/dsh-geoloc-0.4.0.tgz
dsh plugin --profile headless add https://github.com/name115515/visual-geoloc-plugin/releases/download/v0.4.0/dsh-geoloc-0.4.0.tgz
```

**Install from a local tarball or checkout:**

```powershell
npm pack --pack-destination ./dist
dsh plugin --profile desktop add file:<absolute-path>/dist/dsh-geoloc-0.4.0.tgz
# or
dsh plugin --profile desktop add file:<absolute-path>/visual-geoloc-plugin
```

**Optional `cordis.patch.yml` overrides:**

```yaml
- id: geoloc
  config:
    pythonPath: ""        # optional validated Python; empty uses managed ~/.dsh-geoloc/venv
    locatorRoot: ""       # optional core dir; empty uses embedded ./python
    dataDir: ""           # optional data dir (~ and relative paths supported)
    defaultUseExif: true
    defaultMode: auto     # auto | local | vlm | hybrid
    enableL3: true
    promptGuidance: true
    promptOrder: 155
    toolTimeoutMs: 180000
```

---

## 2. Antigravity Standalone Plugin

Zero hardcoded paths; `scripts/launcher.mjs` auto-bootstraps a lightweight venv inside `${PLUGIN_DATA}/venv` on first start.

```powershell
git clone https://github.com/name115515/visual-geoloc-plugin "$env:USERPROFILE\.gemini\config\plugins\geoloc-tool"
```

To update later:

```powershell
git -C "$env:USERPROFILE\.gemini\config\plugins\geoloc-tool" pull
```

Then enable or manage it in Antigravity Customizations / Plugins.

---

## 3. Python CLI, MCP Server & Local Web Workbench

```bash
pip install "git+https://github.com/name115515/visual-geoloc-plugin.git"
# Or with optional local vision (GeoCLIP + RapidOCR) and Web UI (FastAPI + Leaflet):
pip install --no-cache-dir -e ".[all,dev]"
```

```bash
geoloc my_photo.jpg --mode local --satellite
geoloc my_photo.jpg --ignore-exif --mode vlm --json
geoloc-web    # opens http://127.0.0.1:8765 (loopback only)
```

---

## Optional Environment Variables

| Variable | Purpose | Notes |
| --- | --- | --- |
| `VLM_API_KEY` / `VLM_BASE_URL` / `VLM_MODEL` | OpenAI-compatible VLM for L2/L3 | Never hardcode secrets |
| `AMAP_API_KEY` | Amap geocoding for Chinese queries (`GCJ-02 → WGS-84`) | Free OSM Photon is used if unset |
| `MAPILLARY_ACCESS_TOKEN` | Street-view photo lookup via Mapillary | Gracefully returns `available=false` if unset |
| `GEOLOC_PYTHON` | Override managed Python interpreter | Validated for Python `>=3.10` and core deps |
| `GEOLOC_DATA_DIR` / `GEOLOC_CACHE_DIR` / `HF_HOME` | Override data/cache/model directories | Defaults under `~/.dsh-geoloc` or `${PLUGIN_DATA}` |

---

## Verification

```powershell
# JS syntax & DSH plugin tests
node --check lib/runtime.js
node --check lib/bridge.js
node --check lib/index.js
node --check scripts/launcher.mjs
node test/runtime.test.mjs
node test/smoke.mjs
npm pack --dry-run

# Python core / pipeline / MCP / Web unit tests (no GPU, no network)
python -m unittest discover -s tests -t . -v
```

---

## Privacy & License

- Licensed under the [MIT License](./LICENSE).
- Local web workbench binds exclusively to `127.0.0.1`.
- Intended strictly for research, open datasets, landmarks, and user-authorized images. **Do not** use this tool to track individuals, expose private residences, or locate non-public facilities.
