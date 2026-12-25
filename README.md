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
  │    ├─ DSH default: configured Harness model (or external VLM_API_KEY)
  │    └─ Local fallback: OCR cleanup + geocoding + POI filtering + 15 km spatial consensus
  └─ L3 Low-confidence (<0.65) satellite / street-view verification (keyless Esri + optional Mapillary)
```

| Mode | Path Behavior | Loads Local GeoCLIP / RapidOCR? | Without external VLM env |
| --- | --- | --- | --- |
| `auto` (default) | L0 → L1 fastpath → L1.5 OCR → L2 VLM or local → L3 | As needed | Uses Harness VLM when available, otherwise local OCR + geocoding |
| `local` | L0 → L1 fastpath → L1.5 OCR → L2 local OCR + geocoding | Yes | Works offline (never calls VLM) |
| `vlm` | L0 → **Pure-image L2 VLM** → low-conf L3 | **No (0 calls)** | Uses the Harness model by default; raises an explicit error if neither Harness nor external VLM is available |
| `hybrid` | L0 → L1 (**no fastpath**) → L1.5 OCR → L2 fused VLM → L3 | Yes | Falls back to local with note |

All plugin hosts expose the same **10 tools**: `geoloc_runtime_status`, `geoloc_exif_inspect`, `geoloc_geoclip_locate`, `geoloc_plonk_locate` (optional PLONK-YFCC spherical flow matching), `geoloc_crop_zoom` (on-demand forensic zoom for VLM/human inspection), `geoloc_ocr_extract`, `geoloc_geocode_place`, `geoloc_fetch_satellite`, `geoloc_fetch_streetview`, and `geoloc_locate_image`.

### What's New in v0.5.1

- **Harness model as default VLM backend (DSH plugin)**: When `VLM_API_KEY` and `VLM_MODEL` are not both set, the plugin starts a loopback-only OpenAI-compatible adapter and routes L2/L3 VLM calls through `ctx.llm` using the configured Harness model. No second API key is needed. `VLM_API_KEY` + `VLM_MODEL` still take precedence when explicitly set; `vlmProvider` / `vlmModel` can override the Harness route.
- **Web workbench shares the Harness VLM route**: while the DSH plugin is active, it publishes a token-protected loopback endpoint in `${dataDir}/harness-vlm.json`; `geoloc-web` and CLI processes using the same `GEOLOC_DATA_DIR` verify it via `/health` and can use the Harness model without extra VLM configuration. The discovery file is removed on plugin unload; when DSH is not running, standalone Web/CLI still need external `VLM_*` variables.
- **Web workbench overlap fix**: evidence sections no longer shrink into each other when candidates and logs are long; the page now stacks cleanly on narrow screens (≤980 px) and mobile.
- **UI updates for the configured local environment**: `/api/health` now reports version v0.5.1 and the same live runtime state.

### What's New in v0.5.0 (Backed by `visual-geoloc-bench` V2, `n = 120`)

- **Optional `PLONK-YFCC` L1 Engine (`geoloc_plonk_locate`)**: DINOv2-L/14-reg + Riemannian Flow Matching on $\mathcal{S}^2$ (`K=64` particles in a single backbone pass, ~1.30 GB disk / ~1.34 GB VRAM, ~232 ms on RTX 5060). Boosts China hot cities `Acc@25` (`25% -> 45%`), pure nature (`20% -> 40%`), and stays flat under compression/blur.
- **Cross-Paradigm L1 Consensus & Antipodal Safeguard**: When GeoCLIP and PLONK-YFCC agree within `50 km`, combines them via spherical weighted centroid + Noisy-OR probability (`L1_consensus_fastpath`). On cross-hemisphere disagreement (`> 4000 km`), blocks wide-spread PLONK outliers from overwriting GeoCLIP and keeps both hypotheses visible.
- **On-Demand Forensic Crop-Zoom (`geoloc_crop_zoom`)**: Pure-Pillow normalized-box cropping & bicubic upscaling (EXIF-stripped) for VLM/human reading of distant signs — deliberately NOT wired into blind rule-based geocoding.

#### Verified `v0.4.0 → v0.5.0` Upgrade Benchmark (`dataset_v2`, `n = 120`, RTX 5060, zero EXIF)

| Version / Model | Median km | P90 km | `Acc@25` (`95% CI`) | `Acc@200` | `Top10@25` | `ECE` (5-bin) | `Spearman ρ` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.4.0` (`m4_local`, GeoCLIP + OCR) | 181.5 | 1917.4 | 32.5% [24.2, 40.8] | 51.7% | 51.7% | **0.0348** | 0.6103 |
| `PLONK-YFCC` alone (`K=64`) | 253.1 | 2132.9 | 38.3% [30.0, 46.7] | 46.7% | 47.5% | 0.0809 | 0.6867 |
| **`v0.5.0` (`plugin`, GeoCLIP + PLONK + OCR)** | **123.8** | **1685.8** | **42.5% [33.3, 51.7]** | **53.3%** | **56.7%** | 0.0468 | **0.6972** |

- Paired significance vs `v0.4.0`: **McNemar `Acc@25` `+13 vs +1` (`p = 0.00183`)**; wins across every tier (`T1: 60.0% → 66.7%`, `T2: 33.3% → 43.3%`, `T3: 16.7% → 20.0%`, `T4: 20.0% → 40.0%`) and region (`Global_Hot: 60.0% → 72.5%`, `CN_Hot: 25.0% → 40.0%` median `489.6 → 123.1 km`, `CN_NonHot: 12.5% → 15.0%`).
- Consensus fastpath (`n = 120`): `23/120 (19.2%)` routed via `L1_consensus_fastpath` at **`91.3% Acc@25`** (median **`0.5 km`**); on the aligned `n = 40` Gemini subset, saves **`22.5%` (9/40)** calls while keeping `Acc@25 = 77.5%`, median **`0.68 km`**, and `Acc@750 = 100.0%`.
- Antipodal safeguard confirmed on real outliers: `v2_005` (Yulong Snow Mountain, PLONK `18,279 km`) held at `199.6 km`; `v2_068` (Qilian Mountains, PLONK `18,490 km`) held at `1,013.5 km`; `v2_012` (Beijing Haidian) rescued `7,041.1 km → 5.5 km`.

---

## 1. DeepSeek Harness (DSH) Plugin

Requires DSH `^0.3.0-rc.3`, Node.js `>=22.0.0`, and Python `>=3.10` (with PyPI access on first call unless `pythonPath` / `GEOLOC_PYTHON` is provided). On first tool use, a lightweight managed venv (`Pillow`, `numpy`, `requests`) is created automatically under `~/.dsh-geoloc/venv`.

**Install directly from GitHub repository (supports DSH update checks):**

```powershell
dsh plugin --profile desktop add github:name115515/visual-geoloc-plugin
dsh plugin --profile headless add github:name115515/visual-geoloc-plugin
```

**Install from GitHub Release tarball (v0.5.1):**

```powershell
dsh plugin --profile desktop add https://github.com/name115515/visual-geoloc-plugin/releases/download/v0.5.1/dsh-geoloc-0.5.1.tgz
dsh plugin --profile headless add https://github.com/name115515/visual-geoloc-plugin/releases/download/v0.5.1/dsh-geoloc-0.5.1.tgz
```

**Install from a local tarball or checkout:**

```powershell
npm pack --pack-destination ./dist
dsh plugin --profile desktop add file:<absolute-path>/dist/dsh-geoloc-0.5.1.tgz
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
    useHarnessVlm: true       # default: use the configured Harness model when external VLM env is absent
    vlmProvider: ""           # optional Harness provider override; set with vlmModel
    vlmModel: ""              # optional Harness model override (must accept image input)
    vlmReasoningEffort: ""    # optional effort override; empty inherits the default model selection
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
# Optional PLONK-YFCC L1 engine (install diff-plonk with --no-deps to avoid downgrading numpy/scipy):
pip install --no-cache-dir --disable-pip-version-check "scipy>=1.15" geoopt geos torchdiffeq einops accelerate
pip install --no-cache-dir --disable-pip-version-check --no-deps diff-plonk

geoloc my_photo.jpg --mode local --satellite
geoloc my_photo.jpg --no-plonk --mode local
geoloc my_photo.jpg --ignore-exif --mode vlm --json
geoloc-web    # opens http://127.0.0.1:8765 (loopback only)
```

---

## Optional Environment Variables

| Variable | Purpose | Notes |
| --- | --- | --- |
| `VLM_API_KEY` / `VLM_BASE_URL` / `VLM_MODEL` | External OpenAI-compatible VLM; DSH plugin uses the Harness model by default and treats a complete external trio as an explicit override | Never hardcode secrets. Standalone CLI/Web still use these variables directly. |
| `AMAP_API_KEY` | Amap geocoding for Chinese queries (`GCJ-02 → WGS-84`) | Free OSM Photon is used if unset |
| `MAPILLARY_ACCESS_TOKEN` | Street-view photo lookup via Mapillary | Gracefully returns `available=false` if unset |
| `GEOLOC_PYTHON` | Override managed Python interpreter | Validated for Python `>=3.10` and core deps |
| `GEOLOC_DATA_DIR` / `GEOLOC_CACHE_DIR` / `HF_HOME` / `TORCH_HOME` | Override data/cache/model directories | Defaults under `~/.dsh-geoloc` or `${PLUGIN_DATA}` |

---

## Verification

```powershell
# JS syntax & DSH plugin tests
node --check lib/runtime.js
node --check lib/bridge.js
node --check lib/index.js
node --check lib/harness-vlm.js
node --check scripts/launcher.mjs
node test/runtime.test.mjs
node test/harness-vlm.test.mjs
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
