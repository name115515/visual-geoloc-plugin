---
name: visual-geoloc
description: Locate photos reliably using the standalone geoloc MCP tools (L0 EXIF check -> L1 calibrated GeoCLIP + optional PLONK-YFCC consensus -> L1.5 RapidOCR -> L2 geocoding/VLM reasoning -> L3 Esri satellite/streetview verification + on-demand forensic crop-zoom). Use when the user asks where a photo was taken, wants to inspect EXIF GPS, verify candidate coordinates on satellite imagery, zoom in on distant signs, check runtime capabilities, or run blind visual geo-localization tests.
---

# Visual Geo-localization Workflow (v0.5.0)

Follow the evidence-driven 4-stage funnel calibrated on `visual-geoloc-bench` V2 (`n = 120`):

1. **Optional runtime check (`geoloc_runtime_status`)**
   - In a fresh standalone install, call `geoloc_runtime_status` to check `geoclip_available`, `plonk_available`, `ocr_available`, `torch_home`, and `vlm_configured` / `amap_configured` / `mapillary_configured`.
   - If optional local engines are not installed in the lightweight venv, you can still inspect EXIF, zoom/crop images (`geoloc_crop_zoom`), geocode clues, fetch Esri satellite imagery, or run `mode="vlm"` directly when `VLM_API_KEY` + `VLM_MODEL` are configured.
2. **L0 EXIF first (`geoloc_exif_inspect`)**
   - Always check EXIF/GPS first unless the user asks for a blind/no-EXIF test.
   - If `has_gps` is true (and blind mode is not requested), report the WGS-84 coordinates and optionally call `geoloc_fetch_satellite` to confirm the overhead view.
3. **One-shot funnel vs step-by-step detective mode**
   - For standard requests, call `geoloc_locate_image(image_path, use_exif=..., use_plonk=True, mode="auto")`.
     - `mode` options: `auto` (default L1 consensus fastpath + VLM or local fallback), `local` (zero VLM), `vlm` (standalone pure VLM after L0, zero local load), `hybrid` (skip L1 fastpath and force L1+OCR+VLM fusion).
   - For hard/ambiguous photos, combine the atomic tools manually:
     - `geoloc_geoclip_locate` -> check `calibrated_prob_25km` (T=1.4293). Never trust raw `top1_prob_raw` alone.
     - `geoloc_plonk_locate` -> generative spherical flow matching (DINOv2-L/14-reg, K=64 particles in one backbone pass). Strongly outperforms GeoCLIP on China hot cities, pure nature, and compressed/blurred photos; check `plonk_prob_25km` and `plonk_spread_km`.
     - **Consensus & antipodal safeguard**: when GeoCLIP and PLONK-YFCC agree within `50 km`, the cross-paradigm consensus fastpath is highly reliable. When they disagree by `> 4000 km` (cross-hemisphere), inspect BOTH candidates — PLONK can occasionally drift to antipodal regions on featureless snow/clouds.
     - `geoloc_crop_zoom(image_path, [x1, y1, x2, y2])` -> **on-demand forensic zoom** (GeoVista-inspired) when you spot distant road signs, license plates, or building plaques. Visually inspect the zoomed crop; do **not** blindly feed zoomed crops into rule-based geocoding (V2 ablation showed blind rule-based CropZoom slows latency 4.9x and adds false positives).
     - `geoloc_ocr_extract` -> read full banners, station names, street signs without length truncation.
     - `geoloc_geocode_place` -> geocode clean place names (filter out restaurants when querying streets; prefer 15 km multi-sign spatial consensus).
     - `geoloc_fetch_satellite` -> fetch a keyless Esri 3x3 overhead mosaic (red crosshair) for the top 2–3 competing candidates and visually inspect roofs, roads, bridges, and coastlines.
     - `geoloc_fetch_streetview` -> optional Mapillary check (gracefully degrades when `MAPILLARY_ACCESS_TOKEN` is unset).
4. **Output honesty & privacy**
   - Always report coordinates with an explicit uncertainty radius (e.g., `±10 km` vs `±200 km`) and the decisive clues/evidence paths.
   - For generic/unidentifiable scenes (plain forest, night sky, indoor wall), give a broad region or state that it is underdetermined rather than fabricating a pinpoint address.
   - **Privacy boundary**: Use only for research, open datasets, landmarks, and user-authorized images. Never assist in doxxing private residences or disclosing non-public addresses.
