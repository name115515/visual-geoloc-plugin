---
name: visual-geoloc
description: Locate photos reliably using the standalone geoloc MCP tools (L0 EXIF check -> L1 calibrated GeoCLIP -> L1.5 RapidOCR -> L2 geocoding/VLM reasoning -> L3 Esri satellite/streetview verification). Use when the user asks where a photo was taken, wants to inspect EXIF GPS, verify candidate coordinates on satellite imagery, check runtime capabilities, or run blind visual geo-localization tests.
---

# Visual Geo-localization Workflow

Follow the evidence-driven 4-stage funnel calibrated on `visual-geoloc-bench`:

1. **Optional runtime check (`geoloc_runtime_status`)**
   - In a fresh standalone install, call `geoloc_runtime_status` if you need to know whether local GeoCLIP / RapidOCR or `VLM_API_KEY` / `AMAP_API_KEY` / `MAPILLARY_ACCESS_TOKEN` are ready.
   - If local GeoCLIP/RapidOCR are not installed in the lightweight venv, you can still inspect EXIF, geocode clues, fetch Esri satellite imagery, or run `mode="vlm"` directly when `VLM_API_KEY` + `VLM_MODEL` are configured.
2. **L0 EXIF first (`geoloc_exif_inspect`)**
   - Always check EXIF/GPS first unless the user asks for a blind/no-EXIF test.
   - If `has_gps` is true (and blind mode is not requested), report the WGS-84 coordinates and optionally call `geoloc_fetch_satellite` to confirm the overhead view.
3. **One-shot funnel vs step-by-step detective mode**
   - For standard requests, call `geoloc_locate_image(image_path, use_exif=..., mode="auto")`.
     - `mode` options: `auto` (default L1 fastpath + VLM or local fallback), `local` (zero VLM), `vlm` (standalone pure VLM after L0, zero local GeoCLIP/OCR loading), `hybrid` (skip L1 fastpath and force GeoCLIP+OCR+VLM fusion).
   - For hard/ambiguous photos, combine the atomic tools manually:
     - `geoloc_geoclip_locate` -> check `calibrated_prob_25km` (T=1.4293).
       - If `calibrated_prob_25km >= 0.80`, GeoCLIP is strongly calibrated (10/10 on benchmark fastpath).
       - Never trust raw `top1_prob_raw` alone (dense cities dilute single-point Softmax probability to ~1%).
       - Do **not** blindly trust GeoCLIP in non-famous regions of China (70% gallery coverage miss in benchmark).
     - `geoloc_ocr_extract` -> read full banners, station names, street signs, and phone/address clues without length truncation.
     - `geoloc_geocode_place` -> geocode clean place names (filter out truncated fragments like `"SON ST"` and restaurant false positives when querying streets; prefer cross-street/multi-sign spatial consensus within 15 km when multiple signs appear).
     - `geoloc_fetch_satellite` -> fetch a keyless Esri 3x3 overhead mosaic (red crosshair) for the top 2–3 competing candidates and visually inspect roof shapes, roads, bridges, and coastlines.
     - `geoloc_fetch_streetview` -> optional Mapillary check (gracefully degrades when `MAPILLARY_ACCESS_TOKEN` is unset).
4. **Output honesty & privacy**
   - Always report coordinates with an explicit uncertainty radius (e.g., `±10 km` vs `±200 km`) and the decisive clues/evidence paths.
   - For generic/unidentifiable scenes (plain forest, night sky, indoor wall), give a broad region or state that it is underdetermined rather than fabricating a pinpoint address.
   - **Privacy boundary**: Use only for research, open datasets, landmarks, and user-authorized images. Never assist in doxxing private residences or disclosing non-public addresses.
