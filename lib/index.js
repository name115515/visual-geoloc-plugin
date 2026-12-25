/**
 * dsh-geoloc: Standalone visual geo-localization plugin for DeepSeek Harness (Cordis).
 * Registers 10 native tools backed by an embedded Python MCP stdio core
 * with zero hardcoded paths and automatic lightweight venv bootstrapping.
 * @module dsh-geoloc
 */
import path from 'node:path';
import Schema from '@deepseek-ai/schemastery';
import { defineTool } from '@deepseek-ai/dsh-tools';
import { PythonMcpBridge } from './bridge.js';
import { HarnessVlmProxy, createHarnessSelectionResolver } from './harness-vlm.js';
import { resolveDataDir } from './runtime.js';

/** Cordis plugin name used by loader diagnostics. */
export const name = 'geoloc';

/** Required host services before `apply` runs. */
export const inject = ['tools', 'systemPrompt'];

const SETTINGS_FIELDS = ['defaultUseExif', 'defaultUsePlonk', 'defaultMode', 'enableL3'];

function live(schema) {
    const candidate = schema;
    return typeof candidate.volatile === 'function' ? candidate.volatile() : schema;
}

export const Config = Schema.object({
    pythonPath: Schema.string()
        .default('')
        .description('Optional explicit Python path. Leave empty to auto-discover or bootstrap a managed venv under dataDir.'),
    locatorRoot: Schema.string()
        .default('')
        .description('Optional path containing geoloc_tool. Leave empty to use the plugin-embedded ./python core. Must contain geoloc_tool/mcp_server.py when set.'),
    dataDir: Schema.string()
        .default('')
        .description('Optional directory for the managed venv, satellite tile cache, and HF cache. Supports ~ and relative paths (default ~/.dsh-geoloc).'),
    defaultUseExif: live(
        Schema.boolean()
            .default(true)
            .description('Allow L0 EXIF GPS shortcut by default in geoloc_locate_image.'),
    ),
    defaultUsePlonk: live(
        Schema.boolean()
            .default(true)
            .description('Enable optional PLONK-YFCC L1 cross-paradigm consensus and antipodal safeguard when installed.'),
    ),
    defaultMode: live(
        Schema.union(['auto', 'local', 'vlm', 'hybrid'])
            .default('auto')
            .description('Default mode for geoloc_locate_image: auto | local | vlm (standalone, no local GeoCLIP/OCR) | hybrid (force GeoCLIP+OCR+VLM).'),
    ),
    enableL3: live(
        Schema.boolean()
            .default(true)
            .description('Enable L3 overhead satellite/streetview verification on low-confidence VLM results.'),
    ),
    promptGuidance: Schema.boolean()
        .default(true)
        .description('Register the concise system-prompt guidance section.'),
    promptOrder: Schema.number()
        .default(155)
        .description('Order of the guidance section within the assembled system prompt.'),
    toolTimeoutMs: Schema.number()
        .default(180_000)
        .description('Per-call timeout (ms) for Python MCP tool execution.'),
    useHarnessVlm: Schema.boolean()
        .default(true)
        .description('When VLM_API_KEY and VLM_MODEL are not both set, use the configured Harness model for VLM calls. Set false to require external VLM environment variables.'),
    vlmProvider: Schema.string()
        .default('')
        .description('Optional Harness provider override for VLM. Must be set together with vlmModel; empty uses the deployment default model.'),
    vlmModel: Schema.string()
        .default('')
        .description('Optional Harness model override for VLM. Must be set together with vlmProvider; empty uses the deployment default model.'),
    vlmReasoningEffort: Schema.string()
        .default('')
        .description('Optional reasoning effort override for Harness VLM; empty inherits the Harness default model selection.'),
});

function plainConfig(config) {
    const out = { ...(config || {}) };
    for (const field of SETTINGS_FIELDS) {
        const value = out[field];
        if (typeof value === 'object' && value !== null && !Array.isArray(value) && typeof value.get === 'function') {
            out[field] = value.get();
        }
    }
    if (!['auto', 'local', 'vlm', 'hybrid'].includes(out.defaultMode)) out.defaultMode = 'auto';
    if (typeof out.defaultUseExif !== 'boolean') out.defaultUseExif = true;
    if (typeof out.defaultUsePlonk !== 'boolean') out.defaultUsePlonk = true;
    if (typeof out.enableL3 !== 'boolean') out.enableL3 = true;
    const timeout = Number(out.toolTimeoutMs);
    out.toolTimeoutMs = Number.isFinite(timeout) && timeout > 0 ? timeout : 180_000;
    out.useHarnessVlm = out.useHarnessVlm !== false;
    out.vlmProvider = String(out.vlmProvider || '').trim();
    out.vlmModel = String(out.vlmModel || '').trim();
    out.vlmReasoningEffort = String(out.vlmReasoningEffort || '').trim();
    return out;
}

const ANY_JSON_SCHEMA = { type: 'object', additionalProperties: true };

const GUIDANCE_TEXT = [
    '### Visual Geo-localization (`dsh-geoloc` v0.5.1)',
    '- Call `geoloc_runtime_status` if unsure whether local GeoCLIP/PLONK-YFCC/RapidOCR or `VLM_API_KEY` are available.',
    '- Workflow: start with `geoloc_exif_inspect` (L0) unless the user asks for a blind/no-EXIF test.',
    '- For standard requests, call `geoloc_locate_image` (modes: `auto` default L1 GeoCLIP+optional PLONK-YFCC consensus fastpath+fallback, `local` no VLM, `vlm` standalone zero local load, `hybrid` force L1+OCR+VLM).',
    '- For ambiguous cases, CN hot cities, pure nature, or compressed/blurred photos, call `geoloc_plonk_locate` alongside `geoloc_geoclip_locate`, `geoloc_ocr_extract`, `geoloc_geocode_place`, `geoloc_fetch_satellite`, and optional `geoloc_fetch_streetview`.',
    '- For distant road signs/banners, call `geoloc_crop_zoom(image_path, [x1, y1, x2, y2])` on demand for visual/VLM inspection; do NOT blindly feed zoomed crops into rule-based geocoding.',
    '- Calibration & safeguard: rely on `calibrated_prob_25km` (GeoCLIP T=1.4293) and cross-model consensus (<=50km), never raw `top1_prob_raw`. Treat cross-hemisphere disagreement (>4000km) between GeoCLIP and PLONK-YFCC as uncertain and inspect both hypotheses.',
    '- Privacy boundary: use only for research, open datasets, landmarks, and authorized photos; do not expose private residences or non-public addresses.',
].join('\n');

function renderJson(_args, value) {
    return [{ type: 'text', text: JSON.stringify(value, null, 2) }];
}

/**
 * Mount the `dsh-geoloc` plugin.
 * @param ctx - Cordis context with `tools` and `systemPrompt`.
 * @param config - schemastery-validated configuration.
 */
export function apply(ctx, config) {
    const resolved = plainConfig(config);
    const resolvedDataDir = resolveDataDir(resolved.dataDir);
    const envOverrides = {};
    const bridge = new PythonMcpBridge({
        pythonPath: resolved.pythonPath,
        locatorRoot: resolved.locatorRoot,
        dataDir: resolvedDataDir,
        defaultTimeoutMs: resolved.toolTimeoutMs,
        env: envOverrides,
    });

    let harnessProxy = null;
    let harnessSetup = null;
    let disposed = false;
    const getService = (serviceName) => (
        typeof ctx.get === 'function' ? ctx.get(serviceName) : ctx[serviceName]
    );

    // Explicit external VLM_* variables keep priority. Otherwise keep the
    // current Harness model route as the default VLM backend.
    const ensureHarnessVlm = () => {
        if (harnessSetup) return harnessSetup;
        harnessSetup = (async () => {
            if ((process.env.VLM_API_KEY || '').trim() && (process.env.VLM_MODEL || '').trim()) return;
            if (!resolved.useHarnessVlm) return;
            let proxy = null;
            try {
                proxy = new HarnessVlmProxy({
                    llm: getService('llm'),
                    attachments: getService('attachments'),
                    resolveSelection: createHarnessSelectionResolver(ctx, resolved),
                    discoveryFile: path.join(resolvedDataDir, 'harness-vlm.json'),
                });
                const env = await proxy.start();
                if (disposed) {
                    proxy.close();
                    return;
                }
                Object.assign(envOverrides, env);
                harnessProxy = proxy;
            } catch (err) {
                proxy?.close();
                process.stderr.write(
                    `[dsh-geoloc] Harness VLM fallback unavailable: ${err?.message ?? err}\n`,
                );
            }
        })();
        return harnessSetup;
    };

    const releaseResources = () => {
        disposed = true;
        harnessProxy?.close();
        harnessProxy = null;
        bridge.close();
    };
    // Cordis owns this cleanup: ctx.effect runs it on plugin unload/recompose.
    // A raw ctx.on('dispose') listener was not reliably invoked by live reload.
    if (typeof ctx.effect === 'function') {
        ctx.effect(() => releaseResources, 'dsh-geoloc: MCP bridge and Harness VLM proxy');
    } else if (typeof ctx.on === 'function') {
        ctx.on('dispose', releaseResources);
    }

    const call = async (toolName, args, exec) => {
        await ensureHarnessVlm();
        return bridge.callTool(toolName, args, {
            signal: exec?.signal,
            timeoutMs: resolved.toolTimeoutMs,
        });
    };

    ctx.tools.register(defineTool({
        name: 'geoloc_runtime_status',
        description: 'Inspect available local engines (GeoCLIP/RapidOCR), configured API keys (booleans only), managed Python runtime and cache directories, and the optional local-engine install command.',
        parameters: {},
        output: { schema: ANY_JSON_SCHEMA, render: renderJson },
        timeoutMs: 30_000,
        isConcurrencySafe: () => true,
        presentCall: () => ({ card: 'generic', title: 'GeoLoc runtime status', kind: 'read', rawInput: '' }),
        execute: (_args, exec) => call('geoloc_runtime_status', {}, exec),
    }));

    ctx.tools.register(defineTool({
        name: 'geoloc_exif_inspect',
        description: 'L0: Inspect an image file for EXIF camera/timestamp metadata and WGS-84 GPS coordinates.',
        parameters: {
            image_path: { type: 'string', required: true, description: 'Path to the image file.' },
        },
        output: { schema: ANY_JSON_SCHEMA, render: renderJson },
        timeoutMs: 30_000,
        isConcurrencySafe: () => true,
        presentCall: (args) => ({ card: 'generic', title: `EXIF ${args.image_path}`, kind: 'read', rawInput: args.image_path }),
        execute: (args, exec) => call('geoloc_exif_inspect', { image_path: args.image_path }, exec),
    }));

    ctx.tools.register(defineTool({
        name: 'geoloc_geoclip_locate',
        description: 'L1: EXIF-stripped local GeoCLIP retrieval with 25km region probability aggregation and temperature scaling (T=1.4293).',
        parameters: {
            image_path: { type: 'string', required: true, description: 'Path to the image file.' },
            top_k: { type: 'integer', description: 'Number of spatially deduplicated candidates (default 5).' },
            temperature: { type: 'number', description: 'Temperature scaling parameter (default 1.4293).' },
        },
        output: { schema: ANY_JSON_SCHEMA, render: renderJson },
        timeoutMs: resolved.toolTimeoutMs,
        isConcurrencySafe: () => false,
        presentCall: (args) => ({ card: 'generic', title: `GeoCLIP ${args.image_path}`, kind: 'execute', rawInput: args.image_path }),
        execute: (args, exec) => call('geoloc_geoclip_locate', args, exec),
    }));

    ctx.tools.register(defineTool({
        name: 'geoloc_plonk_locate',
        description: 'L1 (optional): EXIF-stripped generative PLONK-YFCC (DINOv2-L/14-reg + spherical Riemannian Flow Matching, K=64). Strong on CN hot cities, pure nature, and compressed/blurred photos.',
        parameters: {
            image_path: { type: 'string', required: true, description: 'Path to the image file.' },
            top_k: { type: 'integer', description: 'Number of spatially deduplicated KDE modes (default 5).' },
            num_particles: { type: 'integer', description: 'Number of spherical particles (default 64, range 4..256).' },
            num_steps: { type: 'integer', description: 'ODE integration steps (default 32, range 4..100).' },
            seed: { type: 'integer', description: 'Deterministic random seed (default 2026).' },
        },
        output: { schema: ANY_JSON_SCHEMA, render: renderJson },
        timeoutMs: resolved.toolTimeoutMs,
        isConcurrencySafe: () => false,
        presentCall: (args) => ({ card: 'generic', title: `PLONK-YFCC ${args.image_path}`, kind: 'execute', rawInput: args.image_path }),
        execute: (args, exec) => call('geoloc_plonk_locate', args, exec),
    }));

    ctx.tools.register(defineTool({
        name: 'geoloc_crop_zoom',
        description: 'On-demand forensic crop & bicubic zoom tool (GeoVista-inspired) for VLM or human inspection of distant road signs, plates, or banners. Pure Pillow, EXIF-stripped.',
        parameters: {
            image_path: { type: 'string', required: true, description: 'Path to the image file.' },
            box: {
                type: 'array',
                items: { type: 'number' },
                required: true,
                description: 'Normalized crop box [x1, y1, x2, y2] in 0..1.',
            },
            min_long_edge: { type: 'integer', description: 'Upscale target minimum long edge in pixels (default 960, max 2048).' },
            run_ocr: { type: 'boolean', description: 'Optionally run RapidOCR on the zoomed crop (default false).' },
            ocr_min_score: { type: 'number', description: 'Minimum OCR confidence when run_ocr=true (default 0.50).' },
        },
        output: { schema: ANY_JSON_SCHEMA, render: renderJson },
        timeoutMs: 60_000,
        isConcurrencySafe: () => true,
        presentCall: (args) => ({ card: 'generic', title: `CropZoom ${args.image_path}`, kind: 'read', rawInput: JSON.stringify(args.box) }),
        execute: (args, exec) => call('geoloc_crop_zoom', args, exec),
    }));

    ctx.tools.register(defineTool({
        name: 'geoloc_ocr_extract',
        description: 'L1.5: Extract visible text from an image using local RapidOCR (preserves long banners), ranked by bbox area * score.',
        parameters: {
            image_path: { type: 'string', required: true, description: 'Path to the image file.' },
            min_score: { type: 'number', description: 'Minimum OCR confidence (default 0.55).' },
            max_items: { type: 'integer', description: 'Maximum text items (default 12).' },
        },
        output: { schema: ANY_JSON_SCHEMA, render: renderJson },
        timeoutMs: resolved.toolTimeoutMs,
        isConcurrencySafe: () => false,
        presentCall: (args) => ({ card: 'generic', title: `OCR ${args.image_path}`, kind: 'execute', rawInput: args.image_path }),
        execute: (args, exec) => call('geoloc_ocr_extract', args, exec),
    }));

    ctx.tools.register(defineTool({
        name: 'geoloc_geocode_place',
        description: 'Geocode a place name/station/street via free OSM Photon (or Amap when AMAP_API_KEY is set for Chinese queries). Converts GCJ-02 to WGS-84.',
        parameters: {
            query: { type: 'string', required: true, description: 'Place name or street query.' },
            bias_lat: { type: 'number', description: 'Optional prior latitude (WGS-84).' },
            bias_lon: { type: 'number', description: 'Optional prior longitude (WGS-84).' },
            max_dist_km: { type: 'number', description: 'Optional distance gate in km.' },
            limit: { type: 'integer', description: 'Max results (default 3).' },
            provider: { type: 'string', description: 'auto | photon | amap' },
        },
        output: { schema: ANY_JSON_SCHEMA, render: renderJson },
        timeoutMs: 30_000,
        isConcurrencySafe: () => true,
        presentCall: (args) => ({ card: 'generic', title: `Geocode ${args.query}`, kind: 'fetch', rawInput: args.query }),
        execute: (args, exec) => call('geoloc_geocode_place', args, exec),
    }));

    ctx.tools.register(defineTool({
        name: 'geoloc_fetch_satellite',
        description: 'Fetch a keyless Esri World Imagery overhead satellite mosaic (default 3x3 tiles) with a red crosshair at (lat, lon).',
        parameters: {
            lat: { type: 'number', required: true, description: 'Latitude (WGS-84).' },
            lon: { type: 'number', required: true, description: 'Longitude (WGS-84).' },
            zoom: { type: 'integer', description: 'Tile zoom level (default 16).' },
            grid: { type: 'integer', description: 'Odd tile grid size: 1, 3, or 5 (default 3).' },
        },
        output: { schema: ANY_JSON_SCHEMA, render: renderJson },
        timeoutMs: 60_000,
        isConcurrencySafe: () => true,
        presentCall: (args) => ({ card: 'generic', title: `Satellite (${args.lat}, ${args.lon})`, kind: 'fetch', rawInput: `${args.lat},${args.lon}` }),
        execute: (args, exec) => call('geoloc_fetch_satellite', args, exec),
    }));

    ctx.tools.register(defineTool({
        name: 'geoloc_fetch_streetview',
        description: 'Fetch nearest open street-view photo via Mapillary Graph API v4 (returns available=false when MAPILLARY_ACCESS_TOKEN is unset).',
        parameters: {
            lat: { type: 'number', required: true, description: 'Latitude (WGS-84).' },
            lon: { type: 'number', required: true, description: 'Longitude (WGS-84).' },
            radius_m: { type: 'integer', description: 'Search radius in meters (default 500).' },
        },
        output: { schema: ANY_JSON_SCHEMA, render: renderJson },
        timeoutMs: 30_000,
        isConcurrencySafe: () => true,
        presentCall: (args) => ({ card: 'generic', title: `StreetView (${args.lat}, ${args.lon})`, kind: 'fetch', rawInput: `${args.lat},${args.lon}` }),
        execute: (args, exec) => call('geoloc_fetch_streetview', args, exec),
    }));

    ctx.tools.register(defineTool({
        name: 'geoloc_locate_image',
        description: 'Run the full 4-stage visual geo-localization funnel: L0 EXIF -> L1 calibrated GeoCLIP (+ optional PLONK-YFCC consensus & antipodal safeguard) -> L1.5 RapidOCR -> L2 VLM/local fallback -> optional L3 satellite verification.',
        parameters: {
            image_path: { type: 'string', required: true, description: 'Path to the image file.' },
            use_exif: { type: 'boolean', description: 'Allow L0 EXIF GPS shortcut when present.' },
            use_plonk: { type: 'boolean', description: 'Enable optional PLONK-YFCC L1 consensus + antipodal safeguard when installed.' },
            mode: { type: 'string', description: 'auto | local | vlm (standalone, no local load) | hybrid (force L1+OCR+VLM)' },
            enable_l3: { type: 'boolean', description: 'Enable L3 satellite/streetview verification.' },
            attach_satellite: { type: 'boolean', description: 'Always fetch satellite view for final Top-1.' },
            top_k: { type: 'integer', description: 'Number of GeoCLIP/PLONK candidates (default 5).' },
        },
        output: { schema: ANY_JSON_SCHEMA, render: renderJson },
        timeoutMs: resolved.toolTimeoutMs,
        isConcurrencySafe: () => false,
        presentCall: (args) => ({ card: 'generic', title: `Locate ${args.image_path}`, kind: 'execute', rawInput: args.image_path }),
        execute: (args, exec) => {
            const current = plainConfig(config);
            return call('geoloc_locate_image', {
                image_path: args.image_path,
                use_exif: args.use_exif ?? current.defaultUseExif,
                use_plonk: args.use_plonk ?? current.defaultUsePlonk,
                mode: args.mode ?? current.defaultMode,
                enable_l3: args.enable_l3 ?? current.enableL3,
                attach_satellite: args.attach_satellite ?? false,
                top_k: args.top_k ?? 5,
            }, exec);
        },
    }));

    if (resolved.promptGuidance && ctx.systemPrompt?.section) {
        ctx.systemPrompt.section({
            name: 'tool:geoloc',
            order: resolved.promptOrder,
            text: GUIDANCE_TEXT,
        });
    }
}
