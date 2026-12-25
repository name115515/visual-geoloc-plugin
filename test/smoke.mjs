/**
 * Self-contained live smoke test for the standalone DSH plugin.
 *
 * It creates its own no-EXIF PNG fixture and an isolated data directory, so
 * it never reads `dataset/images` or a repository-local `.venv`.
 * The first run bootstraps a managed venv and therefore needs Python 3.10+
 * and network access to PyPI, unless GEOLOC_PYTHON points at a provisioned
 * interpreter. Set GEOLOC_TEST_DATA_DIR to reuse a data directory across runs.
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { PythonMcpBridge } from '../lib/bridge.js';
import { resolveLocatorRoot } from '../lib/runtime.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const pkgRoot = path.resolve(__dirname, '..');
const tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'dsh-geoloc-smoke-'));
const externalDataDir = (process.env.GEOLOC_TEST_DATA_DIR || '').trim();
const dataDir = externalDataDir ? path.resolve(externalDataDir) : path.join(tempRoot, 'data');
let bridge;

try {
    // 1. Validate the standalone bundle and embedded core.
    const pkg = JSON.parse(fs.readFileSync(path.join(pkgRoot, 'package.json'), 'utf8'));
    assert.equal(pkg.name, 'dsh-geoloc');
    assert.equal(pkg.dsh?.bundle?.patch, './cordis.patch.yml');
    assert.ok(pkg.files.includes('python'));
    const resolvedRoot = resolveLocatorRoot('', pkgRoot);
    assert.equal(resolvedRoot, path.join(pkgRoot, 'python'));
    assert.ok(fs.existsSync(path.join(resolvedRoot, 'geoloc_tool', 'mcp_server.py')));

    const patchText = fs.readFileSync(path.join(pkgRoot, 'cordis.patch.yml'), 'utf8');
    assert.match(patchText, /id:\s*geoloc/);
    assert.match(patchText, /name:\s*dsh-geoloc/);
    console.log('[OK] manifest, embedded Python core, and cordis.patch.yml validated');

    // 2. Create a valid 64x64 PNG without EXIF/GPS (large enough for crop-zoom testing).
    const imagePath = path.join(tempRoot, 'no-exif.png');
    fs.writeFileSync(
        imagePath,
        Buffer.from(
            'iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAgElEQVR4nNXOQREAIAzAsFI1SEQishCxB9coyNrnUiZxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEidxEufvwNQDG4AB6EF9yU4AAAAASUVORK5CYII=',
            'base64',
        ),
    );

    // 3. Start the embedded MCP server through the same bridge used by the plugin.
    bridge = new PythonMcpBridge({ dataDir, defaultTimeoutMs: 30_000 });
    const status = await bridge.callTool('geoloc_runtime_status', {});
    assert.equal(typeof status.version, 'string');
    assert.deepEqual(status.modes, ['auto', 'local', 'vlm', 'hybrid']);
    assert.equal(typeof status.geoclip_available, 'boolean');
    assert.equal(typeof status.plonk_available, 'boolean');
    assert.equal(typeof status.ocr_available, 'boolean');
    assert.equal(typeof status.vlm_configured, 'boolean');
    assert.ok(path.isAbsolute(status.cache_dir));
    assert.ok(path.isAbsolute(status.hf_home));
    assert.ok(path.isAbsolute(status.torch_home));
    if (!process.env.GEOLOC_PYTHON && !process.env.GEOLOC_CACHE_DIR && !process.env.HF_HOME) {
        assert.equal(path.resolve(status.python), path.resolve(
            process.platform === 'win32'
                ? path.join(dataDir, 'venv', 'Scripts', 'python.exe')
                : path.join(dataDir, 'venv', 'bin', 'python'),
        ));
        assert.equal(path.resolve(status.cache_dir), path.join(dataDir, 'cache'));
        assert.equal(path.resolve(status.hf_home), path.join(dataDir, 'hf_cache'));
        assert.equal(path.resolve(status.torch_home), path.join(dataDir, 'torch_cache'));
    }
    console.log('[OK] geoloc_runtime_status:', JSON.stringify({
        version: status.version,
        python: status.python,
        geoclip_available: status.geoclip_available,
        plonk_available: status.plonk_available,
        ocr_available: status.ocr_available,
        modes: status.modes,
    }));

    const info = await bridge.callTool('geoloc_exif_inspect', { image_path: imagePath });
    assert.equal(info.has_gps, false);
    assert.equal(typeof info.has_exif, 'boolean');
    console.log('[OK] geoloc_exif_inspect on generated no-EXIF PNG:', JSON.stringify(info));

    const zoomed = await bridge.callTool('geoloc_crop_zoom', {
        image_path: imagePath,
        box: [0.1, 0.1, 0.8, 0.8],
        min_long_edge: 128,
    });
    assert.equal(zoomed.available, true);
    assert.equal(zoomed.exif_stripped, true);
    assert.ok(fs.existsSync(zoomed.path));
    await assert.rejects(
        () => bridge.callTool('geoloc_crop_zoom', { image_path: imagePath, box: [0.8, 0.1, 0.2, 0.8] }),
        /box/,
    );
    console.log('[OK] geoloc_crop_zoom valid & error paths verified');

    // 4. A tool-level error must surface cleanly and leave the server reusable.
    await assert.rejects(
        () => bridge.callTool('geoloc_exif_inspect', { image_path: 'does_not_exist_123.jpg' }),
        /找不到图片文件/,
    );
    console.log('[OK] MCP tool error handling verified');

    const info2 = await bridge.callTool('geoloc_exif_inspect', { image_path: imagePath });
    assert.equal(info2.has_gps, false);
    console.log('[OK] persistent MCP server survived a tool error');

    // 5. A pre-aborted call must not send work to the server.
    const controller = new AbortController();
    controller.abort();
    await assert.rejects(
        () => bridge.callTool('geoloc_runtime_status', {}, { signal: controller.signal }),
        /aborted/,
    );
    const afterAbort = await bridge.callTool('geoloc_runtime_status', {});
    assert.equal(typeof afterAbort.version, 'string');
    console.log('[OK] cancellation path leaves the bridge usable');
} finally {
    bridge?.close();
    // Give the MCP server a moment to observe stdin EOF before removing temp files.
    await new Promise((resolve) => setTimeout(resolve, 300));
    fs.rmSync(tempRoot, { recursive: true, force: true });
}

console.log('ALL DSH GEOLOC SMOKE TESTS PASSED');
