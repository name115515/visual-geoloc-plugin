/**
 * Fast, network-free checks for the standalone package contract and runtime
 * path resolution. Live MCP coverage lives in smoke.mjs.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
    PKG_ROOT,
    resolveDataDir,
    resolveLocatorRoot,
    resolvePythonPath,
} from '../lib/runtime.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const pkgRoot = path.resolve(__dirname, '..');

function withTempDir(fn) {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'dsh-geoloc-runtime-'));
    try {
        return fn(dir);
    } finally {
        fs.rmSync(dir, { recursive: true, force: true });
    }
}

test('manifest declares a self-contained DSH bundle with display metadata', () => {
    const pkg = JSON.parse(fs.readFileSync(path.join(pkgRoot, 'package.json'), 'utf8'));
    assert.equal(pkg.name, 'dsh-geoloc');
    assert.match(pkg.version, /^\d+\.\d+\.\d+$/);
    assert.equal(pkg.type, 'module');
    assert.equal(pkg.dsh?.bundle?.patch, './cordis.patch.yml');
    assert.equal(pkg.engines?.dsh, '^0.3.0-rc.3');
    assert.ok(pkg.files.includes('python'), 'files must ship the embedded Python core');
    assert.ok(pkg.files.includes('test'), 'files must ship the self-contained tests');
    assert.ok(pkg.files.includes('locale/*.json'));
    assert.ok(pkg.files.includes('icon.svg'));
    assert.equal(pkg.exports['./icon'], './icon.svg');
    assert.equal(pkg.exports['./locale/*.json'], './locale/*.json');

    for (const locale of ['en', 'zh']) {
        const messages = JSON.parse(
            fs.readFileSync(path.join(pkgRoot, 'locale', `${locale}.json`), 'utf8'),
        );
        assert.ok(messages.meta?.title, `${locale} title is required`);
        assert.ok(messages.meta?.description?.length > 40, `${locale} description is too short`);
        assert.equal(messages.meta?.detail, undefined, 'no detail image is declared');
    }

    const icon = fs.readFileSync(path.join(pkgRoot, 'icon.svg'));
    assert.ok(icon.length < 256 * 1024);
    assert.match(icon.toString('utf8'), /^<svg\b/);
});

test('default locator root is the package-embedded Python core', () => {
    assert.equal(PKG_ROOT, pkgRoot);
    const root = resolveLocatorRoot('', pkgRoot);
    assert.equal(root, path.join(pkgRoot, 'python'));
    assert.ok(fs.existsSync(path.join(root, 'geoloc_tool', 'mcp_server.py')));
});

test('explicit locatorRoot is validated and relative paths are resolved', () => {
    const custom = path.join(pkgRoot, 'python');
    assert.equal(resolveLocatorRoot(custom, pkgRoot), custom);

    withTempDir((tmp) => {
        assert.throws(
            () => resolveLocatorRoot(tmp, pkgRoot),
            /Invalid locatorRoot: .* does not contain geoloc_tool\/mcp_server\.py/,
        );
    });
});

test('an incomplete package fails instead of borrowing a parent checkout', () => {
    withTempDir((repo) => {
        const fakePkg = path.join(repo, 'plugins', 'dsh-geoloc');
        fs.mkdirSync(fakePkg, { recursive: true });
        // Make the old parent fallback target look valid; it must still be ignored.
        const sibling = path.join(repo, 'geoloc_tool');
        fs.mkdirSync(sibling, { recursive: true });
        fs.writeFileSync(path.join(sibling, 'mcp_server.py'), '# fake\n');

        assert.throws(
            () => resolveLocatorRoot('', fakePkg),
            /dsh-geoloc package is incomplete: embedded Python core is missing/,
        );
    });
});

test('dataDir expands home and relative paths and honors GEOLOC_DATA_DIR', () => {
    assert.equal(resolveDataDir('relative-data'), path.resolve('relative-data'));
    assert.equal(resolveDataDir('~/geoloc-test-data'), path.join(os.homedir(), 'geoloc-test-data'));

    const old = process.env.GEOLOC_DATA_DIR;
    try {
        process.env.GEOLOC_DATA_DIR = path.join('tmp', 'geoloc-env-data');
        assert.equal(resolveDataDir(''), path.resolve(process.env.GEOLOC_DATA_DIR));
    } finally {
        if (old === undefined) delete process.env.GEOLOC_DATA_DIR;
        else process.env.GEOLOC_DATA_DIR = old;
    }
});

test('invalid explicit Python settings fail fast with actionable diagnostics', () => {
    withTempDir((tmp) => {
        const missing = path.join(tmp, 'missing-python.exe');
        assert.throws(
            () => resolvePythonPath(missing, path.join(tmp, 'data')),
            /pythonPath does not point to an existing Python executable/,
        );

        const old = process.env.GEOLOC_PYTHON;
        try {
            process.env.GEOLOC_PYTHON = missing;
            assert.throws(
                () => resolvePythonPath('', path.join(tmp, 'data')),
                /GEOLOC_PYTHON does not point to an existing Python executable/,
            );
        } finally {
            if (old === undefined) delete process.env.GEOLOC_PYTHON;
            else process.env.GEOLOC_PYTHON = old;
        }
    });
});
