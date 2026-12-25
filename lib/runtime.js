/**
 * Self-contained Python runtime resolver and managed-venv bootstrapper for
 * `dsh-geoloc`.
 *
 * Resolution rules:
 * - The embedded `./python` core is the only default; never climb into a
 *   parent checkout or reuse a repository-local `.venv`.
 * - Explicit paths are validated and fail with actionable diagnostics instead
 *   of silently falling through to another interpreter.
 * - Managed environments live under `dataDir` (default `~/.dsh-geoloc`) and
 *   are created lazily on the first tool call.
 * @module dsh-geoloc/runtime
 */
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
export const PKG_ROOT = path.resolve(__dirname, '..');

function readPackageVersion() {
    try {
        const pkg = JSON.parse(fs.readFileSync(path.join(PKG_ROOT, 'package.json'), 'utf8'));
        return typeof pkg.version === 'string' && pkg.version ? pkg.version : '0.0.0';
    } catch {
        return '0.0.0';
    }
}

/** Version reported to the embedded MCP server during initialize. */
export const PKG_VERSION = readPackageVersion();

export const CORE_DEPS = Object.freeze([
    'Pillow>=10.0',
    'numpy>=1.23,<3',
    'requests>=2.28',
]);
const READY_MARKER = '.geoloc_core_ready';
const MIN_PYTHON_MINOR = 10;
const VENV_TIMEOUT_MS = 120_000;
const PIP_TIMEOUT_MS = 300_000;
const LOCK_STALE_MS = 10 * 60_000;
const LOCK_WAIT_MS = 360_000;
const STDERR_TAIL_CHARS = 1_600;

function expandHome(value) {
    const raw = String(value ?? '').trim();
    if (!raw) return '';
    if (raw === '~') return os.homedir();
    if (raw.startsWith('~/') || raw.startsWith('~\\')) {
        return path.join(os.homedir(), raw.slice(2));
    }
    return raw;
}

function isFile(filePath) {
    try {
        return fs.statSync(filePath).isFile();
    } catch {
        return false;
    }
}

function tailText(value, maxChars = STDERR_TAIL_CHARS) {
    const text = String(value ?? '').trim();
    return text.length > maxChars ? `...${text.slice(-maxChars)}` : text;
}

function formatFailure(label, result) {
    const parts = [];
    if (result.error) parts.push(result.error.message);
    if (result.status != null && result.status !== 0) parts.push(`exit=${result.status}`);
    if (result.signal) parts.push(`signal=${result.signal}`);
    const detail = tailText(`${result.stdout ?? ''}\n${result.stderr ?? ''}`);
    return `${label} failed (${parts.join(', ') || 'unknown error'})${detail ? `: ${detail}` : ''}`;
}

/** Default persistent plugin data directory. */
export function defaultDataDir() {
    const configured = expandHome(process.env.GEOLOC_DATA_DIR || '');
    return path.resolve(configured || path.join(os.homedir(), '.dsh-geoloc'));
}

/** Resolve an optional `dataDir` config value, expanding `~` and relative paths. */
export function resolveDataDir(configDataDir = '') {
    const configured = expandHome(configDataDir);
    return configured ? path.resolve(configured) : defaultDataDir();
}

/**
 * Resolve the directory containing `geoloc_tool`.
 * Defaults strictly to the package-embedded Python core.
 */
export function resolveLocatorRoot(configRoot = '', pkgRoot = PKG_ROOT) {
    const explicit = String(configRoot || '').trim();
    const embedded = path.resolve(pkgRoot, 'python');
    const root = explicit ? path.resolve(expandHome(explicit)) : embedded;
    const server = path.join(root, 'geoloc_tool', 'mcp_server.py');

    if (!isFile(server)) {
        if (explicit) {
            throw new Error(
                `Invalid locatorRoot: ${root} does not contain geoloc_tool/mcp_server.py. `
                + 'Point locatorRoot at a directory containing the geoloc_tool package or leave it empty.',
            );
        }
        throw new Error(
            `dsh-geoloc package is incomplete: embedded Python core is missing (${server}). `
            + 'Reinstall the plugin package instead of copying only its JavaScript files.',
        );
    }
    return root;
}

function venvPythonPath(venvDir) {
    return process.platform === 'win32'
        ? path.join(venvDir, 'Scripts', 'python.exe')
        : path.join(venvDir, 'bin', 'python');
}

function canImportCore(pythonBin) {
    try {
        const res = spawnSync(
            pythonBin,
            ['-c', 'import PIL, numpy, requests'],
            { stdio: 'ignore', windowsHide: true, timeout: 20_000 },
        );
        return !res.error && res.status === 0;
    } catch {
        return false;
    }
}

function probePython(cmd, prefix = []) {
    try {
        const res = spawnSync(
            cmd,
            [
                ...prefix,
                '-c',
                'import json, sys; print(json.dumps({"version": f"{sys.version_info[0]}.{sys.version_info[1]}", "executable": sys.executable}))',
            ],
            {
                encoding: 'utf8',
                stdio: ['ignore', 'pipe', 'ignore'],
                windowsHide: true,
                timeout: 15_000,
            },
        );
        if (res.error || res.status !== 0 || !res.stdout) return null;
        const line = res.stdout.trim().split(/\r?\n/).pop() || '';
        const info = JSON.parse(line);
        const [major, minor] = String(info.version).split('.').map(Number);
        if (major !== 3 || !Number.isFinite(minor) || minor < MIN_PYTHON_MINOR || minor > 12) return null;
        const exePath = String(info.executable || '').trim();
        if (!exePath) return null;
        if (process.platform === 'win32' && exePath.toLowerCase().includes('windowsapps')) return null;
        return {
            cmd,
            prefix,
            exePath,
            version: `${major}.${minor}`,
        };
    } catch {
        return null;
    }
}

function probeSystemPython() {
    const candidates = process.platform === 'win32'
        ? [
            ['py', ['-3.11']],
            ['py', ['-3.12']],
            ['py', ['-3.10']],
            ['py', ['-3']],
            ['python3', []],
            ['python', []],
        ]
        : [
            ['python3.11', []],
            ['python3.12', []],
            ['python3.10', []],
            ['python3', []],
            ['python', []],
        ];

    for (const [cmd, prefix] of candidates) {
        const probed = probePython(cmd, prefix);
        if (probed) return probed;
    }
    return null;
}

function validateExplicitPython(value, label, hint) {
    const raw = expandHome(value);
    const pathLike = path.isAbsolute(raw) || raw.includes('/') || raw.includes('\\');
    const candidate = pathLike ? path.resolve(raw) : raw;
    if (pathLike && !isFile(candidate)) {
        throw new Error(`${label} does not point to an existing Python executable: ${candidate}. ${hint}`);
    }

    const probed = probePython(candidate);
    if (!probed) {
        throw new Error(
            `${label} is not a usable Python 3.${MIN_PYTHON_MINOR}+ interpreter: ${candidate}. ${hint}`,
        );
    }
    if (!canImportCore(probed.exePath)) {
        throw new Error(
            `${label} (${probed.exePath}) is missing required core packages Pillow, numpy, or requests. `
            + `Install them into that environment or leave the setting empty to use the managed venv. ${hint}`,
        );
    }
    return probed.exePath;
}

function runCapture(cmd, args, timeoutMs) {
    const res = spawnSync(cmd, args, {
        encoding: 'utf8',
        stdio: ['ignore', 'pipe', 'pipe'],
        windowsHide: true,
        timeout: timeoutMs,
    });
    const output = tailText(`${res.stdout ?? ''}\n${res.stderr ?? ''}`, 4_000);
    if (output) process.stderr.write(`${output}\n`);
    return res;
}

function sleepSync(ms) {
    const signal = new Int32Array(new SharedArrayBuffer(4));
    Atomics.wait(signal, 0, 0, ms);
}

function acquireBootstrapLock(lockDir) {
    const startedAt = Date.now();
    for (;;) {
        try {
            fs.mkdirSync(lockDir);
            fs.writeFileSync(
                path.join(lockDir, 'owner.json'),
                JSON.stringify({ pid: process.pid, startedAt: new Date().toISOString() }),
                'utf8',
            );
            return () => {
                try {
                    fs.rmSync(lockDir, { recursive: true, force: true });
                } catch {
                    // A stale-lock cleanup may have removed it already.
                }
            };
        } catch (err) {
            if (err?.code !== 'EEXIST') {
                throw new Error(`Cannot create bootstrap lock ${lockDir}: ${err.message}`);
            }
        }

        let stale = false;
        try {
            stale = Date.now() - fs.statSync(lockDir).mtimeMs > LOCK_STALE_MS;
        } catch {
            continue; // Lock disappeared between mkdir and stat.
        }
        if (stale) {
            try {
                fs.rmSync(lockDir, { recursive: true, force: true });
            } catch {
                // Another waiter may have removed it first.
            }
            continue;
        }
        if (Date.now() - startedAt > LOCK_WAIT_MS) {
            throw new Error(
                `Timed out waiting for another dsh-geoloc process to finish bootstrapping (${lockDir}). `
                + 'Remove the stale lock directory if no bootstrap process is running.',
            );
        }
        sleepSync(250);
    }
}

function writeReadyMarker(venvDir, pythonBin) {
    const marker = path.join(venvDir, READY_MARKER);
    const tmp = path.join(venvDir, `${READY_MARKER}.${process.pid}.tmp`);
    try {
        fs.writeFileSync(
            tmp,
            JSON.stringify({
                installedAt: new Date().toISOString(),
                python: pythonBin,
                dependencies: CORE_DEPS,
                nodeVersion: process.version,
            }) + '\n',
            'utf8',
        );
        fs.renameSync(tmp, marker);
    } catch {
        // The marker is informational; actual readiness is checked by importing.
        try {
            fs.rmSync(tmp, { force: true });
        } catch {
            // ignore
        }
    }
}

function bootstrapManagedVenv(dataDir) {
    const normalizedDataDir = path.resolve(expandHome(dataDir));
    try {
        fs.mkdirSync(normalizedDataDir, { recursive: true });
    } catch (err) {
        throw new Error(
            `Cannot create dsh-geoloc data directory ${normalizedDataDir}: ${err.message}. `
            + 'Set the plugin dataDir (or GEOLOC_DATA_DIR) to a writable path.',
        );
    }

    const venvDir = path.join(normalizedDataDir, 'venv');
    const vpy = venvPythonPath(venvDir);
    if (isFile(vpy) && canImportCore(vpy)) {
        writeReadyMarker(venvDir, vpy);
        return vpy;
    }

    const release = acquireBootstrapLock(path.join(normalizedDataDir, '.bootstrap.lock'));
    try {
        // Another process may have completed the bootstrap while we waited.
        if (isFile(vpy) && canImportCore(vpy)) {
            writeReadyMarker(venvDir, vpy);
            return vpy;
        }

        const sysPy = probeSystemPython();
        if (!sysPy) {
            throw new Error(
                'Could not find Python 3.10+. Install Python 3.11/3.12 and ensure it is on PATH, '
                + 'or set the plugin option `pythonPath` (or GEOLOC_PYTHON) to a Python interpreter that '
                + 'already has Pillow, numpy, and requests.',
            );
        }

        if (!isFile(vpy)) {
            process.stderr.write(
                `[dsh-geoloc] creating managed Python ${sysPy.version} venv at ${venvDir}\n`,
            );
            const mk = runCapture(
                sysPy.cmd,
                [...sysPy.prefix, '-m', 'venv', venvDir],
                VENV_TIMEOUT_MS,
            );
            if (mk.error || mk.status !== 0 || !isFile(vpy)) {
                throw new Error(formatFailure(
                    `Creating managed venv at ${venvDir} with ${sysPy.exePath} (${sysPy.version})`,
                    mk,
                ));
            }
        }

        if (!canImportCore(vpy)) {
            process.stderr.write(
                `[dsh-geoloc] installing core dependencies into ${venvDir}: ${CORE_DEPS.join(', ')}\n`,
            );
            const pip = runCapture(
                vpy,
                ['-m', 'pip', 'install', '--no-cache-dir', '--disable-pip-version-check', ...CORE_DEPS],
                PIP_TIMEOUT_MS,
            );
            if (pip.error || pip.status !== 0) {
                throw new Error(formatFailure(
                    `Installing dsh-geoloc core dependencies into ${venvDir}`,
                    pip,
                ));
            }
        }

        if (!canImportCore(vpy)) {
            throw new Error(
                `The managed Python environment at ${venvDir} still cannot import Pillow, numpy, and requests. `
                + 'Remove that directory and retry, or set `pythonPath` to a pre-provisioned interpreter.',
            );
        }
        writeReadyMarker(venvDir, vpy);
        return vpy;
    } finally {
        release();
    }
}

/**
 * Resolve the Python interpreter used for the embedded MCP server.
 * Precedence: explicit config > GEOLOC_PYTHON > managed venv > bootstrap.
 */
export function resolvePythonPath(configPython = '', dataDir = defaultDataDir()) {
    const explicit = String(configPython || '').trim();
    if (explicit) {
        return validateExplicitPython(
            explicit,
            'pythonPath',
            'Update `pythonPath` or clear it to let dsh-geoloc manage its own venv.',
        );
    }

    const envPy = expandHome(process.env.GEOLOC_PYTHON || '');
    if (envPy) {
        return validateExplicitPython(
            envPy,
            'GEOLOC_PYTHON',
            'Update or unset GEOLOC_PYTHON to let dsh-geoloc manage its own venv.',
        );
    }

    const normalizedDataDir = path.resolve(expandHome(dataDir || defaultDataDir()));
    const managedPy = venvPythonPath(path.join(normalizedDataDir, 'venv'));
    if (isFile(managedPy) && canImportCore(managedPy)) return managedPy;
    return bootstrapManagedVenv(normalizedDataDir);
}
