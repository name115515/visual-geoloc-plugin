/**
 * Self-contained MCP stdio launcher for the Antigravity `geoloc-tool` plugin.
 * - Zero hardcoded machine paths, zero third-party npm dependencies.
 * - Resolves or auto-bootstraps a lightweight managed venv under `--data-dir`
 *   with core deps (Pillow, numpy, requests), then runs bundled `python/geoloc_tool`.
 * - CRITICAL: All diagnostics go strictly to stderr so stdout stays pure JSON-RPC 2.0.
 */
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const pluginRoot = path.resolve(__dirname, '..');
const bundledPythonRoot = path.join(pluginRoot, 'python');
const CORE_DEPS = ['Pillow>=10.0', 'numpy>=1.23,<3', 'requests>=2.28'];
const READY_MARKER = '.geoloc_core_ready';

function log(msg) {
    process.stderr.write(`[geoloc-launcher] ${msg}\n`);
}

function parseDataDir(argv) {
    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i];
        if (arg.startsWith('--data-dir=')) {
            const val = arg.slice('--data-dir='.length).trim();
            if (val && !val.includes('${')) return path.resolve(val);
        } else if (arg === '--data-dir' && argv[i + 1]) {
            const val = argv[i + 1].trim();
            if (val && !val.includes('${')) return path.resolve(val);
        }
    }
    return path.join(os.homedir(), '.geoloc-tool');
}

function venvPythonPath(venvDir) {
    return process.platform === 'win32'
        ? path.join(venvDir, 'Scripts', 'python.exe')
        : path.join(venvDir, 'bin', 'python');
}

function canImportCore(pythonBin, extraArgs = []) {
    try {
        const res = spawnSync(
            pythonBin,
            [...extraArgs, '-c', 'import PIL, numpy, requests'],
            { stdio: 'ignore', windowsHide: true, timeout: 15_000 },
        );
        return res.status === 0;
    } catch {
        return false;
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
            ['python3', []],
            ['python', []],
        ];

    for (const [cmd, prefix] of candidates) {
        try {
            const res = spawnSync(
                cmd,
                [...prefix, '-c', 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}|{sys.executable}")'],
                { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'], windowsHide: true, timeout: 10_000 },
            );
            if (res.status !== 0 || !res.stdout) continue;
            const line = res.stdout.trim().split(/\r?\n/).pop() || '';
            const [verStr, exePath] = line.split('|');
            if (!verStr || !exePath) continue;
            if (process.platform === 'win32' && exePath.toLowerCase().includes('windowsapps')) continue;
            const [major, minor] = verStr.split('.').map(Number);
            if (major === 3 && minor >= 10 && minor <= 12) {
                return { cmd, prefix, exePath, version: verStr };
            }
        } catch {
            // try next candidate
        }
    }
    return null;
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
            return () => {
                try { fs.rmSync(lockDir, { recursive: true, force: true }); } catch { /* ignore */ }
            };
        } catch (err) {
            if (err?.code !== 'EEXIST') throw err;
        }
        try {
            if (Date.now() - fs.statSync(lockDir).mtimeMs > 10 * 60_000) {
                fs.rmSync(lockDir, { recursive: true, force: true });
                continue;
            }
        } catch {
            continue;
        }
        if (Date.now() - startedAt > 360_000) {
            throw new Error(`Timed out waiting for bootstrap lock (${lockDir}).`);
        }
        sleepSync(250);
    }
}

function bootstrapManagedVenv(dataDir) {
    const venvDir = path.join(dataDir, 'venv');
    const vpy = venvPythonPath(venvDir);
    const marker = path.join(venvDir, READY_MARKER);

    if (fs.existsSync(vpy) && fs.existsSync(marker) && canImportCore(vpy)) {
        return vpy;
    }

    fs.mkdirSync(dataDir, { recursive: true });
    const release = acquireBootstrapLock(path.join(dataDir, '.bootstrap.lock'));
    try {
        if (fs.existsSync(vpy) && canImportCore(vpy)) {
            return vpy;
        }

        const sysPy = probeSystemPython();
        if (!sysPy) {
            throw new Error(
                'Could not find Python 3.10-3.12 on this machine. Install Python 3.11 (or set GEOLOC_PYTHON) and retry.',
            );
        }

        if (!fs.existsSync(vpy)) {
            log(`bootstrapping managed venv using Python ${sysPy.version} (${sysPy.exePath}) -> ${venvDir}`);
            const mk = spawnSync(
                sysPy.cmd,
                [...sysPy.prefix, '-m', 'venv', venvDir],
                { stdio: ['ignore', 2, 2], windowsHide: true, timeout: 120_000 },
            );
            if (mk.status !== 0 || !fs.existsSync(vpy)) {
                throw new Error(`Failed to create venv at ${venvDir} (exit=${mk.status})`);
            }
        }

        if (!canImportCore(vpy)) {
            log(`installing lightweight core dependencies (${CORE_DEPS.join(', ')})...`);
            const pip = spawnSync(
                vpy,
                ['-m', 'pip', 'install', '--no-cache-dir', '--disable-pip-version-check', ...CORE_DEPS],
                { stdio: ['ignore', 2, 2], windowsHide: true, timeout: 300_000 },
            );
            if (pip.status !== 0) {
                throw new Error(`pip install failed (exit=${pip.status})`);
            }
        }

        fs.writeFileSync(marker, `${new Date().toISOString()}\n`, 'utf8');
        return vpy;
    } finally {
        release();
    }
}

function validateExplicitPython(envPy) {
    if (!fs.existsSync(envPy)) {
        throw new Error(`GEOLOC_PYTHON does not exist: ${envPy}`);
    }
    const res = spawnSync(
        envPy,
        ['-c', 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")'],
        { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'], windowsHide: true, timeout: 10_000 },
    );
    if (res.status !== 0 || !res.stdout) {
        throw new Error(`GEOLOC_PYTHON is not runnable: ${envPy}`);
    }
    const [major, minor] = res.stdout.trim().split('.').map(Number);
    if (major !== 3 || !Number.isFinite(minor) || minor < 10 || minor > 12) {
        throw new Error(`GEOLOC_PYTHON must be Python 3.10-3.12 (got ${res.stdout.trim()}): ${envPy}`);
    }
    if (!canImportCore(envPy)) {
        throw new Error(`GEOLOC_PYTHON is missing required packages (Pillow, numpy, requests): ${envPy}`);
    }
    return envPy;
}

function resolvePython(dataDir) {
    // 1. Explicit env override (validated)
    const envPy = (process.env.GEOLOC_PYTHON || '').trim();
    if (envPy) {
        return validateExplicitPython(envPy);
    }

    // 2. Managed standalone venv already bootstrapped
    const managedVenvPy = venvPythonPath(path.join(dataDir, 'venv'));
    if (fs.existsSync(managedVenvPy) && canImportCore(managedVenvPy)) {
        return managedVenvPy;
    }

    // 3. Auto-bootstrap lightweight managed venv under dataDir
    return bootstrapManagedVenv(dataDir);
}

function main() {
    const dataDir = parseDataDir(process.argv.slice(2));
    const mcpServerPath = path.join(bundledPythonRoot, 'geoloc_tool', 'mcp_server.py');
    if (!fs.existsSync(mcpServerPath)) {
        log(`plugin package is incomplete: embedded Python core is missing (${mcpServerPath}). Reinstall the plugin.`);
        process.exit(1);
    }
    const pythonRoot = bundledPythonRoot;

    let pythonBin;
    try {
        pythonBin = resolvePython(dataDir);
    } catch (err) {
        log(`startup failed: ${err.message}`);
        process.exit(1);
    }

    const env = {
        ...process.env,
        PYTHONPATH: pythonRoot,
        GEOLOC_DATA_DIR: dataDir,
        GEOLOC_CACHE_DIR: process.env.GEOLOC_CACHE_DIR || path.join(dataDir, 'cache'),
        HF_HOME: process.env.HF_HOME || path.join(dataDir, 'hf_cache'),
        TORCH_HOME: process.env.TORCH_HOME || path.join(dataDir, 'torch_cache'),
        PYTHONUTF8: '1',
    };

    const child = spawn(pythonBin, ['-u', '-m', 'geoloc_tool.mcp_server'], {
        cwd: pythonRoot,
        env,
        stdio: 'inherit',
        windowsHide: true,
    });

    const forward = (sig) => {
        if (!child.killed) {
            try { child.kill(sig); } catch { /* ignore */ }
        }
    };
    process.on('SIGINT', () => forward('SIGINT'));
    process.on('SIGTERM', () => forward('SIGTERM'));

    child.on('error', (err) => {
        log(`failed to spawn MCP server: ${err.message}`);
        process.exit(1);
    });
    child.on('exit', (code, signal) => {
        if (signal) process.exit(1);
        process.exit(code ?? 0);
    });
}

main();
