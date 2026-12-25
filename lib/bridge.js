/**
 * Lazy persistent stdio bridge to `python -u -m geoloc_tool.mcp_server`.
 * Uses MCP JSON-RPC 2.0 newline-delimited framing over UTF-8 pipes.
 * Supports self-contained runtime resolution, restart after failure, and
 * bounded stderr diagnostics.
 * @module dsh-geoloc/bridge
 */
import { spawn } from 'node:child_process';
import path from 'node:path';
import readline from 'node:readline';
import {
    PKG_VERSION,
    resolveDataDir,
    resolveLocatorRoot,
    resolvePythonPath,
} from './runtime.js';

const STDERR_RING_MAX = 4096;
const PROTOCOL_VERSION = '2024-11-05';

function abortReason(signal, fallback) {
    const reason = signal?.reason;
    if (reason instanceof Error) return reason;
    const error = new Error(fallback);
    if (reason !== undefined) error.cause = reason;
    return error;
}

export class PythonMcpBridge {
    /**
     * @param {{ pythonPath?: string, locatorRoot?: string, dataDir?: string, hfHome?: string, defaultTimeoutMs?: number, env?: Record<string, string> }} [opts]
     */
    constructor(opts = {}) {
        this.configuredPython = String(opts.pythonPath || '').trim();
        this.configuredRoot = String(opts.locatorRoot || '').trim();
        this.dataDir = resolveDataDir(opts.dataDir || '');
        this.explicitHfHome = String(opts.hfHome || '').trim();
        this.envOverrides = opts.env && typeof opts.env === 'object' ? opts.env : {};
        this.defaultTimeoutMs = Number.isFinite(opts.defaultTimeoutMs) && opts.defaultTimeoutMs > 0
            ? opts.defaultTimeoutMs
            : 180_000;
        this.proc = null;
        this.rl = null;
        this.initPromise = null;
        this.nextId = 1;
        this.stderrBuf = '';
        /** @type {Map<number, { resolve: Function, reject: Function, timer: NodeJS.Timeout, cleanupAbort?: Function }>} */
        this.pending = new Map();
        this.closed = false;
    }

    async _ensureStarted() {
        if (this.closed) {
            throw new Error('dsh-geoloc bridge has been disposed');
        }
        if (this.initPromise) {
            return this.initPromise;
        }
        const startup = this._startAndHandshake();
        this.initPromise = startup;
        try {
            return await startup;
        } catch (err) {
            if (this.initPromise === startup) this.initPromise = null;
            this._killProc();
            throw err;
        }
    }

    _appendStderr(chunk) {
        this.stderrBuf += Buffer.isBuffer(chunk) ? chunk.toString('utf8') : String(chunk ?? '');
        if (this.stderrBuf.length > STDERR_RING_MAX) {
            this.stderrBuf = this.stderrBuf.slice(-STDERR_RING_MAX);
        }
    }

    _handleProcessFailure(proc, message) {
        if (this.proc !== proc) return;
        const tail = this.stderrBuf.trim();
        const suffix = tail ? ` | stderr: ${tail.slice(-800)}` : '';
        const error = new Error(`${message}${suffix}`);
        this._rejectAll(error);
        try {
            this.rl?.close();
        } catch {
            // ignore
        }
        this.rl = null;
        this.proc = null;
        this.initPromise = null;
    }

    async _startAndHandshake() {
        const locatorRoot = resolveLocatorRoot(this.configuredRoot);
        const pythonPath = resolvePythonPath(this.configuredPython, this.dataDir);
        const hfHome = this.explicitHfHome || process.env.HF_HOME || path.join(this.dataDir, 'hf_cache');
        const torchHome = process.env.TORCH_HOME || path.join(this.dataDir, 'torch_cache');
        const cacheDir = process.env.GEOLOC_CACHE_DIR || path.join(this.dataDir, 'cache');

        const inheritedPythonPath = process.env.PYTHONPATH || '';
        const env = {
            ...process.env,
            ...this.envOverrides,
            // Prepend the embedded core so an ambient PYTHONPATH cannot shadow it.
            PYTHONPATH: [locatorRoot, inheritedPythonPath].filter(Boolean).join(path.delimiter),
            GEOLOC_DATA_DIR: this.dataDir,
            GEOLOC_CACHE_DIR: cacheDir,
            HF_HOME: hfHome,
            TORCH_HOME: torchHome,
            PYTHONUTF8: '1',
        };
        this.stderrBuf = '';
        const proc = spawn(pythonPath, ['-u', '-m', 'geoloc_tool.mcp_server'], {
            cwd: locatorRoot,
            env,
            stdio: ['pipe', 'pipe', 'pipe'],
            windowsHide: true,
        });
        this.proc = proc;

        proc.stderr?.on('data', (chunk) => this._appendStderr(chunk));
        proc.stdin?.on('error', (err) => {
            if (this.proc !== proc) return;
            this._handleProcessFailure(
                proc,
                `dsh-geoloc MCP stdin failed for ${pythonPath}: ${err.message}`,
            );
            this._terminateProcess(proc);
        });

        proc.on('close', (code, signal) => {
            this._handleProcessFailure(
                proc,
                `geoloc mcp_server exited before the bridge closed (code=${code}, signal=${signal})`,
            );
        });

        proc.on('error', (err) => {
            if (this.proc !== proc) return;
            this._handleProcessFailure(
                proc,
                `Failed to start geoloc mcp_server with ${pythonPath}: ${err.message}`,
            );
            this._terminateProcess(proc);
        });

        const rl = readline.createInterface({ input: proc.stdout, crlfDelay: Infinity });
        this.rl = rl;
        rl.on('line', (line) => this._handleLine(line));
        rl.on('error', (err) => {
            this._handleProcessFailure(proc, `dsh-geoloc MCP stdout failed: ${err.message}`);
        });

        const initResult = await this._sendRequest('initialize', {
            protocolVersion: PROTOCOL_VERSION,
            capabilities: {},
            clientInfo: { name: 'dsh-geoloc', version: PKG_VERSION },
        }, 30_000);
        if (!initResult || typeof initResult !== 'object') {
            throw new Error('geoloc mcp_server returned an invalid initialize response');
        }
        this._sendNotification('notifications/initialized', {});
    }

    _handleLine(line) {
        const trimmed = line.trim();
        if (!trimmed) return;
        let msg;
        try {
            msg = JSON.parse(trimmed);
        } catch {
            this._appendStderr(`[bridge] ignoring non-JSON stdout line: ${trimmed.slice(0, 200)}\n`);
            return;
        }
        const id = msg?.id;
        if (typeof id !== 'number' || !this.pending.has(id)) return;
        const entry = this.pending.get(id);
        if (msg.error) {
            entry.reject(new Error(`MCP error ${msg.error.code}: ${msg.error.message}`));
        } else {
            entry.resolve(msg.result);
        }
    }

    _sendNotification(method, params) {
        if (!this.proc?.stdin?.writable) return;
        const payload = JSON.stringify({ jsonrpc: '2.0', method, params }) + '\n';
        try {
            this.proc.stdin.write(payload, 'utf8', (err) => {
                if (!err) return;
                this._appendStderr(`[bridge] notification write failed: ${err.message}\n`);
            });
        } catch (err) {
            this._appendStderr(`[bridge] notification write failed: ${err.message}\n`);
        }
    }

    _sendRequest(method, params, timeoutMs, signal) {
        if (!this.proc?.stdin?.writable) {
            return Promise.reject(new Error('geoloc mcp_server stdin is not writable'));
        }
        if (signal?.aborted) {
            return Promise.reject(abortReason(signal, `dsh-geoloc RPC aborted (${method})`));
        }
        const id = this.nextId++;
        return new Promise((resolve, reject) => {
            let settled = false;
            let timer;
            let cleanupAbort;
            const finish = (settle, value) => {
                if (settled) return;
                settled = true;
                clearTimeout(timer);
                cleanupAbort?.();
                this.pending.delete(id);
                settle(value);
            };
            timer = setTimeout(() => {
                finish(reject, new Error(`dsh-geoloc RPC timeout after ${timeoutMs}ms (${method})`));
            }, timeoutMs);

            const entry = {
                resolve: (value) => finish(resolve, value),
                reject: (err) => finish(reject, err),
                timer,
            };
            if (signal && typeof signal.addEventListener === 'function') {
                const onAbort = () => {
                    entry.reject(abortReason(signal, `dsh-geoloc RPC aborted (${method})`));
                };
                signal.addEventListener('abort', onAbort, { once: true });
                cleanupAbort = () => signal.removeEventListener('abort', onAbort);
                entry.cleanupAbort = cleanupAbort;
            }

            this.pending.set(id, entry);
            const payload = JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n';
            try {
                this.proc.stdin.write(payload, 'utf8', (err) => {
                    if (err) {
                        entry.reject(new Error(
                            `dsh-geoloc RPC write failed (${method}): ${err.message}`,
                        ));
                    }
                });
            } catch (err) {
                entry.reject(new Error(`dsh-geoloc RPC write failed (${method}): ${err.message}`));
            }
        });
    }

    _rejectAll(err) {
        for (const [, entry] of this.pending) {
            entry.reject(err);
        }
        this.pending.clear();
    }

    _terminateProcess(proc) {
        if (!proc?.pid || proc.exitCode !== null || proc.signalCode !== null) return;
        if (process.platform === 'win32') {
            // On Windows a venv python.exe is a launcher with the real interpreter
            // as a child. Kill the tree so a stuck tool call cannot leave it behind.
            try {
                const killer = spawn('taskkill', ['/pid', String(proc.pid), '/T', '/F'], {
                    stdio: 'ignore',
                    windowsHide: true,
                });
                killer.on('error', () => {
                    try {
                        proc.kill();
                    } catch {
                        // ignore
                    }
                });
                killer.unref?.();
            } catch {
                try {
                    proc.kill();
                } catch {
                    // ignore
                }
            }
            return;
        }
        try {
            proc.kill('SIGTERM');
        } catch {
            // ignore
        }
    }

    _killProc() {
        const proc = this.proc;
        this.proc = null;
        this.initPromise = null;
        try {
            this.rl?.close();
        } catch {
            // ignore
        }
        this.rl = null;
        if (!proc) return;
        // Prefer a clean MCP shutdown: closing stdin lets the Python loop return.
        // This also lets the Windows venv launcher wait for its child and exit.
        try {
            proc.stdin?.end();
        } catch {
            // ignore
        }
        const fallback = setTimeout(() => {
            this._terminateProcess(proc);
        }, 1_500);
        fallback.unref?.();
        proc.once('close', () => clearTimeout(fallback));
    }

    /**
     * Call one MCP tool and return its parsed structured JSON object.
     * @param {string} name
     * @param {Record<string, unknown>} args
     * @param {{ signal?: AbortSignal, timeoutMs?: number }} [opts]
     */
    async callTool(name, args, opts = {}) {
        if (opts.signal?.aborted) {
            throw abortReason(opts.signal, `dsh-geoloc tool aborted (${name})`);
        }
        await this._ensureStarted();
        if (opts.signal?.aborted) {
            throw abortReason(opts.signal, `dsh-geoloc tool aborted (${name})`);
        }
        const timeoutMs = Number.isFinite(opts.timeoutMs) && opts.timeoutMs > 0
            ? opts.timeoutMs
            : this.defaultTimeoutMs;
        const result = await this._sendRequest('tools/call', { name, arguments: args }, timeoutMs, opts.signal);
        if (result?.isError) {
            const errText = result?.content?.[0]?.text ?? `tool ${name} failed`;
            throw new Error(errText);
        }
        if (result?.structuredContent && typeof result.structuredContent === 'object') {
            return result.structuredContent;
        }
        const text = result?.content?.[0]?.text;
        if (typeof text === 'string') {
            try {
                return JSON.parse(text);
            } catch {
                throw new Error(
                    `dsh-geoloc tool ${name} returned non-JSON text: ${text.slice(0, 200)}`,
                );
            }
        }
        return {};
    }

    close() {
        if (this.closed) return;
        this.closed = true;
        this._rejectAll(new Error('dsh-geoloc bridge closed'));
        this._killProc();
    }
}
