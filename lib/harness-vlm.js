/**
 * Local OpenAI-compatible VLM endpoint backed by the invoking Harness model.
 *
 * The embedded Python core already speaks OpenAI `/chat/completions` for VLM
 * inference. Instead of requiring a second API key, this proxy translates its
 * clean data-URL images into durable Harness attachments and streams the
 * request through `ctx.llm` using the configured Harness model route.
 * @module dsh-geoloc/harness-vlm
 */
import http from 'node:http';
import { randomBytes, randomUUID } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

const MAX_BODY_BYTES = 32 * 1024 * 1024;
const DATA_URL_RE = /^data:(image\/(?:png|jpeg|webp|gif));base64,([A-Za-z0-9+/=\s]+)$/;

class HttpError extends Error {
    constructor(status, message) {
        super(message);
        this.status = status;
    }
}

function getService(ctx, name) {
    if (typeof ctx?.get === 'function') return ctx.get(name);
    return ctx?.[name];
}

/**
 * Resolve the Harness model route for VLM calls.
 * Explicit vlmProvider + vlmModel win; otherwise the deployment's default
 * agent model selection is used (including its reasoning effort).
 */
export function createHarnessSelectionResolver(ctx, config = {}) {
    const defaultModel = getService(ctx, 'agentDefaultModel');
    return () => {
        const fallback = defaultModel?.currentSelection?.();
        const providerOverride = String(config.vlmProvider || '').trim();
        const modelOverride = String(config.vlmModel || '').trim();
        if (providerOverride || modelOverride) {
            if (!providerOverride || !modelOverride) {
                throw new Error('Set both vlmProvider and vlmModel when overriding the Harness VLM route.');
            }
            const effort = String(config.vlmReasoningEffort || '').trim();
            return {
                provider: providerOverride,
                model: modelOverride,
                ...(effort ? { reasoningEffort: effort } : {}),
            };
        }
        if (!fallback?.provider || !fallback?.model) {
            throw new Error(
                'No Harness default model is configured. Set vlmProvider and vlmModel in the geoloc config.',
            );
        }
        const effort = String(config.vlmReasoningEffort || '').trim() || fallback.reasoningEffort;
        return {
            provider: fallback.provider,
            model: fallback.model,
            ...(effort ? { reasoningEffort: effort } : {}),
        };
    };
}

function textFromContent(content) {
    if (typeof content === 'string') return content;
    if (!Array.isArray(content)) return '';
    return content
        .filter((part) => part?.type === 'text')
        .map((part) => String(part.text ?? ''))
        .join('\n');
}

function sendJson(res, status, value) {
    if (res.writableEnded) return;
    const body = Buffer.from(JSON.stringify(value), 'utf8');
    res.writeHead(status, {
        'content-type': 'application/json; charset=utf-8',
        'content-length': body.length,
        'cache-control': 'no-store',
    });
    res.end(body);
}

async function readJsonBody(req) {
    const chunks = [];
    let size = 0;
    for await (const chunk of req) {
        size += chunk.length;
        if (size > MAX_BODY_BYTES) throw new HttpError(413, 'Harness VLM request body is too large.');
        chunks.push(chunk);
    }
    try {
        const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        if (!parsed || typeof parsed !== 'object') throw new Error('request must be a JSON object');
        return parsed;
    } catch (err) {
        throw new HttpError(400, `Invalid Harness VLM request JSON: ${err.message}`);
    }
}

export class HarnessVlmProxy {
    /**
     * @param {{
     *   llm: { stream: Function, resolveModelInfo?: Function },
     *   attachments: { saveImage: Function, imageLimits?: { mediaTypes?: string[] } },
     *   resolveSelection: () => { provider: string, model: string, reasoningEffort?: string },
     *   host?: string,
     *   discoveryFile?: string,
     * }} options
     */
    constructor({ llm, attachments, resolveSelection, host = '127.0.0.1', discoveryFile = '' }) {
        if (!llm || typeof llm.stream !== 'function') {
            throw new Error('Harness llm service is unavailable for VLM fallback.');
        }
        if (!attachments || typeof attachments.saveImage !== 'function') {
            throw new Error('Harness attachments service is unavailable for VLM image input.');
        }
        if (typeof resolveSelection !== 'function') {
            throw new Error('Harness VLM selection resolver is missing.');
        }
        this.llm = llm;
        this.attachments = attachments;
        this.resolveSelection = resolveSelection;
        this.host = host;
        this.discoveryFile = String(discoveryFile || '').trim();
        this.token = randomBytes(24).toString('hex');
        this.server = null;
        this.port = null;
        this.controllers = new Set();
        this.capabilityCache = new Map();
        this.imageSeq = 0;
        this.selection = null;
    }

    async _assertImageCapable(selection, signal) {
        if (!selection?.provider || !selection?.model) {
            throw new Error('No Harness model route is available for VLM calls.');
        }
        const key = `${selection.provider}\0${selection.model}`;
        let info = this.capabilityCache.get(key);
        if (!info) {
            if (typeof this.llm.resolveModelInfo !== 'function') {
                throw new Error('Harness llm service cannot resolve model capabilities.');
            }
            info = await this.llm.resolveModelInfo(selection.provider, selection.model, signal);
            this.capabilityCache.set(key, info);
        }
        if (!Array.isArray(info?.inputModalities) || !info.inputModalities.includes('image')) {
            throw new Error(
                `Harness model ${selection.provider}/${selection.model} does not declare image input. `
                + 'Choose a vision-capable model or configure vlmProvider and vlmModel.',
            );
        }
    }

    /** Start the loopback-only proxy and return VLM_* variables for the Python child. */
    async start() {
        if (this.server) return this.env();
        this.selection = this.resolveSelection();
        await this._assertImageCapable(this.selection);

        const server = http.createServer((req, res) => {
            void this._handle(req, res);
        });
        server.keepAliveTimeout = 5_000;
        await new Promise((resolve, reject) => {
            const onError = (err) => {
                server.off('listening', onListening);
                reject(err);
            };
            const onListening = () => {
                server.off('error', onError);
                resolve();
            };
            server.once('error', onError);
            server.once('listening', onListening);
            server.listen(0, this.host);
        });
        this.server = server;
        const address = server.address();
        this.port = typeof address === 'object' && address ? address.port : null;
        if (!this.port) {
            this.close();
            throw new Error('Harness VLM proxy failed to obtain a loopback port.');
        }
        this._writeDiscovery();
        return this.env();
    }

    _writeDiscovery() {
        if (!this.discoveryFile) return;
        const directory = path.dirname(this.discoveryFile);
        const tmp = `${this.discoveryFile}.${process.pid}.tmp`;
        try {
            fs.mkdirSync(directory, { recursive: true });
            fs.writeFileSync(tmp, JSON.stringify({
                version: 1,
                provider: this.selection.provider,
                model: this.selection.model,
                baseUrl: `http://${this.host}:${this.port}/v1`,
                token: this.token,
                pid: process.pid,
                createdAt: new Date().toISOString(),
            }, null, 2) + '\n', { encoding: 'utf8', mode: 0o600 });
            fs.renameSync(tmp, this.discoveryFile);
        } catch (err) {
            try {
                fs.rmSync(tmp, { force: true });
            } catch {
                // ignore
            }
            process.stderr.write(
                `[dsh-geoloc] could not write Harness VLM discovery file ${this.discoveryFile}: ${err.message}\n`,
            );
        }
    }

    /** OpenAI-compatible environment expected by geoloc_tool.vlm_client. */
    env() {
        return {
            VLM_BASE_URL: `http://${this.host}:${this.port}/v1`,
            VLM_API_KEY: this.token,
            VLM_MODEL: this.selection.model,
            // Non-secret marker used by runtime status/diagnostics.
            GEOLOC_HARNESS_VLM: `${this.selection.provider}/${this.selection.model}`,
        };
    }

    async _convertContent(content) {
        if (typeof content === 'string') return [{ type: 'text', text: content }];
        if (!Array.isArray(content)) {
            throw new HttpError(400, 'VLM message content must be a string or an array of content parts.');
        }
        const out = [];
        for (const part of content) {
            if (part?.type === 'text') {
                const text = String(part.text ?? '');
                if (text) out.push({ type: 'text', text });
                continue;
            }
            if (part?.type === 'image_url') {
                const url = typeof part.image_url === 'string' ? part.image_url : part.image_url?.url;
                const match = typeof url === 'string' ? DATA_URL_RE.exec(url) : null;
                if (!match) {
                    throw new HttpError(400, 'Harness VLM accepts only base64 image data URLs.');
                }
                const mediaType = match[1];
                const allowed = this.attachments.imageLimits?.mediaTypes;
                if (Array.isArray(allowed) && !allowed.includes(mediaType)) {
                    throw new HttpError(400, `Image type ${mediaType} is not accepted by Harness attachments.`);
                }
                const bytes = Buffer.from(match[2].replace(/\s+/g, ''), 'base64');
                if (!bytes.length) throw new HttpError(400, 'Empty VLM image payload.');
                this.imageSeq += 1;
                const extension = mediaType === 'image/jpeg' ? 'jpg' : mediaType.split('/')[1];
                const ref = await this.attachments.saveImage({
                    data: new Uint8Array(bytes),
                    mediaType,
                    name: `geoloc-vlm-${this.imageSeq}.${extension}`,
                });
                out.push({ type: 'image', attachment: ref });
                continue;
            }
            throw new HttpError(400, `Unsupported Harness VLM content part: ${String(part?.type)}`);
        }
        return out;
    }

    async _buildRequest(body, signal) {
        if (!Array.isArray(body.messages) || body.messages.length === 0) {
            throw new HttpError(400, 'Harness VLM request must include messages.');
        }
        const systemParts = [];
        const messages = [];
        for (const message of body.messages) {
            const role = message?.role;
            if (role === 'system') {
                const text = textFromContent(message.content).trim();
                if (text) systemParts.push(text);
                continue;
            }
            if (role !== 'user' && role !== 'assistant') {
                throw new HttpError(400, `Unsupported VLM message role: ${String(role)}`);
            }
            const content = role === 'user'
                ? await this._convertContent(message.content)
                : [{ type: 'text', text: textFromContent(message.content) }];
            if (content.length > 0) messages.push({ role, content });
        }
        if (messages.length === 0) {
            throw new HttpError(400, 'Harness VLM request contains no user content.');
        }
        if (systemParts.length === 0 && typeof body.system === 'string' && body.system.trim()) {
            systemParts.push(body.system.trim());
        }

        const selection = this.resolveSelection();
        await this._assertImageCapable(selection, signal);
        const options = {
            provider: selection.provider,
            model: selection.model,
            messages,
            signal,
        };
        if (systemParts.length > 0) options.system = systemParts.join('\n\n');
        if (selection.reasoningEffort) options.reasoningEffort = selection.reasoningEffort;
        return { options, selection };
    }

    async _complete(body, signal) {
        const { options, selection } = await this._buildRequest(body, signal);
        let text = '';
        let sawDelta = false;
        let finish = null;
        let usage = null;
        for await (const chunk of this.llm.stream(options)) {
            if (chunk?.type === 'text-delta' && typeof chunk.text === 'string') {
                text += chunk.text;
                if (chunk.text) sawDelta = true;
            } else if (chunk?.type === 'block-end' && chunk.block?.type === 'text' && !sawDelta) {
                text += String(chunk.block.text ?? '');
            } else if (chunk?.type === 'usage' && chunk.usage) {
                usage = chunk.usage;
            } else if (chunk?.type === 'finish') {
                finish = chunk.reason;
            }
        }
        if (!finish) throw new Error('Harness model stream ended without a finish chunk.');
        if (finish.kind === 'error' || finish.kind === 'aborted') {
            throw new Error(
                `Harness model ${finish.kind}: ${finish.failure?.message ?? finish.failure?.code ?? 'unknown error'}`,
            );
        }
        if (finish.kind === 'tool-calls') {
            throw new Error('Harness model unexpectedly requested tools during a VLM call.');
        }
        if (!text.trim()) throw new Error('Harness model returned no text for the VLM request.');
        return {
            id: `chatcmpl-harness-${randomUUID()}`,
            object: 'chat.completion',
            created: Math.floor(Date.now() / 1000),
            model: selection.model,
            choices: [{
                index: 0,
                message: { role: 'assistant', content: text },
                finish_reason: finish.kind === 'max-tokens' ? 'length' : 'stop',
            }],
            usage: {
                prompt_tokens: usage?.inputTokens ?? 0,
                completion_tokens: usage?.outputTokens ?? 0,
                total_tokens: usage?.totalTokens ?? 0,
            },
        };
    }

    async _handle(req, res) {
        if (req.method === 'GET' && req.url === '/health') {
            if (req.headers.authorization !== `Bearer ${this.token}`) {
                sendJson(res, 401, { error: { message: 'Unauthorized' } });
                return;
            }
            sendJson(res, 200, {
                ok: true,
                provider: this.selection?.provider ?? null,
                model: this.selection?.model ?? null,
            });
            return;
        }
        if (req.method !== 'POST' || !['/v1/chat/completions', '/chat/completions'].includes(req.url)) {
            sendJson(res, 404, { error: { message: 'Not found' } });
            return;
        }
        if (req.headers.authorization !== `Bearer ${this.token}`) {
            sendJson(res, 401, { error: { message: 'Unauthorized' } });
            return;
        }

        const controller = new AbortController();
        this.controllers.add(controller);
        const abortOnDisconnect = () => {
            if (!res.writableEnded) controller.abort(new Error('Harness VLM client disconnected.'));
        };
        res.on('close', abortOnDisconnect);
        try {
            const body = await readJsonBody(req);
            const result = await this._complete(body, controller.signal);
            sendJson(res, 200, result);
        } catch (err) {
            if (controller.signal.aborted && res.destroyed) return;
            const status = err instanceof HttpError ? err.status : 502;
            sendJson(res, status, {
                error: {
                    message: err instanceof Error ? err.message : String(err),
                    type: 'geoloc_harness_vlm_error',
                },
            });
        } finally {
            res.off('close', abortOnDisconnect);
            this.controllers.delete(controller);
        }
    }

    close() {
        for (const controller of this.controllers) {
            try {
                controller.abort(new Error('Harness VLM proxy closed.'));
            } catch {
                // ignore
            }
        }
        this.controllers.clear();
        const server = this.server;
        this.server = null;
        this.port = null;
        if (server) {
            try {
                server.closeAllConnections?.();
                server.close();
            } catch {
                // ignore
            }
        }
        if (this.discoveryFile) {
            try {
                const current = JSON.parse(fs.readFileSync(this.discoveryFile, 'utf8'));
                if (current?.token === this.token) fs.rmSync(this.discoveryFile, { force: true });
            } catch {
                // Already gone or replaced by another proxy instance.
            }
        }
    }
}
