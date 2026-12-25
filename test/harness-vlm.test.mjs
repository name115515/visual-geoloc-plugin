/**
 * Harness VLM proxy contract tests. No network or live LLM is used.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
    HarnessVlmProxy,
    createHarnessSelectionResolver,
} from '../lib/harness-vlm.js';

test('Harness VLM selection follows the live default model and supports explicit overrides', () => {
    let current = {
        provider: 'paratera',
        model: 'DeepSeek-V4.1-Flash-1214',
        reasoningEffort: 'high',
    };
    const ctx = {
        get(name) {
            return name === 'agentDefaultModel'
                ? { currentSelection: () => current }
                : undefined;
        },
    };
    const resolve = createHarnessSelectionResolver(ctx, {});
    assert.deepEqual(resolve(), current);

    current = { provider: 'paratera', model: 'other-vision-model' };
    assert.deepEqual(resolve(), current);

    const override = createHarnessSelectionResolver(ctx, {
        vlmProvider: 'custom',
        vlmModel: 'vision-x',
        vlmReasoningEffort: 'low',
    });
    assert.deepEqual(override(), {
        provider: 'custom',
        model: 'vision-x',
        reasoningEffort: 'low',
    });

    const partial = createHarnessSelectionResolver(ctx, { vlmProvider: 'custom' });
    assert.throws(() => partial(), /Set both vlmProvider and vlmModel/);
});

test('Harness VLM proxy translates OpenAI image messages into Harness LLM calls', async () => {
    const savedImages = [];
    const llmCalls = [];
    const llm = {
        async resolveModelInfo(provider, model) {
            return {
                provider,
                model,
                id: model,
                name: model,
                inputModalities: ['text', 'image'],
            };
        },
        async *stream(options) {
            llmCalls.push(options);
            yield { type: 'text-delta', index: 0, text: '{"candidates":' };
            yield { type: 'text-delta', index: 0, text: '[]}' };
            yield { type: 'finish', reason: { kind: 'stop' } };
        },
    };
    const attachments = {
        imageLimits: { mediaTypes: ['image/jpeg', 'image/png'] },
        async saveImage(input) {
            savedImages.push(input);
            return {
                attachmentId: 'att_test',
                mediaType: input.mediaType,
                bytes: input.data.length,
                width: 8,
                height: 8,
                name: input.name,
            };
        },
    };
    const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dsh-geoloc-vlm-'));
    const discoveryFile = path.join(tempDir, 'harness-vlm.json');
    const proxy = new HarnessVlmProxy({
        llm,
        attachments,
        resolveSelection: () => ({
            provider: 'fake-provider',
            model: 'vision-1',
            reasoningEffort: 'low',
        }),
        discoveryFile,
    });
    let env;
    try {
        env = await proxy.start();
        assert.equal(env.VLM_MODEL, 'vision-1');
        assert.match(env.VLM_BASE_URL, /^http:\/\/127\.0\.0\.1:\d+\/v1$/);
        const discovery = JSON.parse(fs.readFileSync(discoveryFile, 'utf8'));
        assert.equal(discovery.model, 'vision-1');
        assert.equal(discovery.provider, 'fake-provider');
        const health = await fetch(`${env.VLM_BASE_URL.replace(/\/v1$/, '')}/health`, {
            headers: { authorization: `Bearer ${env.VLM_API_KEY}` },
        });
        assert.equal(health.status, 200);
        assert.equal((await health.json()).ok, true);

        const body = JSON.stringify({
            model: env.VLM_MODEL,
            temperature: 0.0,
            messages: [
                { role: 'system', content: 'Return JSON.' },
                {
                    role: 'user',
                    content: [
                        { type: 'text', text: 'Where is this?' },
                        {
                            type: 'image_url',
                            image_url: {
                                url: `data:image/jpeg;base64,${Buffer.from([255, 216, 255, 217]).toString('base64')}`,
                            },
                        },
                    ],
                },
            ],
        });
        const unauthorized = await fetch(`${env.VLM_BASE_URL}/chat/completions`, {
            method: 'POST',
            headers: { 'content-type': 'application/json' },
            body,
        });
        assert.equal(unauthorized.status, 401);

        const response = await fetch(`${env.VLM_BASE_URL}/chat/completions`, {
            method: 'POST',
            headers: {
                authorization: `Bearer ${env.VLM_API_KEY}`,
                'content-type': 'application/json',
            },
            body,
        });
        assert.equal(response.status, 200);
        const payload = await response.json();
        assert.equal(payload.choices[0].message.content, '{"candidates":[]}');
        assert.equal(payload.model, 'vision-1');

        assert.equal(savedImages.length, 1);
        assert.equal(savedImages[0].mediaType, 'image/jpeg');
        assert.equal(savedImages[0].name, 'geoloc-vlm-1.jpg');
        assert.equal(llmCalls.length, 1);
        const call = llmCalls[0];
        assert.equal(call.provider, 'fake-provider');
        assert.equal(call.model, 'vision-1');
        assert.equal(call.reasoningEffort, 'low');
        assert.equal(call.system, 'Return JSON.');
        assert.deepEqual(call.messages[0].content[0], { type: 'text', text: 'Where is this?' });
        assert.equal(call.messages[0].content[1].type, 'image');
        assert.equal(call.messages[0].content[1].attachment.attachmentId, 'att_test');
    } finally {
        proxy.close();
        assert.equal(fs.existsSync(discoveryFile), false);
        fs.rmSync(tempDir, { recursive: true, force: true });
    }
});

test('Harness VLM proxy rejects text-only models before exposing a route', async () => {
    const proxy = new HarnessVlmProxy({
        llm: {
            async resolveModelInfo(provider, model) {
                return { provider, model, id: model, name: model, inputModalities: ['text'] };
            },
            async *stream() {
                throw new Error('must not be called');
            },
        },
        attachments: { imageLimits: { mediaTypes: [] }, async saveImage() {} },
        resolveSelection: () => ({ provider: 'fake-provider', model: 'text-only' }),
    });
    try {
        await assert.rejects(() => proxy.start(), /does not declare image input/);
    } finally {
        proxy.close();
    }
});
