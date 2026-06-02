/**
 * SAMSegmentor.js
 * Tap-to-segment using SAM (Segment Anything Model) via onnxruntime-web.
 *
 * Model: Xenova/sam-vit-base (quantized for web performance)
 * Source: https://huggingface.co/Xenova/sam-vit-base/tree/main/onnx
 *
 * Architecture:
 *   Stage 1 — vision_encoder:
 *     input:  images          [1, 3, 1024, 1024]  float32  (normalized)
 *     output: image_embeddings [1, 256, 64, 64]    float32
 *
 *   Stage 2 — prompt_encoder_mask_decoder:
 *     inputs: image_embeddings [1, 256, 64, 64]
 *             point_coords     [1, N, 2]           float32
 *             point_labels     [1, N]               float32
 *     output: masks (first output), iou_scores
 *
 * Singleton exported as `samSegmentor`.
 */

import * as ort from 'onnxruntime-web';

// Configure the wasm paths — reuse existing /ort-wasm/ config from vite.config.js
ort.env.wasm.wasmPaths = '/ort-wasm/';

const BASE = 'https://huggingface.co/Xenova/sam-vit-base/resolve/main/onnx/';
const ENCODER_URL = BASE + 'vision_encoder_quantized.onnx';       // ~44 MB
const DECODER_URL = BASE + 'prompt_encoder_mask_decoder_quantized.onnx'; // ~17 MB

const ENCODER_CACHE_KEY = 'aetherscan_sam_xenova_enc_q_v1';
const DECODER_CACHE_KEY = 'aetherscan_sam_xenova_dec_q_v1';
const INPUT_SIZE = 1024;

// ImageNet normalization constants
const MEAN = [0.485, 0.456, 0.406];
const STD  = [0.229, 0.224, 0.225];

// ── Safe base64 <-> ArrayBuffer helpers ──────────────────────────────────────

function arrayBufferToBase64(buffer) {
    const bytes = new Uint8Array(buffer);
    let binary = '';
    const chunk = 8192;
    for (let i = 0; i < bytes.byteLength; i += chunk) {
        binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    return btoa(binary);
}

function base64ToArrayBuffer(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return bytes.buffer;
}

// ── Streaming fetch with progress ─────────────────────────────────────────────

async function fetchWithProgress(url, onProgress) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`HTTP ${response.status}: ${response.statusText} — ${url}`);

    const total = parseInt(response.headers.get('content-length') || '0', 10);
    let loaded = 0;
    const reader = response.body.getReader();
    const chunks = [];

    while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.length;
        if (total > 0 && onProgress) onProgress(Math.round((loaded / total) * 100));
    }

    const out = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) { out.set(c, offset); offset += c.length; }
    return out.buffer;
}

// ── Load a single model — cache in localStorage if possible ──────────────────

async function loadModel(url, cacheKey, label, onProgress) {
    const cached = localStorage.getItem(cacheKey);
    if (cached) {
        console.log(`[SAMSegmentor] ${label}: loading from cache...`);
        try {
            const buf = base64ToArrayBuffer(cached);
            if (onProgress) onProgress(100);
            return buf;
        } catch {
            console.warn(`[SAMSegmentor] ${label}: cache decode failed, re-fetching`);
            localStorage.removeItem(cacheKey);
        }
    }

    console.log(`[SAMSegmentor] ${label}: fetching ${url}`);
    const buf = await fetchWithProgress(url, onProgress);

    try {
        localStorage.setItem(cacheKey, arrayBufferToBase64(buf));
        console.log(`[SAMSegmentor] ${label}: stored in localStorage`);
    } catch (e) {
        console.warn(`[SAMSegmentor] ${label}: localStorage quota exceeded — will re-fetch next session`);
    }

    return buf;
}

// ── SAMSegmentor ─────────────────────────────────────────────────────────────

class SAMSegmentor {
    constructor() {
        this._encSession = null;
        this._decSession = null;
        this._offscreen  = null;
        this._offCtx     = null;
        this._embeddings = null; // Reused across segment() calls on the same keyframe

        this.isInitializing = false;
        this.isInitialized  = false;
    }

    /**
     * Downloads models and creates both ONNX sessions.
     * Safe to call multiple times — subsequent calls are no-ops.
     * @param {function(number): void} onProgress
     */
    async init(onProgress = () => {}) {
        if (this.isInitialized) { onProgress(100); return; }
        if (this.isInitializing) {
            while (this.isInitializing) await new Promise(r => setTimeout(r, 60));
            return;
        }
        this.isInitializing = true;

        try {
            // Offscreen canvas for preprocessing frames to 1024×1024
            this._offscreen = document.createElement('canvas');
            this._offscreen.width  = INPUT_SIZE;
            this._offscreen.height = INPUT_SIZE;
            this._offCtx = this._offscreen.getContext('2d', { willReadFrequently: true });

            // Session options — wasm + basic optimisation avoids the ShapeInferenceError
            // that occurs with 'all' + WebGPU EP on dynamic-dimension models
            const opts = {
                executionProviders: ['wasm'],
                graphOptimizationLevel: 'basic',
            };

            // Download encoder (0–50%) then decoder (50–100%)
            const encBuf = await loadModel(ENCODER_URL, ENCODER_CACHE_KEY, 'SAM Encoder',
                pct => onProgress(Math.round(pct * 0.5)));
            const decBuf = await loadModel(DECODER_URL, DECODER_CACHE_KEY, 'SAM Decoder',
                pct => onProgress(50 + Math.round(pct * 0.5)));

            console.log('[SAMSegmentor] Creating encoder session...');
            this._encSession = await ort.InferenceSession.create(encBuf, opts);
            console.log('[SAMSegmentor] Encoder ready. Inputs:', this._encSession.inputNames,
                '→ Outputs:', this._encSession.outputNames);

            console.log('[SAMSegmentor] Creating decoder session...');
            this._decSession = await ort.InferenceSession.create(decBuf, opts);
            console.log('[SAMSegmentor] Decoder ready. Inputs:', this._decSession.inputNames,
                '→ Outputs:', this._decSession.outputNames);

            this.isInitialized = true;
            onProgress(100);
        } catch (err) {
            console.error('[SAMSegmentor] Initialization failed:', err);
            throw err;
        } finally {
            this.isInitializing = false;
        }
    }

    /**
     * Runs the image encoder on a video frame or ImageBitmap.
     * Must be called once per keyframe before calling segment().
     * Stores embeddings internally for reuse.
     * @param {ImageBitmap|HTMLVideoElement|HTMLCanvasElement} source
     */
    async encodeFrame(source) {
        if (!this.isInitialized) throw new Error('[SAMSegmentor] Not initialized — call init() first.');

        // 1. Draw source to 1024×1024 offscreen canvas
        this._offCtx.drawImage(source, 0, 0, INPUT_SIZE, INPUT_SIZE);
        const { data } = this._offCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);

        // 2. Build [1, 3, 1024, 1024] float32 tensor with ImageNet normalization
        const N = INPUT_SIZE * INPUT_SIZE;
        const tensor = new Float32Array(3 * N);
        for (let i = 0; i < N; i++) {
            const p = i * 4;
            tensor[i]         = (data[p]     / 255 - MEAN[0]) / STD[0]; // R
            tensor[N + i]     = (data[p + 1] / 255 - MEAN[1]) / STD[1]; // G
            tensor[N * 2 + i] = (data[p + 2] / 255 - MEAN[2]) / STD[2]; // B
        }

        // 3. Run encoder — actual input name is 'pixel_values' per Xenova vision_encoder model
        const imageTensor = new ort.Tensor('float32', tensor, [1, 3, INPUT_SIZE, INPUT_SIZE]);
        this._embeddings = await this._encSession.run({ pixel_values: imageTensor });
    }

    /**
     * Segments the previously encoded frame at the given tap coordinate.
     * @param {number} tapX   - pixel X in the original video/frame
     * @param {number} tapY   - pixel Y in the original video/frame
     * @param {number} frameW - original frame width
     * @param {number} frameH - original frame height
     * @returns {Promise<Uint8Array>} Binary mask (1=foreground), length = frameW * frameH
     */
    async segment(tapX, tapY, frameW, frameH) {
        if (!this._embeddings) throw new Error('[SAMSegmentor] encodeFrame() must be called before segment().');

        // Map tap to 1024×1024 encoder space
        const px = (tapX / frameW) * INPUT_SIZE;
        const py = (tapY / frameH) * INPUT_SIZE;

        // Xenova decoder expects:
        //   image_embeddings  [1, 256, 64, 64]   — from encoder
        //   point_coords      [1, N, 2]           — foreground point
        //   point_labels      [1, N]              — 1 = foreground
        const embedding   = this._embeddings[this._encSession.outputNames[0]];
        const pointCoords = new ort.Tensor('float32', new Float32Array([px, py]), [1, 1, 2]);
        const pointLabels = new ort.Tensor('float32', new Float32Array([1.0]),    [1, 1]);

        const decFeeds = {
            image_embeddings: embedding,
            point_coords:     pointCoords,
            point_labels:     pointLabels,
        };

        // Add any extra required inputs dynamically (some exports include mask_input)
        for (const name of this._decSession.inputNames) {
            if (decFeeds[name] !== undefined) continue;
            if (/mask_input/i.test(name) && !/has/i.test(name)) {
                decFeeds[name] = new ort.Tensor('float32', new Float32Array(256 * 256), [1, 1, 256, 256]);
            } else if (/has_mask/i.test(name)) {
                decFeeds[name] = new ort.Tensor('float32', new Float32Array([0.0]), [1]);
            } else if (/orig.*size/i.test(name)) {
                decFeeds[name] = new ort.Tensor('float32', new Float32Array([frameH, frameW]), [1, 2]);
            }
        }

        const decOut = await this._decSession.run(decFeeds);

        // Find the mask output (first output whose name matches "mask", or fallback)
        let maskTensor = null;
        for (const name of this._decSession.outputNames) {
            if (/mask/i.test(name)) { maskTensor = decOut[name]; break; }
        }
        if (!maskTensor) maskTensor = decOut[this._decSession.outputNames[0]];

        const raw  = maskTensor.data;
        const dims = maskTensor.dims;
        const mH   = dims[dims.length - 2];
        const mW   = dims[dims.length - 1];

        // Nearest-neighbour upscale from mask dims → original frame dims
        const out   = new Uint8Array(frameW * frameH);
        const scaleX = mW / frameW;
        const scaleY = mH / frameH;

        for (let y = 0; y < frameH; y++) {
            const sy  = Math.min(Math.floor(y * scaleY), mH - 1);
            const dst = y * frameW;
            const src = sy * mW;
            for (let x = 0; x < frameW; x++) {
                out[dst + x] = raw[src + Math.min(Math.floor(x * scaleX), mW - 1)] > 0 ? 1 : 0;
            }
        }
        return out;
    }

    /**
     * Zeros out all pixels where mask[i] === 0 in-place.
     * @param {ImageData} imageData
     * @param {Uint8Array} mask
     * @returns {ImageData} Same imageData (mutated)
     */
    applyMaskToImageData(imageData, mask) {
        const { data } = imageData;
        for (let i = 0; i < mask.length; i++) {
            if (!mask[i]) {
                const p = i * 4;
                data[p] = data[p + 1] = data[p + 2] = data[p + 3] = 0;
            }
        }
        return imageData;
    }

    /**
     * 3×3 morphological erosion (2 passes) then dilation (1 pass) to remove noisy edges.
     * @param {Uint8Array} mask
     * @param {number} w Width
     * @param {number} h Height
     * @returns {Uint8Array}
     */
    refineMask(mask, w, h) {
        let cur  = new Uint8Array(mask);
        const tmp = new Uint8Array(mask.length);

        for (let pass = 0; pass < 2; pass++) {
            tmp.fill(0);
            for (let y = 1; y < h - 1; y++) {
                const r = y * w;
                for (let x = 1; x < w - 1; x++) {
                    const i = r + x;
                    if (cur[i] &&
                        cur[i - w - 1] && cur[i - w] && cur[i - w + 1] &&
                        cur[i - 1]                   && cur[i + 1] &&
                        cur[i + w - 1] && cur[i + w] && cur[i + w + 1]) tmp[i] = 1;
                }
            }
            cur.set(tmp);
        }

        tmp.fill(0);
        for (let y = 1; y < h - 1; y++) {
            const r = y * w;
            for (let x = 1; x < w - 1; x++) {
                const i = r + x;
                if (cur[i] ||
                    cur[i - w - 1] || cur[i - w] || cur[i - w + 1] ||
                    cur[i - 1]                    || cur[i + 1] ||
                    cur[i + w - 1] || cur[i + w] || cur[i + w + 1]) tmp[i] = 1;
            }
        }
        cur.set(tmp);
        return cur;
    }
}

export const samSegmentor = new SAMSegmentor();
