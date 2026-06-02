/**
 * DepthEstimator.js
 * Runs monocular depth inference on ImageBitmap frames using Depth Anything v2 Small
 * via ONNX Runtime Web. Caches the model in localStorage as a base64 string.
 * Sequentially processes all 6 captured frames to avoid GPU memory pressure.
 */

import * as ort from 'onnxruntime-web';

// Configure the wasm path before any inference or session creation
ort.env.wasm.wasmPaths = '/ort-wasm/';

const MODEL_URL        = 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_fp16.onnx';
const MODEL_URL_MIRROR = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3/models/onnx-community/depth-anything-v2-small/onnx/model_fp16.onnx';
const CACHE_KEY  = 'aetherscan_depth_model_v2_small';
const INPUT_SIZE  = 518;
const OUTPUT_SIZE = 512;

// Safe conversion utilities for large files (no stack overflow)
function arrayBufferToBase64(buffer) {
    const bytes = new Uint8Array(buffer);
    let binary = '';
    const len = bytes.byteLength;
    const chunk = 8192;
    for (let i = 0; i < len; i += chunk) {
        const sub = bytes.subarray(i, i + chunk);
        binary += String.fromCharCode.apply(null, sub);
    }
    return btoa(binary);
}

function base64ToArrayBuffer(base64) {
    const binaryString = atob(base64);
    const len = binaryString.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) {
        bytes[i] = binaryString.charCodeAt(i);
    }
    return bytes.buffer;
}

class DepthEstimator {
    constructor() {
        this.session = null;
        this.canvas = null;
        this.ctx = null;
        this.isInitializing = false;
        this.isInitialized = false;
    }

    /**
     * Initializes the ONNX inference session.
     * Checks localStorage for cached model. If missing, downloads it with progress updates.
     * @param {function(number): void} onProgress - Callback with download progress percentage
     * @returns {Promise<void>}
     */
    async init(onProgress = () => {}) {
        if (this.isInitialized) {
            onProgress(100);
            return;
        }

        // Prevent parallel initialization attempts
        if (this.isInitializing) {
            while (this.isInitializing) {
                await new Promise(resolve => setTimeout(resolve, 50));
            }
            return;
        }

        this.isInitializing = true;

        try {
            // Setup offscreen canvas for resizing inputs to 518x518
            this.canvas = document.createElement('canvas');
            this.canvas.width = INPUT_SIZE;
            this.canvas.height = INPUT_SIZE;
            this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });

            let modelBuffer = null;
            const cachedModel = localStorage.getItem(CACHE_KEY);

            if (cachedModel) {
                console.log('[DepthEstimator] Loading model from localStorage cache...');
                try {
                    modelBuffer = base64ToArrayBuffer(cachedModel);
                    onProgress(100);
                } catch (err) {
                    console.error('[DepthEstimator] Failed to decode cached model. Fetching fresh...', err);
                    localStorage.removeItem(CACHE_KEY);
                }
            }

            if (!modelBuffer) {
                // Try primary URL, then fall back to jsDelivr mirror on network failure
                const urlsToTry = [MODEL_URL, MODEL_URL_MIRROR];
                let lastFetchErr = null;

                for (let urlIdx = 0; urlIdx < urlsToTry.length; urlIdx++) {
                    const url = urlsToTry[urlIdx];
                    const label = urlIdx === 0 ? 'HuggingFace' : 'jsDelivr mirror';
                    console.log(`[DepthEstimator] Fetching model from ${label}: ${url}`);
                    try {
                        const response = await fetch(url);
                        if (!response.ok) {
                            throw new Error(`HTTP ${response.status} ${response.statusText}`);
                        }

                        const contentLength = response.headers.get('content-length');
                        const totalBytes = contentLength ? parseInt(contentLength, 10) : 0;
                        let loadedBytes = 0;

                        const reader = response.body.getReader();
                        const chunks = [];

                        while (true) {
                            const { done, value } = await reader.read();
                            if (done) break;
                            chunks.push(value);
                            loadedBytes += value.length;
                            if (totalBytes > 0) {
                                const pct = Math.round((loadedBytes / totalBytes) * 100);
                                onProgress(pct);
                            }
                        }

                        const combined = new Uint8Array(loadedBytes);
                        let offset = 0;
                        for (const chunk of chunks) {
                            combined.set(chunk, offset);
                            offset += chunk.length;
                        }
                        modelBuffer = combined.buffer;
                        lastFetchErr = null;
                        break; // success — stop trying URLs

                    } catch (fetchErr) {
                        console.warn(`[DepthEstimator] Fetch from ${label} failed:`, fetchErr.message);
                        lastFetchErr = fetchErr;
                    }
                }

                if (!modelBuffer) {
                    throw lastFetchErr ?? new Error('All model download attempts failed.');
                }

                // Try to cache in localStorage with graceful fallback
                try {
                    console.log('[DepthEstimator] Caching model to localStorage...');
                    const base64Str = arrayBufferToBase64(modelBuffer);
                    localStorage.setItem(CACHE_KEY, base64Str);
                    console.log('[DepthEstimator] Model successfully cached.');
                } catch (cacheErr) {
                    console.warn('[DepthEstimator] Failed to cache model in localStorage (quota exceeded or disallowed):', cacheErr.message);
                }
            }

            console.log('[DepthEstimator] Creating ONNX session (providers: WebGPU, WASM)...');
            this.session = await ort.InferenceSession.create(modelBuffer, {
                executionProviders: ['webgpu', 'wasm'],
                graphOptimizationLevel: 'all'
            });

            this.isInitialized = true;
            console.log('[DepthEstimator] Initialization complete. Session is ready.');
        } catch (err) {
            console.error('[DepthEstimator] Initialization failed:', err);
            throw err;
        } finally {
            this.isInitializing = false;
        }
    }

    /**
     * Estimates depth for a single ImageBitmap frame.
     * @param {ImageBitmap} imageBitmap - The 512x512 input frame
     * @returns {Promise<Float32Array>} - Normalized depth map [0, 1] of size 512x512
     */
    async estimateDepth(imageBitmap) {
        if (!this.isInitialized || !this.session) {
            throw new Error('[DepthEstimator] Estimator not initialized. Call init() first.');
        }

        // 1. Draw ImageBitmap to 518x518 offscreen canvas
        this.ctx.drawImage(imageBitmap, 0, 0, INPUT_SIZE, INPUT_SIZE);

        // 2. Extract pixel data
        const imgData = this.ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
        const { data } = imgData;

        // 3. Build input tensor shape [1, 3, 518, 518] with ImageNet normalization
        // mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225]
        const size = INPUT_SIZE * INPUT_SIZE;
        const inputData = new Float32Array(3 * size);
        
        const mean = [0.485, 0.456, 0.406];
        const std = [0.229, 0.224, 0.225];

        const rOffset = 0;
        const gOffset = size;
        const bOffset = size * 2;

        for (let i = 0; i < size; i++) {
            const pixelIdx = i * 4;
            const r = data[pixelIdx] / 255;
            const g = data[pixelIdx + 1] / 255;
            const b = data[pixelIdx + 2] / 255;

            inputData[rOffset + i] = (r - mean[0]) / std[0];
            inputData[gOffset + i] = (g - mean[1]) / std[1];
            inputData[bOffset + i] = (b - mean[2]) / std[2];
        }

        const inputTensor = new ort.Tensor('float32', inputData, [1, 3, INPUT_SIZE, INPUT_SIZE]);

        // 4. Run session
        const inputNames = this.session.inputNames;
        const inputKey = inputNames[0]; // Usually 'image' or 'input'
        const feeds = { [inputKey]: inputTensor };

        const results = await this.session.run(feeds);
        const outputNames = this.session.outputNames;
        const outputKey = outputNames[0];
        const outputTensor = results[outputKey];
        const rawDepthData = outputTensor.data; // Float32Array of size 518*518

        // 5. Resize back from 518x518 to 512x512 via Nearest Neighbor sampling
        const resizedDepth = new Float32Array(OUTPUT_SIZE * OUTPUT_SIZE);
        const scale = INPUT_SIZE / OUTPUT_SIZE; // 518 / 512

        for (let y = 0; y < OUTPUT_SIZE; y++) {
            const srcY = Math.min(Math.floor(y * scale), INPUT_SIZE - 1);
            const rowOffsetDest = y * OUTPUT_SIZE;
            const rowOffsetSrc = srcY * INPUT_SIZE;

            for (let x = 0; x < OUTPUT_SIZE; x++) {
                const srcX = Math.min(Math.floor(x * scale), INPUT_SIZE - 1);
                resizedDepth[rowOffsetDest + x] = rawDepthData[rowOffsetSrc + srcX];
            }
        }

        // 6. Normalize to [0, 1] range via min-max normalization
        let minVal = Infinity;
        let maxVal = -Infinity;
        for (let i = 0; i < resizedDepth.length; i++) {
            const val = resizedDepth[i];
            if (val < minVal) minVal = val;
            if (val > maxVal) maxVal = val;
        }

        const range = maxVal - minVal;
        if (range > 0) {
            for (let i = 0; i < resizedDepth.length; i++) {
                resizedDepth[i] = (resizedDepth[i] - minVal) / range;
            }
        } else {
            resizedDepth.fill(0);
        }

        return resizedDepth;
    }

    /**
     * Processes an array of ImageBitmap frames sequentially.
     * @param {ImageBitmap[]} imageBitmaps - The 6 captured frames
     * @param {function(number, number): void} onProgress - Callback with (completedCount, totalCount)
     * @returns {Promise<Float32Array[]>} - The array of 6 depth maps
     */
    async estimateAll(imageBitmaps, onProgress = () => {}) {
        const depthMaps = [];
        const total = imageBitmaps.length;

        for (let i = 0; i < total; i++) {
            const depthMap = await this.estimateDepth(imageBitmaps[i]);
            depthMaps.push(depthMap);
            onProgress(i + 1, total);
        }

        return depthMaps;
    }
}

export const depthEstimator = new DepthEstimator();
