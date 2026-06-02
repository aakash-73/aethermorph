/**
 * CaptureManager.js
 * Handles getUserMedia camera access, frame capture to 512×512 ImageBitmaps,
 * and clean stream teardown. Singleton exported as `captureManager`.
 */

const CAPTURE_SIZE = 512;
const TOTAL_FRAMES = 6;

class CaptureManager {
    constructor() {
        this.frames = [];
        this._stream = null;
        this._video = null;
        this._offscreen = null;
        this._ctx = null;
        this._onComplete = null;
        this._onError = null;
    }

    /**
     * Requests the camera, attaches it to the provided <video> element,
     * and returns a Promise that resolves once the video is playing.
     * @param {HTMLVideoElement} videoEl — The live preview element in the modal
     * @returns {Promise<void>}
     */
    async start(videoEl) {
        this.frames = [];
        this._video = videoEl;

        // Build offscreen canvas once
        this._offscreen = document.createElement('canvas');
        this._offscreen.width = CAPTURE_SIZE;
        this._offscreen.height = CAPTURE_SIZE;
        this._ctx = this._offscreen.getContext('2d');

        // Request rear camera; fall back to any camera on desktop
        const constraints = {
            video: {
                facingMode: { ideal: 'environment' },
                width:  { ideal: 1280 },
                height: { ideal: 720 },
            },
            audio: false,
        };

        try {
            this._stream = await navigator.mediaDevices.getUserMedia(constraints);
        } catch (_) {
            // Graceful desktop fallback — try without facingMode
            this._stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        }

        this._video.srcObject = this._stream;

        await new Promise((resolve, reject) => {
            this._video.oncanplay = resolve;
            this._video.onerror  = reject;
        });

        await this._video.play();
    }

    /**
     * Captures the current video frame, crops it to a centred square, scales
     * to 512×512, and stores the resulting ImageBitmap in this.frames[].
     * Returns the captured ImageBitmap (or null on error).
     * @returns {Promise<ImageBitmap|null>}
     */
    async captureFrame() {
        if (!this._video || !this._ctx) return null;

        const vw = this._video.videoWidth  || this._video.clientWidth;
        const vh = this._video.videoHeight || this._video.clientHeight;

        // Centre-crop to square
        const side = Math.min(vw, vh);
        const sx = (vw - side) / 2;
        const sy = (vh - side) / 2;

        this._ctx.drawImage(this._video, sx, sy, side, side, 0, 0, CAPTURE_SIZE, CAPTURE_SIZE);

        let bitmap = null;
        try {
            bitmap = await createImageBitmap(this._offscreen);
        } catch (e) {
            console.error('[CaptureManager] createImageBitmap failed:', e);
            return null;
        }

        this.frames.push(bitmap);

        if (this.frames.length >= TOTAL_FRAMES) {
            this.stop();
        }

        return bitmap;
    }

    /**
     * Stops all camera tracks and releases the stream.
     */
    stop() {
        if (this._stream) {
            this._stream.getTracks().forEach(t => t.stop());
            this._stream = null;
        }
        if (this._video) {
            this._video.srcObject = null;
            this._video = null;
        }
    }

    /** True once all 6 frames have been captured. */
    get isComplete() {
        return this.frames.length >= TOTAL_FRAMES;
    }

    /** How many frames have been captured so far. */
    get capturedCount() {
        return this.frames.length;
    }
}

export const captureManager = new CaptureManager();
