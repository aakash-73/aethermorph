/**
 * KeyframeSampler.js
 * Decides when to capture a new keyframe from the live video stream.
 * Singleton exported as `keyframeSampler`.
 */

class KeyframeSampler {
    constructor() {
        this._lastKeyframe = null;      // Stores last captured ImageData
        this._lastPose = null;          // Stores last estimated camera pose
        this._minIntervalMs = 500;       // Minimum 500ms between keyframes
        this._lastCaptureTime = 0;
        this._captureHistory = [];      // Stores timestamps of recent captures for rate checking
    }

    /**
     * Computes whether the camera has moved enough to capture a new keyframe.
     * Samples 200 random pixels to check mean absolute difference (grayscale variance).
     * @param {ImageData} currentImageData
     * @returns {boolean} True if motion threshold (>12%) is exceeded and interval is valid.
     */
    shouldCapture(currentImageData) {
        const now = Date.now();
        
        // 1. Minimum time interval check
        if (now - this._lastCaptureTime < this._minIntervalMs) {
            return false;
        }

        // 2. First keyframe is always captured immediately
        if (this._lastKeyframe === null) {
            return true;
        }

        const width = currentImageData.width;
        const height = currentImageData.height;
        const numPixels = width * height;
        const lastData = this._lastKeyframe.data;
        const currData = currentImageData.data;

        // 3. Compute frame difference score from 200 random pixel samples
        let diffSum = 0;
        const numSamples = 200;

        for (let s = 0; s < numSamples; s++) {
            const idx = Math.floor(Math.random() * numPixels);
            const pixelIdx = idx * 4;

            // Compute grayscale via standard luminance weights (0.299R + 0.587G + 0.114B)
            const grayLast = (0.299 * lastData[pixelIdx] + 0.587 * lastData[pixelIdx + 1] + 0.114 * lastData[pixelIdx + 2]) / 255;
            const grayCurr = (0.299 * currData[pixelIdx] + 0.587 * currData[pixelIdx + 1] + 0.114 * currData[pixelIdx + 2]) / 255;

            diffSum += Math.abs(grayLast - grayCurr);
        }

        const differenceScore = diffSum / numSamples;

        // If difference score is greater than 0.12 (12% change), enough movement detected
        return differenceScore > 0.12;
    }

    /**
     * Registers a successfully captured keyframe and camera pose.
     * Performs automatic accumulation throttling if rate exceeds 4 frames per second.
     * @param {ImageData} imageData
     * @param {CameraPose} pose
     */
    registerCapture(imageData, pose) {
        const now = Date.now();
        this._lastKeyframe = imageData;
        this._lastPose = pose;
        this._lastCaptureTime = now;
        
        this._captureHistory.push(now);
        
        // Filter capture history to the last 1 second (1000ms)
        this._captureHistory = this._captureHistory.filter(t => now - t < 1000);
        
        // If shouldCapture() returned true more than 4 times per second on a high-end device,
        // automatically increase _minIntervalMs to 750 to prevent runaway keyframe accumulation
        if (this._captureHistory.length > 4) {
            console.warn('[KeyframeSampler] High capture rate detected (>4/sec). Throttling _minIntervalMs to 750ms.');
            this._minIntervalMs = 750;
        }
    }

    /**
     * Dynamically adjusts the capture rate interval.
     * @param {number} ms - interval in milliseconds
     */
    setMinInterval(ms) {
        this._minIntervalMs = ms;
    }
}

export const keyframeSampler = new KeyframeSampler();
