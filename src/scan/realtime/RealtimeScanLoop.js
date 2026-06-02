/**
 * RealtimeScanLoop.js
 * The main real-time scan orchestrator. Runs on requestAnimationFrame.
 * Singleton exported as `realtimeScanLoop`.
 */

import { samSegmentor } from '../segmentation/SAMSegmentor.js';
import { keyframeSampler } from './KeyframeSampler.js';
import { visualOdometer } from './VisualOdometer.js';
import { liveTriangulator } from './LiveTriangulator.js';

class RealtimeScanLoop {
    constructor() {
        this._running = false;
        this._tapMask = null;         // Set when user taps and segments
        this._onCloudUpdate = null;   // Callback fired when cloud has new points
        
        this._canvas = null;
        this._ctx = null;
        
        this._tapX = 0;               // Stored normalized X coordinate
        this._tapY = 0;               // Stored normalized Y coordinate
        this._keyframeCounter = 0;
        
        // Telemetry callbacks for ScanUI integration
        this._onSegmented = null;
        this._onTrackingLost = null;
        this._activeVideo = null;
    }

    /**
     * Registers UI telemetry events.
     * @param {function(Uint8Array, number, number): void} onSegmented - Fired when tap-to-segment yields a mask
     * @param {function(boolean): void} onTrackingLost - Fired with true/false when tracking is lost/recovered
     */
    registerCallbacks(onSegmented, onTrackingLost) {
        this._onSegmented = onSegmented;
        this._onTrackingLost = onTrackingLost;
    }

    /**
     * Starts the real-time scanning loop.
     * @param {HTMLVideoElement} videoElement - Live camera feed element
     * @param {function(Object): void} onCloudUpdate - Callback when triangulated point cloud changes
     */
    start(videoElement, onCloudUpdate) {
        if (this._running) return;
        
        this._running = true;
        this._onCloudUpdate = onCloudUpdate;
        this._activeVideo = videoElement;
        
        // Setup offscreen canvas at 1280x720 for image data sampling
        this._canvas = document.createElement('canvas');
        this._canvas.width = 1280;
        this._canvas.height = 720;
        this._ctx = this._canvas.getContext('2d', { willReadFrequently: true });
        
        // Reset odometry, triangulation, and keyframe counters
        visualOdometer.reset();
        liveTriangulator.reset();
        keyframeSampler.setMinInterval(500); // Reset interval
        this._keyframeCounter = 0;
        
        // Begin RAF loop
        requestAnimationFrame(this._loop.bind(this));
        console.log('[RealtimeScanLoop] Loop successfully started.');
    }

    /**
     * The recursive RequestAnimationFrame loop body.
     * Processes frames at 60 FPS, sampling keyframes and triangulating in background.
     * @private
     */
    async _loop() {
        if (!this._running || !this._activeVideo) return;

        try {
            // 1. Draw videoElement to offscreen canvas (1280x720)
            this._ctx.drawImage(this._activeVideo, 0, 0, 1280, 720);

            // 2. Extract ImageData from canvas
            const imageData = this._ctx.getImageData(0, 0, 1280, 720);

            // 3. Call KeyframeSampler.shouldCapture()
            if (keyframeSampler.shouldCapture(imageData)) {
                let mask = null;

                // 4. Handle tap-to-segment mask tracking
                if (this._tapMask !== null) {
                    this._keyframeCounter++;
                    
                    // Re-segment every 5th keyframe using the stored prompt point coordinates
                    // to account for translation, parallax, and rotation
                    if (this._keyframeCounter % 5 === 0 && this._tapX > 0) {
                        try {
                            const bitmap = await createImageBitmap(imageData);
                            await samSegmentor.encodeFrame(bitmap);
                            bitmap.close();

                            const reMask = await samSegmentor.segment(
                                this._tapX * 1280,
                                this._tapY * 720,
                                1280,
                                720
                            );
                            this._tapMask = samSegmentor.refineMask(reMask, 1280, 720);

                            // Trigger UI overlay redraw
                            if (typeof this._onSegmented === 'function') {
                                this._onSegmented(this._tapMask, 1280, 720);
                            }
                        } catch (segmentErr) {
                            console.warn('[RealtimeScanLoop] Re-segmentation failed:', segmentErr.message);
                        }
                    }
                    
                    mask = this._tapMask;
                    
                    // 5. Apply mask to restrict feature detection strictly to the object
                    samSegmentor.applyMaskToImageData(imageData, mask);
                }

                // 6. Estimate pose tracking via VisualOdometer
                const result = visualOdometer.processKeyframe(imageData, mask);

                if (result.status === 'LOST') {
                    // 7. Fire TRACKING LOST warning in UI
                    if (typeof this._onTrackingLost === 'function') {
                        this._onTrackingLost(true);
                    }
                } else if (result.status === 'OK') {
                    if (typeof this._onTrackingLost === 'function') {
                        this._onTrackingLost(false);
                    }

                    // Register this successful capture
                    keyframeSampler.registerCapture(imageData, result.pose);

                    // 8. Triangulate matches once at least 2 camera poses are registered
                    const poses = visualOdometer.getPoses();
                    if (poses.length >= 2) {
                        const triangStats = liveTriangulator.addKeyframe(
                            result.prevFeatures,
                            result.currFeatures,
                            result.matches,
                            result.prevPose,
                            result.currPose
                        );

                        // 9. Fire cloud updates if new 3D points are registered
                        if (triangStats.newPointsAdded > 0) {
                            const cloud = liveTriangulator.getCloud();
                            // Primary callback: ScanUI stats (set via start())
                            if (typeof this._onCloudUpdate === 'function') this._onCloudUpdate(cloud);
                            // Secondary callback: particle GPU write (set externally by main.jsx)
                            if (typeof this._onCloudUpdateWired === 'function') this._onCloudUpdateWired(cloud);
                        }
                    }
                }
            }
        } catch (err) {
            console.error('[RealtimeScanLoop] Frame processing error in loop:', err);
        }

        // 10. Request next loop frame
        if (this._running) {
            requestAnimationFrame(this._loop.bind(this));
        }
    }

    /**
     * Executes tap-to-focus segmentation at the user's clicked coordinate.
     * Runs SAM 2 encode & segment, refines with morph operations, and stores the mask.
     * @param {number} tapX - screen click X coordinate
     * @param {number} tapY - screen click Y coordinate
     * @param {number} videoWidth - video element width
     * @param {number} videoHeight - video element height
     * @param {HTMLVideoElement} videoElement - target video feed element
     */
    async setTapPoint(tapX, tapY, videoWidth, videoHeight, videoElement) {
        try {
            console.log(`[RealtimeScanLoop] Tapping object at coordinates: X=${tapX}, Y=${tapY}`);
            
            // 1. Grab current video frame as ImageBitmap
            const bitmap = await createImageBitmap(videoElement);
            
            // 2. Encode image to SAM 2 embeddings
            await samSegmentor.encodeFrame(bitmap);
            bitmap.close();
            
            // 3. Segment the image at tap coordinates
            const mask = await samSegmentor.segment(tapX, tapY, videoWidth, videoHeight);
            
            // 4. Refine mask via morphological erosion and dilation
            this._tapMask = samSegmentor.refineMask(mask, videoWidth, videoHeight);
            
            // 5. Store normalized coordinates for active keyframe tracking
            this._tapX = tapX / videoWidth;
            this._tapY = tapY / videoHeight;
            this._keyframeCounter = 0;
            
            // 6. Trigger mask overlay redraw in UI
            if (typeof this._onSegmented === 'function') {
                this._onSegmented(this._tapMask, videoWidth, videoHeight);
            }
        } catch (err) {
            console.error('[RealtimeScanLoop] Tap segmentation failed:', err);
            throw err;
        }
    }

    /**
     * Stops the real-time scanning loop.
     * @returns {Object} Final centered and scaled 3D point cloud
     */
    stop() {
        this._running = false;
        this._activeVideo = null;
        console.log('[RealtimeScanLoop] Loop successfully stopped.');
        return liveTriangulator.getCloud();
    }

    /**
     * Resets the scan loop variables and masks.
     */
    reset() {
        visualOdometer.reset();
        liveTriangulator.reset();
        this._tapMask = null;
        this._tapX = 0;
        this._tapY = 0;
        this._keyframeCounter = 0;
        if (typeof this._onTrackingLost === 'function') {
            this._onTrackingLost(false);
        }
        console.log('[RealtimeScanLoop] Mask & tracking states fully reset.');
    }
}

export const realtimeScanLoop = new RealtimeScanLoop();
