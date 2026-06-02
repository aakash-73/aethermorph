/**
 * ScanUI.js
 * Redesigned for real-time visual odometry and tap-to-focus object isolation.
 * Builds a gorgeous glassmorphic fullscreen modal entirely in JS.
 * Singleton exported as `scanUI`.
 */

import { scanDebugger }        from './ScanDebugger.js';
import { realtimeScanLoop }    from './realtime/RealtimeScanLoop.js';
import { liveTriangulator }    from './realtime/LiveTriangulator.js';
import { samSegmentor }        from './segmentation/SAMSegmentor.js';
import { visualOdometer }      from './realtime/VisualOdometer.js';
import { captureManager }      from './CaptureManager.js';

// ── Premium Glassmorphism & Cyberpunk Neon CSS ─────────────────────────────
const CSS = `
/* ── Fullscreen Overlay ── */
#scan-overlay {
    position: fixed;
    inset: 0;
    z-index: 500;
    background: rgba(4, 4, 10, 0.94);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 24px;
    font-family: 'Outfit', 'Inter', 'SF Pro Display', sans-serif;
    color: #ffffff;
    user-select: none;
    overflow: hidden;
}

/* ── Cancel Button ── */
#scan-cancel {
    position: absolute;
    top: 24px;
    right: 28px;
    background: rgba(255, 255, 255, 0.03);
    border: 0.5px solid rgba(255, 255, 255, 0.1);
    border-radius: 50%;
    color: rgba(255, 255, 255, 0.6);
    font-size: 16px;
    width: 40px;
    height: 40px;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
}
#scan-cancel:hover {
    background: rgba(255, 255, 255, 0.1);
    color: #ffffff;
    transform: scale(1.08);
}

/* ── Instructions Panel ── */
#scan-pose-wrap {
    text-align: center;
    max-width: 90vw;
}
#scan-pose-label {
    font-size: 20px;
    font-weight: 700;
    letter-spacing: 0.15em;
    color: #7eb8ff;
    text-transform: uppercase;
    margin-bottom: 8px;
    text-shadow: 0 0 10px rgba(126, 184, 255, 0.4);
}
#scan-pose-hint {
    font-size: 11px;
    letter-spacing: 0.08em;
    color: rgba(255, 255, 255, 0.45);
    text-transform: uppercase;
}

/* ── Dual-Layer Video Container ── */
#scan-video-wrap {
    position: relative;
    width: min(560px, 92vw);
    aspect-ratio: 16/9;
    border-radius: 16px;
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.08);
    background: #000;
    box-shadow: 0 0 50px rgba(0, 210, 255, 0.08), inset 0 0 20px rgba(255, 255, 255, 0.03);
    cursor: crosshair;
    transition: transform 0.3s ease;
}
#scan-video {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}

/* Teal Mask Overlay Canvas */
#scan-overlay-canvas {
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: 5;
}

/* ── Spinner / Identification Overlay ── */
#scan-spinner-overlay {
    position: absolute;
    inset: 0;
    background: rgba(4, 4, 10, 0.7);
    display: none;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 16px;
    z-index: 10;
}
.scan-spinner {
    width: 48px;
    height: 48px;
    border: 3px solid rgba(0, 210, 255, 0.1);
    border-top: 3px solid #00d2ff;
    border-radius: 50%;
    animation: scan-spin 1s linear infinite;
    box-shadow: 0 0 15px rgba(0, 210, 255, 0.2);
}
@keyframes scan-spin {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}
#scan-spinner-text {
    font-size: 11px;
    letter-spacing: 0.2em;
    color: #00d2ff;
    text-transform: uppercase;
}

/* ── HUD Action Buttons ── */
.scan-btn-group {
    display: flex;
    gap: 16px;
    align-items: center;
    margin-top: 4px;
}
.scan-btn {
    background: linear-gradient(135deg, rgba(126, 184, 255, 0.06), rgba(126, 184, 255, 0.12));
    border: 0.5px solid rgba(126, 184, 255, 0.3);
    color: #7eb8ff;
    font-family: 'SF Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.15em;
    padding: 12px 28px;
    border-radius: 8px;
    cursor: pointer;
    text-transform: uppercase;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
}
.scan-btn:hover {
    background: linear-gradient(135deg, rgba(126, 184, 255, 0.15), rgba(126, 184, 255, 0.25));
    color: #ffffff;
    box-shadow: 0 0 20px rgba(126, 184, 255, 0.25);
    transform: translateY(-1px);
}
.scan-btn:active {
    transform: translateY(1px);
}
.scan-btn.accent-btn {
    background: linear-gradient(135deg, rgba(0, 210, 255, 0.2), rgba(126, 184, 255, 0.15));
    border: 0.5px solid rgba(0, 210, 255, 0.6);
    color: #ffffff;
    box-shadow: 0 0 20px rgba(0, 210, 255, 0.15);
}
.scan-btn.accent-btn:hover {
    background: linear-gradient(135deg, rgba(0, 210, 255, 0.35), rgba(126, 184, 255, 0.25));
    box-shadow: 0 0 25px rgba(0, 210, 255, 0.35);
}
.scan-btn.disabled {
    opacity: 0.35;
    pointer-events: none;
}

/* ── Real-Time Scanning UI ── */
#scan-stats-bar {
    display: none;
    width: min(560px, 92vw);
    background: rgba(255, 255, 255, 0.02);
    border: 0.5px solid rgba(255, 255, 255, 0.06);
    border-radius: 12px;
    padding: 14px 20px;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
    backdrop-filter: blur(10px);
}
.scan-stat-item {
    display: flex;
    flex-direction: column;
    gap: 4px;
}
.scan-stat-val {
    font-family: 'SF Mono', monospace;
    font-size: 15px;
    font-weight: 700;
    color: #ffffff;
}
.scan-stat-label {
    font-size: 9px;
    letter-spacing: 0.1em;
    color: rgba(255, 255, 255, 0.4);
    text-transform: uppercase;
}
.status-tracking { color: #00d2ff; }
.status-lost { color: #ff4d4d; text-shadow: 0 0 10px rgba(255, 77, 77, 0.5); }

/* ── Live Minimap Canvas ── */
#scan-minimap-wrap {
    position: absolute;
    bottom: 24px;
    right: 28px;
    display: none;
    border-radius: 12px;
    overflow: hidden;
    border: 0.5px solid rgba(255, 255, 255, 0.1);
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.5);
    background: #02020a;
}
#scan-minimap {
    width: 120px;
    height: 120px;
    display: block;
}

/* ── Complete Assembly State ── */
#scan-assembly-wrap {
    display: none;
    flex-direction: column;
    align-items: center;
    gap: 20px;
}
#scan-preview-canvas {
    width: 256px;
    height: 256px;
    border-radius: 14px;
    border: 0.5px solid rgba(126, 184, 255, 0.2);
    box-shadow: 0 0 30px rgba(126, 184, 255, 0.15);
    background: #02020a;
}
#scan-assembly-stats {
    font-family: 'SF Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.12em;
    color: rgba(255, 255, 255, 0.5);
    text-align: center;
    line-height: 2.0;
}
`;

class ScanUI {
    constructor() {
        this._overlay           = null;
        this._styleTag          = null;
        
        // DOM Elements
        this._video             = null;
        this._overlayCanvas     = null;
        this._spinnerOverlay    = null;
        this._poseLabel         = null;
        this._poseHint          = null;
        
        // Buttons
        this._btnGroup          = null;
        this._btnScan           = null;
        this._btnRetap          = null;
        
        // Scanning HUD Elements
        this._statsBar          = null;
        this._statPoints        = null;
        this._statViews         = null;
        this._statStatus        = null;
        this._minimapWrap       = null;
        this._minimapCanvas     = null;
        
        // Complete Assembly Panel Elements
        this._assemblyWrap      = null;
        this._previewCanvas     = null;
        this._assemblyStats     = null;
        this._btnLaunch         = null;
        
        // Callback
        this._onFrames         = null; 
        
        // State
        this._state             = 'IDLE'; // IDLE | SEGMENTING | SCANNING | COMPLETE
        this._assembledCloud    = null;
        this._viewsCount        = 0;
        this._pointsCount       = 0;
        this._minimapTimer      = null;
    }

    /**
     * Shows the scan capture modal and initializes the camera feed.
     * @param {function(Object): void} onComplete - Callback when launching the point cloud into AetherMorph
     */
    async show(onComplete) {
        if (this._overlay) return; // Modal already open
        
        this._onFrames = onComplete ?? null;
        this._state = 'IDLE';
        this._assembledCloud = null;
        this._viewsCount = 0;
        this._pointsCount = 0;
        
        this._injectStyles();
        this._buildDOM();
        document.body.appendChild(this._overlay);
        
        // Hook up telemetry callbacks from RealtimeScanLoop
        realtimeScanLoop.registerCallbacks(
            this._onMaskSegmented.bind(this),
            this._onTrackingStatusChange.bind(this)
        );
        
        try {
            await captureManager.start(this._video);
        } catch (err) {
            console.error('[ScanUI] Camera acquisition failed:', err);
            this.hide();
            return;
        }
        
        this._transitionToIdle();
    }

    /** Hides the modal, stops the camera, and resets loop parameters. */
    hide() {
        realtimeScanLoop.stop();
        realtimeScanLoop.reset();
        captureManager.stop();
        
        if (this._overlay) {
            this._overlay.remove();
            this._overlay = null;
        }
        if (this._styleTag) {
            this._styleTag.remove();
            this._styleTag = null;
        }
        
        this._assembledCloud = null;
        this._previewCanvas = null;
        this._assemblyWrap = null;
        this._minimapCanvas = null;
        
        // Clean up any remaining interval timers
        if (this._minimapTimer) {
            clearInterval(this._minimapTimer);
            this._minimapTimer = null;
        }
    }

    // ── Private DOM Construction ────────────────────────────────────────────

    _injectStyles() {
        this._styleTag = document.createElement('style');
        this._styleTag.id = 'scan-ui-styles';
        this._styleTag.textContent = CSS;
        document.head.appendChild(this._styleTag);
    }

    _buildDOM() {
        // Root container
        const overlay = document.createElement('div');
        overlay.id = 'scan-overlay';
        
        // Exit Cancel Button
        const cancelBtn = document.createElement('button');
        cancelBtn.id = 'scan-cancel';
        cancelBtn.textContent = '✕';
        cancelBtn.title = 'Cancel scan';
        cancelBtn.addEventListener('click', () => this.hide());
        overlay.appendChild(cancelBtn);
        
        // Instructions Block
        const poseWrap = document.createElement('div');
        poseWrap.id = 'scan-pose-wrap';
        
        this._poseLabel = document.createElement('div');
        this._poseLabel.id = 'scan-pose-label';
        
        this._poseHint = document.createElement('div');
        this._poseHint.id = 'scan-pose-hint';
        
        poseWrap.appendChild(this._poseLabel);
        poseWrap.appendChild(this._poseHint);
        overlay.appendChild(poseWrap);
        
        // Dual-Layer Video Wrapping
        const videoWrap = document.createElement('div');
        videoWrap.id = 'scan-video-wrap';
        
        this._video = document.createElement('video');
        this._video.id = 'scan-video';
        this._video.playsInline = true;
        this._video.muted       = true;
        this._video.autoplay    = true;
        
        this._overlayCanvas = document.createElement('canvas');
        this._overlayCanvas.id = 'scan-overlay-canvas';
        
        // Tap handler gesture binding
        videoWrap.addEventListener('click', (e) => this._onVideoTap(e));
        videoWrap.addEventListener('touchstart', (e) => this._onVideoTap(e));
        
        // Spinner Overlay inside Video wrapper
        this._spinnerOverlay = document.createElement('div');
        this._spinnerOverlay.id = 'scan-spinner-overlay';
        const spinner = document.createElement('div');
        spinner.className = 'scan-spinner';
        const spinnerText = document.createElement('div');
        spinnerText.id = 'scan-spinner-text';
        spinnerText.textContent = 'IDENTIFYING OBJECT…';
        this._spinnerOverlay.appendChild(spinner);
        this._spinnerOverlay.appendChild(spinnerText);
        
        videoWrap.appendChild(this._video);
        videoWrap.appendChild(this._overlayCanvas);
        videoWrap.appendChild(this._spinnerOverlay);
        overlay.appendChild(videoWrap);
        
        // Dynamic HUD Control Group
        this._btnGroup = document.createElement('div');
        this._btnGroup.className = 'scan-btn-group';
        
        this._btnScan = document.createElement('button');
        this._btnScan.className = 'scan-btn accent-btn';
        this._btnScan.textContent = 'START SCAN';
        this._btnScan.addEventListener('click', () => this._onStartScanning());
        
        this._btnRetap = document.createElement('button');
        this._btnRetap.className = 'scan-btn';
        this._btnRetap.textContent = 'RE-TAP';
        this._btnRetap.addEventListener('click', () => this._onRetap());
        
        this._btnGroup.appendChild(this._btnRetap);
        this._btnGroup.appendChild(this._btnScan);
        overlay.appendChild(this._btnGroup);
        
        // Real-Time Stats Bar
        this._statsBar = document.createElement('div');
        this._statsBar.id = 'scan-stats-bar';
        
        const makeStatItem = (labelText, valId) => {
            const item = document.createElement('div');
            item.className = 'scan-stat-item';
            const val = document.createElement('div');
            val.className = 'scan-stat-val';
            val.id = valId;
            const lbl = document.createElement('div');
            lbl.className = 'scan-stat-label';
            lbl.textContent = labelText;
            item.appendChild(val);
            item.appendChild(lbl);
            return { item, val };
        };
        
        const ptStat = makeStatItem('POINTS', 'scan-stat-pts-val');
        this._statPoints = ptStat.val;
        const vwStat = makeStatItem('VIEWS', 'scan-stat-views-val');
        this._statViews = vwStat.val;
        const stStat = makeStatItem('STATUS', 'scan-stat-status-val');
        this._statStatus = stStat.val;
        
        this._statsBar.appendChild(ptStat.item);
        this._statsBar.appendChild(vwStat.item);
        this._statsBar.appendChild(stStat.item);
        overlay.appendChild(this._statsBar);
        
        // Live Minimap Wrapping
        this._minimapWrap = document.createElement('div');
        this._minimapWrap.id = 'scan-minimap-wrap';
        this._minimapCanvas = document.createElement('canvas');
        this._minimapCanvas.id = 'scan-minimap';
        this._minimapCanvas.width = 120;
        this._minimapCanvas.height = 120;
        this._minimapWrap.appendChild(this._minimapCanvas);
        overlay.appendChild(this._minimapWrap);
        
        // ── Assembly COMPLETE Panel (Initially Hidden) ──────────────────────
        this._assemblyWrap = document.createElement('div');
        this._assemblyWrap.id = 'scan-assembly-wrap';
        
        this._previewCanvas = document.createElement('canvas');
        this._previewCanvas.id = 'scan-preview-canvas';
        this._previewCanvas.width = 256;
        this._previewCanvas.height = 256;
        
        this._assemblyStats = document.createElement('div');
        this._assemblyStats.id = 'scan-assembly-stats';
        
        this._btnLaunch = document.createElement('button');
        this._btnLaunch.className = 'scan-btn accent-btn';
        this._btnLaunch.style.fontSize = '12px';
        this._btnLaunch.style.padding = '14px 36px';
        this._btnLaunch.textContent = '⬡  LAUNCH IN AETHERMORPH';
        this._btnLaunch.addEventListener('click', () => this._onLaunchCloud());
        
        this._assemblyWrap.appendChild(this._previewCanvas);
        this._assemblyWrap.appendChild(this._assemblyStats);
        this._assemblyWrap.appendChild(this._btnLaunch);
        overlay.appendChild(this._assemblyWrap);
        
        this._overlay = overlay;
    }

    // ── Private State Machine Transitions ────────────────────────────────────

    _transitionToIdle() {
        this._state = 'IDLE';
        
        // Instructions
        this._poseLabel.textContent = 'TAP THE OBJECT YOU WANT TO SCAN';
        this._poseLabel.style.display = 'block';
        this._poseHint.textContent  = 'Then move slowly around it';
        this._poseHint.style.display = 'block';
        
        // DOM states
        document.getElementById('scan-video-wrap').style.display = 'block';
        this._spinnerOverlay.style.display = 'none';
        this._btnGroup.style.display = 'none';
        this._statsBar.style.display = 'none';
        this._minimapWrap.style.display = 'none';
        this._assemblyWrap.style.display = 'none';
        
        // Clear overlay canvas
        const ctx = this._overlayCanvas.getContext('2d');
        ctx.clearRect(0, 0, this._overlayCanvas.width, this._overlayCanvas.height);
        
        realtimeScanLoop.reset();
        
        if (this._minimapTimer) {
            clearInterval(this._minimapTimer);
            this._minimapTimer = null;
        }
    }

    _transitionToSegmenting() {
        this._state = 'SEGMENTING';
        this._poseLabel.style.display = 'none';
        this._poseHint.style.display = 'none';
        
        this._spinnerOverlay.style.display = 'flex';
        this._btnGroup.style.display = 'none';
    }

    _transitionToSegmentedReady() {
        this._state = 'SEGMENTING';
        this._spinnerOverlay.style.display = 'none';
        
        this._poseLabel.textContent = 'OBJECT LOCKED — START MOVING AROUND IT';
        this._poseLabel.style.display = 'block';
        this._poseHint.style.display = 'none';
        
        // Show scan option buttons
        this._btnRetap.style.display = 'block';
        this._btnScan.textContent = 'START SCAN';
        this._btnScan.style.display = 'block';
        this._btnGroup.style.display = 'flex';
    }

    _transitionToScanning() {
        this._state = 'SCANNING';
        
        // Setup stats bar
        this._statPoints.textContent = '0';
        this._statViews.textContent  = '0';
        this._statStatus.textContent = 'TRACKING';
        this._statStatus.className   = 'scan-stat-val status-tracking';
        
        // Re-purpose action buttons to: CANCEL and disabled FINISH SCAN
        this._btnRetap.textContent = 'CANCEL';
        this._btnScan.textContent = 'FINISH SCAN';
        this._btnScan.classList.add('disabled'); // Enabled only after 8 keyframes
        
        this._poseLabel.style.display = 'none';
        this._statsBar.style.display = 'flex';
        this._minimapWrap.style.display = 'block';
        
        // ── Start the requestAnimationFrame Real-time Scanning loop ──────────
        realtimeScanLoop.start(this._video, (liveCloud) => {
            this._pointsCount = liveCloud.count;
            this._statPoints.textContent = this._pointsCount.toLocaleString();
            
            // Check views count from Visual Odometer poses
            this._viewsCount = visualOdometer.getPoses().length;
            this._statViews.textContent = this._viewsCount;
            
            // Enable finish scan after minimum 8 keyframes registered
            if (this._viewsCount >= 8) {
                this._btnScan.classList.remove('disabled');
            }
        });
        
        // ── requestIdleCallback Minimap Update loop (every 1 second) ─────────
        if (this._minimapTimer) clearInterval(this._minimapTimer);
        this._minimapTimer = setInterval(() => {
            if (this._state !== 'SCANNING') return;
            
            // Only render when the browser thread is not busy with triangulation
            window.requestIdleCallback(() => {
                const cloud = liveTriangulator.getCloud();
                if (cloud.count > 0 && this._minimapCanvas) {
                    scanDebugger.renderTopDown(cloud.points, cloud.count, this._minimapCanvas);
                }
            });
        }, 1000);
    }

    _transitionToComplete(finalCloud) {
        this._state = 'COMPLETE';
        
        // Stop capture
        captureManager.stop();
        
        // Setup header
        this._poseLabel.textContent = 'POINT CLOUD RECONSTRUCTED';
        this._poseLabel.style.display = 'block';
        this._poseHint.textContent  = 'Telemetries compiled successfully';
        this._poseHint.style.display = 'block';
        
        // Toggle Panels
        document.getElementById('scan-video-wrap').style.display = 'none';
        this._btnGroup.style.display = 'none';
        this._statsBar.style.display = 'none';
        this._minimapWrap.style.display = 'none';
        this._assemblyWrap.style.display = 'flex';
        
        this._assembledCloud = finalCloud;
        
        // Render 256x256 point cloud preview on the canvas
        scanDebugger.renderTopDown(finalCloud.points, finalCloud.count, this._previewCanvas);
        
        // Stats telemetry block
        this._assemblyStats.innerHTML = [
            `POINTS RECONSTRUCTED &nbsp; ${finalCloud.count.toLocaleString()}`,
            `VIEWS REGISTERED &nbsp; ${this._viewsCount}`,
        ].join('<br>');
        
        // Update Action buttons group to: RE-SCAN and LAUNCH
        this._btnRetap.textContent = 'RE-SCAN';
        this._btnRetap.style.display = 'block';
        this._btnScan.style.display = 'none';
        
        this._btnGroup.style.display = 'flex';
    }

    // ── Event Handlers ──────────────────────────────────────────────────────

    async _onVideoTap(e) {
        if (this._state !== 'IDLE' || this._video.readyState < 2) return;
        
        e.preventDefault();
        
        // Resolve click coordinates relative to the video element bounds
        const rect = this._video.getBoundingClientRect();
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        const clientY = e.touches ? e.touches[0].clientY : e.clientY;
        
        const clickX = ((clientX - rect.left) / rect.width) * this._video.videoWidth;
        const clickY = ((clientY - rect.top) / rect.height) * this._video.videoHeight;
        
        this._transitionToSegmenting();
        
        // Fetch model lazy pre-warm wrapper
        try {
            await samSegmentor.init();
            await realtimeScanLoop.setTapPoint(clickX, clickY, this._video.videoWidth, this._video.videoHeight, this._video);
        } catch (err) {
            console.error('[ScanUI] SAM 2 tap segmentation failed:', err);
            this._transitionToIdle();
        }
    }

    _onMaskSegmented(mask, width, height) {
        if (this._state !== 'SEGMENTING' && this._state !== 'SCANNING') return;
        
        // Draw segmented teal overlay onto the layered canvas
        this._overlayCanvas.width = width;
        this._overlayCanvas.height = height;
        const ctx = this._overlayCanvas.getContext('2d');
        ctx.clearRect(0, 0, width, height);
        
        const imgData = ctx.createImageData(width, height);
        const { data } = imgData;
        const len = mask.length;
        
        for (let i = 0; i < len; i++) {
            if (mask[i] === 1) {
                const idx = i * 4;
                // Semi-transparent teal (rgba(29, 158, 117, 0.35))
                data[idx]     = 29;
                data[idx + 1] = 158;
                data[idx + 2] = 117;
                data[idx + 3] = 90; // A ~= 0.35 * 255
            }
        }
        ctx.putImageData(imgData, 0, 0);
        
        if (this._state === 'SEGMENTING') {
            this._transitionToSegmentedReady();
        }
    }

    _onTrackingStatusChange(isLost) {
        if (this._state !== 'SCANNING') return;
        
        if (isLost) {
            this._statStatus.textContent = 'TRACKING LOST';
            this._statStatus.className   = 'scan-stat-val status-lost';
        } else {
            this._statStatus.textContent = 'TRACKING';
            this._statStatus.className   = 'scan-stat-val status-tracking';
        }
    }

    _onStartScanning() {
        if (this._state === 'SEGMENTING' && this._btnScan.textContent === 'START SCAN') {
            this._transitionToScanning();
        } else if (this._state === 'SCANNING' && this._btnScan.textContent === 'FINISH SCAN') {
            // Stop scanning and trigger complete state
            if (this._viewsCount < 8) return; // Safety cutoff
            
            const finalCloud = realtimeScanLoop.stop();
            this._transitionToComplete(finalCloud);
        }
    }

    _onRetap() {
        if (this._state === 'SEGMENTING' && this._btnRetap.textContent === 'RE-TAP') {
            this._transitionToIdle();
        } else if (this._state === 'SCANNING' && this._btnRetap.textContent === 'CANCEL') {
            this._transitionToIdle();
        } else if (this._state === 'COMPLETE' && this._btnRetap.textContent === 'RE-SCAN') {
            this._transitionToIdle();
            // Re-acquire camera
            this.show(this._onFrames);
        }
    }

    _onLaunchCloud() {
        if (!this._assembledCloud) return;
        
        console.log('[ScanUI] Launching real-time scan cloud into AetherMorph Mode 4 ✓', {
            count: this._assembledCloud.count
        });
        
        if (typeof this._onFrames === 'function') {
            this._onFrames(this._assembledCloud);
        }
        
        this.hide();
    }
}

export const scanUI = new ScanUI();
