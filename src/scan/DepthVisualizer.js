/**
 * DepthVisualizer.js
 * Visual debug tool for AetherMorph's depth maps.
 * Renders individual Float32Array depth maps onto canvases in grayscale
 * and generates a gorgeous fullscreen 2x3 grid overlay to verify outputs.
 */

const POSES = ['FRONT', 'BACK', 'LEFT', 'RIGHT', 'TOP', 'BOTTOM'];

class DepthVisualizer {
    /**
     * Renders a Float32Array depth map to a canvas as a grayscale image.
     * @param {Float32Array} float32Array - The 512x512 depth map [0, 1]
     * @param {HTMLCanvasElement} canvasElement - The canvas to draw onto
     */
    renderDepthMap(float32Array, canvasElement) {
        if (!canvasElement || !float32Array) return;

        const size = 512;
        canvasElement.width = size;
        canvasElement.height = size;

        const ctx = canvasElement.getContext('2d');
        const imgData = ctx.createImageData(size, size);
        const data = imgData.data;

        for (let i = 0; i < float32Array.length; i++) {
            const val = Math.min(255, Math.max(0, Math.round(float32Array[i] * 255)));
            const idx = i * 4;
            data[idx]     = val; // R (Near = White, Far = Black)
            data[idx + 1] = val; // G
            data[idx + 2] = val; // B
            data[idx + 3] = 255; // A (Fully opaque)
        }

        ctx.putImageData(imgData, 0, 0);
    }

    /**
     * Creates and displays a premium 2x3 grid overlay showing all 6 depth maps.
     * Supports both raw Float32Array arrays and ScannedFrame objects.
     * @param {Float32Array[]|Object[]} depthMaps - The 6 depth maps or frame objects
     */
    renderAll(depthMaps) {
        // Remove existing overlay if any
        const existing = document.getElementById('depth-visualizer-overlay');
        if (existing) existing.remove();

        const overlay = document.createElement('div');
        overlay.id = 'depth-visualizer-overlay';

        // Styling for a premium glassmorphic overlay matching AetherMorph HUD
        const style = document.createElement('style');
        style.id = 'depth-visualizer-styles';
        style.textContent = `
            #depth-visualizer-overlay {
                position: fixed;
                inset: 0;
                z-index: 600;
                background: rgba(2, 2, 10, 0.95);
                backdrop-filter: blur(12px);
                -webkit-backdrop-filter: blur(12px);
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                padding: 24px;
                font-family: 'SF Mono', 'Fira Code', 'Cascadia Code', monospace;
                color: rgba(255, 255, 255, 0.9);
                overflow-y: auto;
            }

            .dv-header {
                text-align: center;
                margin-bottom: 20px;
                user-select: none;
            }

            .dv-title {
                font-size: 16px;
                letter-spacing: 0.25em;
                color: #7eb8ff;
                text-transform: uppercase;
                margin-bottom: 6px;
                text-shadow: 0 0 10px rgba(126, 184, 255, 0.4);
            }

            .dv-subtitle {
                font-size: 9px;
                letter-spacing: 0.1em;
                color: rgba(255, 255, 255, 0.4);
                text-transform: uppercase;
            }

            .dv-grid {
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                gap: 16px;
                width: 100%;
                max-width: 900px;
                margin-bottom: 24px;
            }

            @media (max-width: 768px) {
                .dv-grid {
                    grid-template-columns: repeat(2, 1fr);
                    gap: 12px;
                }
            }

            .dv-card {
                background: rgba(8, 8, 16, 0.6);
                border: 0.5px solid rgba(255, 255, 255, 0.08);
                border-radius: 10px;
                padding: 10px;
                display: flex;
                flex-direction: column;
                align-items: center;
                gap: 8px;
                box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5);
            }

            .dv-canvas {
                width: 100%;
                aspect-ratio: 1/1;
                background: #000;
                border-radius: 6px;
                border: 0.5px solid rgba(255, 255, 255, 0.05);
            }

            .dv-label {
                font-size: 10px;
                letter-spacing: 0.12em;
                color: rgba(255, 255, 255, 0.5);
                text-transform: uppercase;
            }

            .dv-close-btn {
                background: rgba(126, 184, 255, 0.08);
                border: 0.5px solid rgba(126, 184, 255, 0.25);
                color: #7eb8ff;
                font-family: inherit;
                font-size: 10px;
                letter-spacing: 0.15em;
                padding: 10px 24px;
                border-radius: 6px;
                cursor: pointer;
                text-transform: uppercase;
                transition: all 0.15s;
                box-shadow: 0 0 12px rgba(126, 184, 255, 0.05);
            }

            .dv-close-btn:hover {
                background: rgba(126, 184, 255, 0.18);
                color: #ffffff;
                box-shadow: 0 0 16px rgba(126, 184, 255, 0.2);
            }

            .dv-close-btn:active {
                transform: scale(0.96);
            }
        `;
        document.head.appendChild(style);

        // Header
        const header = document.createElement('div');
        header.className = 'dv-header';
        header.innerHTML = `
            <div class="dv-title">DEPTH MAPS VERIFICATION</div>
            <div class="dv-subtitle">Phase 2 output: Greyscale disparity projections</div>
        `;
        overlay.appendChild(header);

        // Grid
        const grid = document.createElement('div');
        grid.className = 'dv-grid';

        for (let i = 0; i < 6; i++) {
            const card = document.createElement('div');
            card.className = 'dv-card';

            const canvas = document.createElement('canvas');
            canvas.className = 'dv-canvas';

            const label = document.createElement('div');
            label.className = 'dv-label';
            label.textContent = POSES[i];

            card.appendChild(canvas);
            card.appendChild(label);
            grid.appendChild(card);

            // Fetch depthMap data array from either raw arrays or ScannedFrame objects
            const item = depthMaps[i];
            const rawArray = item && item.depthMap ? item.depthMap : item;

            if (rawArray) {
                // Defer rendering slightly to let DOM attach and styles apply
                setTimeout(() => this.renderDepthMap(rawArray, canvas), 50);
            } else {
                console.warn(`[DepthVisualizer] Missing depth map data for index ${i}`);
            }
        }

        overlay.appendChild(grid);

        // Close button
        const closeBtn = document.createElement('button');
        closeBtn.className = 'dv-close-btn';
        closeBtn.textContent = 'CLOSE PREVIEW';
        closeBtn.addEventListener('click', () => {
            overlay.remove();
            style.remove();
        });
        overlay.appendChild(closeBtn);

        document.body.appendChild(overlay);
    }
}

export const depthVisualizer = new DepthVisualizer();
