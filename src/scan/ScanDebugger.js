/**
 * ScanDebugger.js
 * CPU-side point cloud debugging utilities.
 * Handles top-down visual preview mapping (XZ plane) and logs alignment metrics.
 */

class ScanDebugger {
    /**
     * Draws a top-down XZ orthographic projection of the point cloud.
     * Maps [-3.5, 3.5] coordinates to [0, canvasSize].
     * Points are colored by depth intensity (Blue = Far, Red = Near).
     * @param {Float32Array} points - The flat [x,y,z,intensity] array
     * @param {number} count - Valid point count
     * @param {HTMLCanvasElement} canvasElement - Target canvas (256x256)
     */
    renderTopDown(points, count, canvasElement) {
        if (!canvasElement || !points) return;

        const w = canvasElement.width;
        const h = canvasElement.height;
        const ctx = canvasElement.getContext('2d');

        // Clear canvas with deep space blue/black
        ctx.fillStyle = '#02020a';
        ctx.fillRect(0, 0, w, h);

        const imgData = ctx.createImageData(w, h);
        const data = imgData.data;

        // XZ bounding box is [-3.5, 3.5]
        const bound = 3.5;
        const range = bound * 2.0;

        for (let i = 0; i < count; i++) {
            const idx = i * 4;
            const x = points[idx];
            const z = points[idx + 2];
            const intensity = points[idx + 3];

            // Normalize coordinate to [0, 1] then map to canvas dimensions
            const u = Math.round(((x + bound) / range) * (w - 1));
            const v = Math.round(((z + bound) / range) * (h - 1));

            if (u >= 0 && u < w && v >= 0 && v < h) {
                const pixelIdx = (v * w + u) * 4;

                // Color mapping: Blue (intensity = 0.0) -> Red (intensity = 1.0)
                const r = Math.min(255, Math.max(0, Math.round(intensity * 255)));
                const b = Math.min(255, Math.max(0, Math.round((1.0 - intensity) * 255)));

                data[pixelIdx]     = r;   // Red
                data[pixelIdx + 1] = 0;   // Green
                data[pixelIdx + 2] = b;   // Blue
                data[pixelIdx + 3] = 255; // Alpha
            }
        }

        ctx.putImageData(imgData, 0, 0);
    }

    /**
     * Outputs detailed telemetry coordinates analysis to console.
     * @param {Float32Array} points - The flat points array
     * @param {number} count - Valid point count
     * @param {number} scaleFactor - The scale multiplier applied
     */
    logStats(points, count, scaleFactor = 1.0) {
        if (!points || count === 0) {
            console.warn('[ScanDebugger] Empty point cloud dataset.');
            return;
        }

        let minX = Infinity, minY = Infinity, minZ = Infinity;
        let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
        let sumX = 0, sumY = 0, sumZ = 0;

        for (let i = 0; i < count; i++) {
            const idx = i * 4;
            const x = points[idx];
            const y = points[idx + 1];
            const z = points[idx + 2];

            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
            if (z < minZ) minZ = z;
            if (z > maxZ) maxZ = z;

            sumX += x;
            sumY += y;
            sumZ += z;
        }

        const centroidX = sumX / count;
        const centroidY = sumY / count;
        const centroidZ = sumZ / count;

        let maxR = 0;
        for (let i = 0; i < count; i++) {
            const idx = i * 4;
            const x = points[idx];
            const y = points[idx + 1];
            const z = points[idx + 2];
            const r = Math.sqrt(x * x + y * y + z * z);
            if (r > maxR) maxR = r;
        }

        console.log(' ');
        console.log('%c─── [AetherMorph Scan Telemetry] ───', 'color: #7eb8ff; font-weight: bold;');
        console.log(`• Total Points:       ${count.toLocaleString()}`);
        console.log(`• Centroid Position:  [X: ${centroidX.toFixed(4)}, Y: ${centroidY.toFixed(4)}, Z: ${centroidZ.toFixed(4)}]`);
        console.log(`• Bounds X-axis:      [Min: ${minX.toFixed(4)}, Max: ${maxX.toFixed(4)}]`);
        console.log(`• Bounds Y-axis:      [Min: ${minY.toFixed(4)}, Max: ${maxY.toFixed(4)}]`);
        console.log(`• Bounds Z-axis:      [Min: ${minZ.toFixed(4)}, Max: ${maxZ.toFixed(4)}]`);
        console.log(`• Max Sphere Radius:  ${maxR.toFixed(4)} (Sim limit = 3.5)`);
        console.log(`• Applied Scale:      ${scaleFactor.toFixed(4)}x`);
        console.log('%c────────────────────────────────────', 'color: #7eb8ff; font-weight: bold;');
        console.log(' ');
    }
}

export const scanDebugger = new ScanDebugger();
