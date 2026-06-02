/**
 * PointCloudAssembler.js
 * Performs unprojection of depth maps to camera/world space,
 * merges, centers, scales, and filters point clouds down to a target size [50k, 200k]
 * via an iterative voxel grid algorithm.
 */

import { Matrix4, Vector3 } from 'three/webgpu';

const POSES_CONFIG = {
    'FRONT':  { pos: [0, 0, 3],  up: [0, 1, 0] },
    'BACK':   { pos: [0, 0, -3], up: [0, 1, 0] },
    'LEFT':   { pos: [-3, 0, 0], up: [0, 1, 0] },
    'RIGHT':  { pos: [3, 0, 0],  up: [0, 1, 0] },
    'TOP':    { pos: [0, 3, 0],  up: [0, 0, -1] },
    'BOTTOM': { pos: [0, -3, 0], up: [0, 0, 1] }
};

// Pre-compute camera-to-world matrices once at startup
const POSE_MATRICES = {};
const origin = new Vector3(0, 0, 0);

for (const [key, config] of Object.entries(POSES_CONFIG)) {
    const cameraPos = new Vector3(...config.pos);
    const up = new Vector3(...config.up);
    const mat = new Matrix4().lookAt(cameraPos, origin, up).setPosition(cameraPos);
    POSE_MATRICES[key] = mat.elements; // Column-major array of length 16
}

class PointCloudAssembler {
    /**
     * Unprojects a single depth map into a Float32Array of [x, y, z, intensity] quads.
     * @param {ScannedFrame} scannedFrame
     * @returns {Float32Array}
     */
    unprojectDepthMap(scannedFrame) {
        const { depthMap, pose } = scannedFrame;
        const e = POSE_MATRICES[pose];
        if (!e) {
            console.error(`[PointCloudAssembler] Missing pose matrix config for: ${pose}`);
            return new Float32Array(0);
        }

        const size = 512;
        const fov = 60 * Math.PI / 180;
        const f = (size / 2) / Math.tan(fov / 2);
        const cx = 256;
        const cy = 256;

        const maxPoints = size * size;
        const tempArray = new Float32Array(maxPoints * 4);
        let validCount = 0;

        const maxRadiusSq = 190 * 190;

        for (let v = 0; v < size; v++) {
            const rowOffset = v * size;
            const dv = v - cy;
            for (let u = 0; u < size; u++) {
                const du = u - cx;

                // 1. Radial mask: skip outer corners/edges (background desk/environment)
                if (du * du + dv * dv > maxRadiusSq) continue;

                const depthValue = depthMap[rowOffset + u];
                // Skip background pixels & clipped regions
                if (depthValue < 0.15 || depthValue > 0.95) continue;

                const margin = 20;
                if (u < margin || u > 511 - margin || v < margin || v > 511 - margin) continue;

                // 2. Corrected depth mapping:
                // Since depthValue is normalized disparity (1.0 = near, 0.0 = far),
                // we map it such that high disparity gives small depth d (close to camera)
                // and low disparity gives large depth d (far from camera).
                const d = depthValue * 1.2;

                // Unproject to camera space
                const xc = du / f * d;
                const yc = -dv / f * d;
                const zc = -d;

                // Manual column-major multiplication with camera-to-world matrix
                // to avoid instantiating Vector3 objects inside the 262,144 inner loop.
                const xw = xc * e[0] + yc * e[4] + zc * e[8] + e[12];
                const yw = xc * e[1] + yc * e[5] + zc * e[9] + e[13];
                const zw = xc * e[2] + yc * e[6] + zc * e[10] + e[14];

                const outIdx = validCount * 4;
                tempArray[outIdx]     = xw;
                tempArray[outIdx + 1] = yw;
                tempArray[outIdx + 2] = zw;
                tempArray[outIdx + 3] = depthValue; // Original depth as intensity
                validCount++;
            }
        }

        return tempArray.slice(0, validCount * 4);
    }

    /**
     * Concatenates all 6 clouds and filters duplicates with an auto-tuning voxel grid filter.
     * Target point range: [50k, 200k] points (auto-tunes voxelSize by 20%, max 5 iterations).
     * @param {Float32Array[]} pointClouds
     * @param {number} voxelSize
     * @returns {{ filteredPoints: Float32Array, finalVoxelSize: number }}
     */
    mergeAndFilter(pointClouds, voxelSize = 0.018) {
        // 1. Concatenate all 6 point clouds
        let totalFloats = 0;
        for (const pc of pointClouds) {
            totalFloats += pc.length;
        }

        const merged = new Float32Array(totalFloats);
        let offset = 0;
        for (const pc of pointClouds) {
            merged.set(pc, offset);
            offset += pc.length;
        }

        const totalPoints = merged.length / 4;
        let currentVoxelSize = voxelSize;
        let filteredIndices = [];
        let iterations = 0;

        // Auto-tuning loop
        while (iterations < 5) {
            // Find global bounds of the merged points
            let minX = Infinity, minY = Infinity, minZ = Infinity;
            for (let i = 0; i < totalPoints; i++) {
                const idx = i * 4;
                const x = merged[idx];
                const y = merged[idx + 1];
                const z = merged[idx + 2];
                if (x < minX) minX = x;
                if (y < minY) minY = y;
                if (z < minZ) minZ = z;
            }

            const map = new Map();
            for (let i = 0; i < totalPoints; i++) {
                const idx = i * 4;
                const x = merged[idx];
                const y = merged[idx + 1];
                const z = merged[idx + 2];

                const ix = Math.floor((x - minX) / currentVoxelSize);
                const iy = Math.floor((y - minY) / currentVoxelSize);
                const iz = Math.floor((z - minZ) / currentVoxelSize);

                const key = `${ix},${iy},${iz}`;
                if (!map.has(key)) {
                    map.set(key, idx); // First-in wins
                }
            }

            const count = map.size;
            console.log(`[PointCloudAssembler] Voxel auto-tune iteration ${iterations + 1}: voxelSize=${currentVoxelSize.toFixed(4)}, points=${count}`);

            // Constraints checks
            if (count > 200000) {
                // Too many points -> increase voxel size to coalesce more points
                currentVoxelSize *= 1.20;
                filteredIndices = Array.from(map.values());
            } else if (count < 20000) {
                // Too few points -> decrease voxel size to capture more detail
                currentVoxelSize *= 0.80;
                filteredIndices = Array.from(map.values());
            } else {
                // Satisfies constraints -> finish
                filteredIndices = Array.from(map.values());
                break;
            }

            iterations++;
        }

        // Unpack filtered points
        const count = filteredIndices.length;
        const filteredPoints = new Float32Array(count * 4);
        for (let i = 0; i < count; i++) {
            const srcIdx = filteredIndices[i];
            const destIdx = i * 4;
            filteredPoints[destIdx]     = merged[srcIdx];
            filteredPoints[destIdx + 1] = merged[srcIdx + 1];
            filteredPoints[destIdx + 2] = merged[srcIdx + 2];
            filteredPoints[destIdx + 3] = merged[srcIdx + 3];
        }

        return { filteredPoints, finalVoxelSize: currentVoxelSize };
    }

    /**
     * Executes the full CPU assembly pipeline.
     * Projects, merges, voxel filters, centers, and scales.
     * @param {ScannedFrame[]} scannedFrames
     * @param {function(number, number): void} onProgress
     * @returns {Promise<AssembledCloud>}
     */
    async assemble(scannedFrames, onProgress = () => {}) {
        const pointClouds = [];
        const total = scannedFrames.length;

        // 1. Unproject all frames sequentially
        for (let i = 0; i < total; i++) {
            const cloud = this.unprojectDepthMap(scannedFrames[i]);
            pointClouds.push(cloud);
            onProgress(i + 1, total);
            // Small break to allow main thread UI updates
            await new Promise(r => setTimeout(r, 10));
        }

        // 2. Merge and apply voxel grid filtering
        const { filteredPoints, finalVoxelSize } = this.mergeAndFilter(pointClouds, 0.018);
        const count = filteredPoints.length / 4;

        // 3. Compute bounds before centering
        let minX = Infinity, minY = Infinity, minZ = Infinity;
        let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
        for (let i = 0; i < count; i++) {
            const idx = i * 4;
            const x = filteredPoints[idx];
            const y = filteredPoints[idx + 1];
            const z = filteredPoints[idx + 2];
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
            if (z < minZ) minZ = z;
            if (z > maxZ) maxZ = z;
        }

        const bounds = {
            min: new Vector3(minX, minY, minZ),
            max: new Vector3(maxX, maxY, maxZ)
        };

        // 4. Center the cloud around its centroid
        let sumX = 0, sumY = 0, sumZ = 0;
        for (let i = 0; i < count; i++) {
            const idx = i * 4;
            sumX += filteredPoints[idx];
            sumY += filteredPoints[idx + 1];
            sumZ += filteredPoints[idx + 2];
        }
        const centroidX = sumX / count;
        const centroidY = sumY / count;
        const centroidZ = sumZ / count;

        for (let i = 0; i < count; i++) {
            const idx = i * 4;
            filteredPoints[idx]     -= centroidX;
            filteredPoints[idx + 1] -= centroidY;
            filteredPoints[idx + 2] -= centroidZ;
        }

        // 5. Scale the centered cloud to fit within sphere of radius 3.5
        let maxR = 0;
        for (let i = 0; i < count; i++) {
            const idx = i * 4;
            const x = filteredPoints[idx];
            const y = filteredPoints[idx + 1];
            const z = filteredPoints[idx + 2];
            const r = Math.sqrt(x * x + y * y + z * z);
            if (r > maxR) maxR = r;
        }

        let scaleFactor = 1.0;
        if (maxR > 0) {
            scaleFactor = 3.5 / maxR;
            for (let i = 0; i < count; i++) {
                const idx = i * 4;
                filteredPoints[idx]     *= scaleFactor;
                filteredPoints[idx + 1] *= scaleFactor;
                filteredPoints[idx + 2] *= scaleFactor;
            }
        }

        return {
            points: filteredPoints,
            count: count,
            voxelSize: finalVoxelSize,
            bounds: bounds,
            scaleFactor: scaleFactor
        };
    }
}

export const pointCloudAssembler = new PointCloudAssembler();
