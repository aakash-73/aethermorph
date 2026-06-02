/**
 * LiveTriangulator.js
 * Adds new 3D points to the growing cloud incrementally as new keyframes arrive.
 * Singleton exported as `liveTriangulator`.
 */

import { Triangulator } from './CVUtils.js';

export class LiveTriangulator {
    constructor() {
        this._cloud = [];             // Flat array of [x, y, z, intensity] quads
        this._voxelIndex = new Map(); // Map: string "ix,iy,iz" -> true for deduplication
        this._voxelSize = 0.025;      // Slightly coarser than batch mode (0.018) for speed
        this.reset();
    }

    /**
     * Resets the triangulator, clearing all points and indexes.
     */
    reset() {
        this._cloud = [];
        this._voxelIndex.clear();
    }

    /**
     * Triangulates all RANSAC inliers from a new keyframe match and updates the cloud.
     * @param {Object[]} featuresA - Keypoints in previous keyframe
     * @param {Object[]} featuresB - Keypoints in current keyframe
     * @param {Object[]} matchesAB - Inlier matches list
     * @param {Object} poseA - Previous CameraPose object: { P: projection_matrix }
     * @param {Object} poseB - Current CameraPose object: { P: projection_matrix }
     * @returns {{ newPointsAdded: number, totalPoints: number }}
     */
    addKeyframe(featuresA, featuresB, matchesAB, poseA, poseB) {
        let newPointsAdded = 0;
        
        for (const m of matchesAB) {
            const kpA = featuresA[m.trainIdx];
            const kpB = featuresB[m.queryIdx];
            
            // 1. Solve 3D intersection via standard DLT triangulation
            const X = Triangulator.triangulatePoint(
                kpA.x, kpA.y,
                kpB.x, kpB.y,
                poseA.P,
                poseB.P
            );
            
            const x = X[0];
            const y = X[1];
            const z = X[2];

            // Reject degenerate triangulations (NaN, Infinity, or implausibly large values)
            if (!isFinite(x) || !isFinite(y) || !isFinite(z)) continue;
            if (Math.abs(x) > 500 || Math.abs(y) > 500 || Math.abs(z) > 500) continue;
            if (z < 0.01) continue; // Behind both cameras — invalid cheirality

            // 2. Perform 3D voxel grid indexing for real-time deduplication
            const ix = Math.floor(x / this._voxelSize);
            const iy = Math.floor(y / this._voxelSize);
            const iz = Math.floor(z / this._voxelSize);
            const voxelKey = `${ix},${iy},${iz}`;
            
            if (this._voxelIndex.has(voxelKey)) {
                continue; // Skip duplicates
            }
            
            // 3. Compute normalized intensity from average keypoint brightness
            const intensity = ((kpA.score || 128) + (kpB.score || 128)) / (2.0 * 255.0);
            
            // 4. Append to 3D point cloud
            this._cloud.push(x, y, z, intensity);
            this._voxelIndex.set(voxelKey, true);
            newPointsAdded++;
        }
        
        return {
            newPointsAdded,
            totalPoints: this._cloud.length / 4
        };
    }

    /**
     * Prepares and yields the latest point cloud, centering and scaling it to sphere bounds of radius 3.5.
     * @returns {{ points: Float32Array, count: number }}
     */
    getCloud() {
        const totalPoints = this._cloud.length / 4;
        const pointsArray = new Float32Array(this._cloud.length);
        pointsArray.set(this._cloud);
        
        if (totalPoints === 0) {
            return { points: pointsArray, count: 0 };
        }
        
        // 1. Compute centroid of the growing cloud
        let sumX = 0, sumY = 0, sumZ = 0;
        for (let i = 0; i < totalPoints; i++) {
            sumX += pointsArray[i * 4];
            sumY += pointsArray[i * 4 + 1];
            sumZ += pointsArray[i * 4 + 2];
        }
        const centroidX = sumX / totalPoints;
        const centroidY = sumY / totalPoints;
        const centroidZ = sumZ / totalPoints;
        
        // 2. Compute maximum bounding sphere radius
        let maxR = 0;
        for (let i = 0; i < totalPoints; i++) {
            const dx = pointsArray[i * 4] - centroidX;
            const dy = pointsArray[i * 4 + 1] - centroidY;
            const dz = pointsArray[i * 4 + 2] - centroidZ;
            const r = Math.sqrt(dx * dx + dy * dy + dz * dz);
            if (r > maxR) maxR = r;
        }
        
        // 3. Center and scale points to sphere of radius 3.5 (AetherMorph boundary constraint)
        const scaleFactor = maxR > 0 ? (3.5 / maxR) : 1.0;
        const centeredPoints = new Float32Array(pointsArray.length);
        
        for (let i = 0; i < totalPoints; i++) {
            centeredPoints[i * 4]     = (pointsArray[i * 4] - centroidX) * scaleFactor;
            centeredPoints[i * 4 + 1] = (pointsArray[i * 4 + 1] - centroidY) * scaleFactor;
            centeredPoints[i * 4 + 2] = (pointsArray[i * 4 + 2] - centroidZ) * scaleFactor;
            centeredPoints[i * 4 + 3] = pointsArray[i * 4 + 3]; // Retain raw intensity
        }
        
        return {
            points: centeredPoints,
            count: totalPoints
        };
    }
}

export const liveTriangulator = new LiveTriangulator();
