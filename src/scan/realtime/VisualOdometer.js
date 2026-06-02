/**
 * VisualOdometer.js
 * Tracks camera movement between consecutive keyframes in real time.
 * Singleton exported as `visualOdometer`.
 */

import {
    FASTDetector,
    BRIEFDescriptor,
    FeatureMatcher,
    FundamentalMatrix,
    PoseEstimator
} from './CVUtils.js';

export class VisualOdometer {
    constructor() {
        this._poses = [];       // Array of CameraPose objects: { R, t, P }
        this._keyframes = [];   // Array of FrameFeatures: { keypoints, descriptors }
        this.reset();
    }

    /**
     * Resets the visual odometer, clearing all keyframes and poses.
     */
    reset() {
        this._poses = [];
        this._keyframes = [];
    }

    /**
     * Returns all estimated camera poses.
     * @returns {Object[]}
     */
    getPoses() {
        return this._poses;
    }

    /**
     * Returns all registered keyframe features.
     * @returns {Object[]}
     */
    getKeyframes() {
        return this._keyframes;
    }

    /**
     * Processes a new potential keyframe to estimate its pose relative to the trajectory.
     * @param {ImageData} imageData - The captured frame image data
     * @param {Uint8Array} mask - Object isolation mask (1 for foreground, 0 for background)
     * @returns {Object} Tracking status and matching telemetry
     */
    processKeyframe(imageData, mask) {
        const width = imageData.width;
        const height = imageData.height;

        // 1. Extract grayscale from imageData, zeroing out pixels outside the mask
        const grayscale = new Uint8Array(width * height);
        const data = imageData.data;
        for (let i = 0; i < grayscale.length; i++) {
            if (!mask || mask[i] === 1) {
                const idx = i * 4;
                grayscale[i] = Math.round(0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2]);
            } else {
                grayscale[i] = 0; // outside the mask is blacked out
            }
        }

        // 2. Run FASTDetector corner detection (only on masked region)
        const detectedKps = FASTDetector.detect(grayscale, width, height, 25);

        // 3. Describe corners using BRIEFDescriptor
        const { keypoints, descriptors } = BRIEFDescriptor.describe(grayscale, width, height, detectedKps);

        // 4. Handle FIRST keyframe initialization (identity pose)
        if (this._keyframes.length === 0) {
            const identityPose = {
                R: new Float64Array([
                    1, 0, 0,
                    0, 1, 0,
                    0, 0, 1
                ]),
                t: new Float64Array([0, 0, 0]),
                P: this._buildProjectionMatrix(
                    new Float64Array([1,0,0, 0,1,0, 0,0,1]),
                    new Float64Array([0, 0, 0]),
                    width,
                    height
                )
            };

            this._keyframes.push({ keypoints, descriptors });
            this._poses.push(identityPose);

            return {
                status: 'OK',
                pose: identityPose,
                matchCount: 0,
                inlierCount: 0,
                matches: [],
                prevFeatures: keypoints,
                currFeatures: keypoints,
                prevPose: identityPose,
                currPose: identityPose
            };
        }

        // 5. Match features against the previous keyframe
        const prevFrame = this._keyframes[this._keyframes.length - 1];
        const matches = FeatureMatcher.match(prevFrame.descriptors, descriptors);

        if (matches.length < 8) {
            console.warn(`[VisualOdometer] Tracking LOST: Too few matches (${matches.length})`);
            return { status: 'LOST' };
        }

        // 6. Estimate fundamental matrix via RANSAC
        const { F, inliers } = FundamentalMatrix.estimate(prevFrame.keypoints, keypoints, matches);

        if (inliers.length < 8) {
            console.warn(`[VisualOdometer] Tracking LOST: Too few RANSAC inliers (${inliers.length})`);
            return { status: 'LOST' };
        }

        // 7. Recover relative camera pose (R, t)
        const poseResult = PoseEstimator.recoverPose(F, prevFrame.keypoints, keypoints, inliers);

        if (!poseResult.success) {
            console.warn('[VisualOdometer] Tracking LOST: SVD cheirality pose decomposition failed.');
            return { status: 'LOST' };
        }

        // 8. Accumulate pose relative to previous pose: newPose = composePoses(prevPose, relativePose)
        const prevPose = this._poses[this._poses.length - 1];
        const newPose = this.composePoses(prevPose, { R: poseResult.R, t: poseResult.t }, width, height);

        // 9. Store and register the keyframe
        this._keyframes.push({ keypoints, descriptors });
        this._poses.push(newPose);

        return {
            status: 'OK',
            pose: newPose,
            matchCount: matches.length,
            inlierCount: inliers.length,
            matches: inliers,
            prevFeatures: prevFrame.keypoints,
            currFeatures: keypoints,
            prevPose,
            currPose: newPose
        };
    }

    /**
     * Composes relative camera movement with the previous accumulated pose.
     * Computes R_new = R_rel * R_prev, t_new = R_rel * t_prev + t_rel
     * @param {Object} poseA - Previous pose { R, t }
     * @param {Object} relativePose - Relative camera step { R, t }
     * @param {number} width - image width
     * @param {number} height - image height
     * @returns {Object} CameraPose object: { R: R_new, t: t_new, P: projection_matrix }
     */
    composePoses(poseA, relativePose, width, height) {
        const R_prev = poseA.R;
        const t_prev = poseA.t;
        const R_rel = relativePose.R;
        const t_rel = relativePose.t;

        // R_new = R_rel * R_prev (3x3 Matrix Multiplication)
        const R_new = new Float64Array(9);
        for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
                let sum = 0;
                for (let k = 0; k < 3; k++) {
                    sum += R_rel[r * 3 + k] * R_prev[k * 3 + c];
                }
                R_new[r * 3 + c] = sum;
            }
        }

        // t_new = R_rel * t_prev + t_rel (3x1 Matrix-Vector Multiplication & Add)
        const t_new = new Float64Array(3);
        for (let r = 0; r < 3; r++) {
            let sum = 0;
            for (let k = 0; k < 3; k++) {
                sum += R_rel[r * 3 + k] * t_prev[k];
            }
            t_new[r] = sum + t_rel[r];
        }

        // Build 3x4 projection matrix P = K * [R | t]
        const P = this._buildProjectionMatrix(R_new, t_new, width, height);

        return { R: R_new, t: t_new, P };
    }

    _buildProjectionMatrix(R, t, width, height) {
        const fov = 60 * Math.PI / 180;
        const f = (width / 2) / Math.tan(fov / 2);
        const cx = width / 2;
        const cy = height / 2;

        const K = new Float64Array([
            f, 0, cx,
            0, f, cy,
            0, 0, 1
        ]);

        const P = new Float64Array(12);
        for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
                let sum = 0;
                for (let k = 0; k < 3; k++) sum += K[r * 3 + k] * R[k * 3 + c];
                P[r * 4 + c] = sum;
            }
            let tSum = 0;
            for (let k = 0; k < 3; k++) tSum += K[r * 3 + k] * t[k];
            P[r * 4 + 3] = tSum;
        }

        return P;
    }
}

export const visualOdometer = new VisualOdometer();
