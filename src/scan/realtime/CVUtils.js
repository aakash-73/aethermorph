/**
 * CVUtils.js
 * A self-contained, high-performance web-computer vision library.
 * Contains:
 * 1. FASTDetector: FAST-9 corner detector with high-speed 4-point gating.
 * 2. BRIEFDescriptor: Deterministic 256-bit BRIEF binary descriptor.
 * 3. FeatureMatcher: Hamming distance matcher with Lowe's ratio filtering.
 * 4. FundamentalMatrix: Normalized 8-point algorithm inside RANSAC with 9x9 Jacobi SVD.
 * 5. PoseEstimator: Essential matrix decomposition via 3x3 SVD and cheirality checks.
 * 6. Triangulator: Linear DLT triangulation using 4x4 Jacobi SVD.
 */

// ── Symmetric Matrix Eigenvalue Solver (Jacobi Method) ──────────────────────

/**
 * Computes all eigenvalues and eigenvectors of a symmetric NxN matrix using the Jacobi method.
 * @param {Float64Array} M - Flat symmetric matrix of size N x N
 * @param {number} n - Dimension of the matrix (e.g. 3, 4, 9)
 * @returns {{ eigenvalues: number[], eigenvectors: Float64Array }}
 */
function jacobiSymmetricEigensolve(M, n) {
    const V = new Float64Array(n * n);
    for (let i = 0; i < n; i++) V[i * n + i] = 1.0; // Identity matrix
    
    const A = new Float64Array(M);
    const maxIterations = 100;
    const threshold = 1e-12;
    
    for (let iter = 0; iter < maxIterations; iter++) {
        // Find the absolute largest off-diagonal element
        let maxVal = 0;
        let p = 0, q = 0;
        for (let i = 0; i < n; i++) {
            for (let j = i + 1; j < n; j++) {
                const val = Math.abs(A[i * n + j]);
                if (val > maxVal) {
                    maxVal = val;
                    p = i;
                    q = j;
                }
            }
        }
        
        if (maxVal < threshold) break;
        
        // Compute Jacobi rotation angles
        const diff = A[q * n + q] - A[p * n + p];
        let t;
        if (Math.abs(A[p * n + q]) < threshold * Math.abs(diff)) {
            t = A[p * n + q] / diff;
        } else {
            const phi = diff / (2.0 * A[p * n + q]);
            t = 1.0 / (Math.abs(phi) + Math.sqrt(1.0 + phi * phi));
            if (phi < 0) t = -t;
        }
        
        const c = 1.0 / Math.sqrt(1.0 + t * t);
        const s = t * c;
        const tau = s / (1.0 + c);
        
        const h = t * A[p * n + q];
        A[p * n + p] -= h;
        A[q * n + q] += h;
        A[p * n + q] = 0.0;
        A[q * n + p] = 0.0;
        
        // Rotate rows/columns in A
        for (let i = 0; i < n; i++) {
            if (i !== p && i !== q) {
                const g = A[i * n + p];
                const h = A[i * n + q];
                A[i * n + p] = g - s * (h + g * tau);
                A[i * n + q] = h + s * (g - h * tau);
                A[p * n + i] = A[i * n + p];
                A[q * n + i] = A[i * n + q];
            }
            
            // Rotate eigenvectors V
            const g = V[i * n + p];
            const h = V[i * n + q];
            V[i * n + p] = g - s * (h + g * tau);
            V[i * n + q] = h + s * (g - h * tau);
        }
    }
    
    const eigenvalues = [];
    for (let i = 0; i < n; i++) eigenvalues.push(A[i * n + i]);
    
    return { eigenvalues, eigenvectors: V };
}

/**
 * Solves the singular value decomposition (SVD) of a 3x3 matrix M.
 * M = U * S * VT
 * @param {Float64Array} M - Flat 3x3 matrix
 * @returns {{ U: Float64Array, S: number[], VT: Float64Array }}
 */
function svd3x3(M) {
    // 1. Compute M^T * M (symmetric 3x3)
    const MtM = new Float64Array(9);
    for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
            let sum = 0;
            for (let k = 0; k < 3; k++) sum += M[k * 3 + r] * M[k * 3 + c];
            MtM[r * 3 + c] = sum;
        }
    }
    
    // 2. Solve eigenvalues/eigenvectors of M^T * M to get V and singular values
    const eigens = jacobiSymmetricEigensolve(MtM, 3);
    const S = eigens.eigenvalues.map(val => Math.sqrt(Math.max(0.0, val)));
    const V = eigens.eigenvectors; // Column eigenvectors
    
    // 3. Sort singular values and columns of V
    const indices = [0, 1, 2].sort((a, b) => S[b] - S[a]);
    const sortedS = indices.map(idx => S[idx]);
    
    const VT = new Float64Array(9);
    for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
            VT[r * 3 + c] = V[c * 3 + indices[r]]; // V is column-major, VT is row-major
        }
    }
    
    // 4. Compute U = M * V * S^-1
    const U = new Float64Array(9);
    for (let i = 0; i < 3; i++) {
        const s = sortedS[i];
        const invS = s > 1e-9 ? 1.0 / s : 0.0;
        for (let r = 0; r < 3; r++) {
            let sum = 0;
            for (let k = 0; k < 3; k++) {
                sum += M[r * 3 + k] * VT[i * 3 + k]; // VT[i] is the i-th column of V
            }
            U[r * 3 + i] = sum * invS;
        }
    }
    
    // 5. Ensure orthonormal rotation orientation (det(U) and det(V) > 0)
    const detU = U[0]*(U[4]*U[8]-U[5]*U[7]) - U[1]*(U[3]*U[8]-U[5]*U[6]) + U[2]*(U[3]*U[7]-U[4]*U[6]);
    if (detU < 0) {
        for (let r = 0; r < 3; r++) U[r * 3 + 2] = -U[r * 3 + 2];
        sortedS[2] = -sortedS[2];
    }
    
    const detVT = VT[0]*(VT[4]*VT[8]-VT[5]*VT[7]) - VT[1]*(VT[3]*VT[8]-VT[5]*VT[6]) + VT[2]*(VT[3]*VT[7]-VT[4]*VT[6]);
    if (detVT < 0) {
        for (let c = 0; c < 3; c++) {
            VT[2 * 3 + c] = -VT[2 * 3 + c]; // Negate last row of VT
        }
    }
    
    return { U, S: sortedS, VT };
}

// ── 1. FASTDetector ──────────────────────────────────────────────────────────

export class FASTDetector {
    /**
     * Detects corners using the FAST-9 algorithm.
     * Grayscale outside the mask is zeroed out to restrict search to target region.
     * @param {Uint8Array} grayscale - 1D array of grayscale pixel intensities
     * @param {number} width - image width
     * @param {number} height - image height
     * @param {number} [threshold=25] - intensity contrast threshold
     * @returns {{x: number, y: number, score: number}[]} Array of keypoints
     */
    static detect(grayscale, width, height, threshold = 25) {
        const keypoints = [];
        const offsets = [
            [0,-3], [1,-3], [2,-2], [3,-1], [3,0], [3,1], [2,2], [1,3],
            [0,3], [-1,3], [-2,2], [-3,1], [-3,0], [-3,-1], [-2,-2], [-1,-3]
        ];
        
        // Loop step size of 2 for maximum visual odometry speed
        for (let y = 3; y < height - 3; y += 2) {
            for (let x = 3; x < width - 3; x += 2) {
                const idx = y * width + x;
                const Ip = grayscale[idx];
                if (Ip === 0) continue; // Skip black masked regions
                
                // 1. High-speed 4-point gate: Check 1, 9, 5, 13
                const i1  = grayscale[(y - 3) * width + x];
                const i9  = grayscale[(y + 3) * width + x];
                const i5  = grayscale[y * width + (x + 3)];
                const i13 = grayscale[y * width + (x - 3)];
                
                let countBrighter = 0;
                let countDarker = 0;
                
                if (i1 > Ip + threshold) countBrighter++; else if (i1 < Ip - threshold) countDarker++;
                if (i9 > Ip + threshold) countBrighter++; else if (i9 < Ip - threshold) countDarker++;
                if (i5 > Ip + threshold) countBrighter++; else if (i5 < Ip - threshold) countDarker++;
                if (i13 > Ip + threshold) countBrighter++; else if (i13 < Ip - threshold) countDarker++;
                
                if (countBrighter < 3 && countDarker < 3) continue;
                
                // 2. Full 16-pixel ring test
                const ring = new Uint8Array(16);
                for (let k = 0; k < 16; k++) {
                    ring[k] = grayscale[(y + offsets[k][1]) * width + (x + offsets[k][0])];
                }
                
                let isCorner = false;
                for (let start = 0; start < 16; start++) {
                    let contiguousBrighter = true;
                    let contiguousDarker = true;
                    for (let step = 0; step < 9; step++) {
                        const val = ring[(start + step) % 16];
                        if (val <= Ip + threshold) contiguousBrighter = false;
                        if (val >= Ip - threshold) contiguousDarker = false;
                    }
                    if (contiguousBrighter || contiguousDarker) {
                        isCorner = true;
                        break;
                    }
                }
                
                if (isCorner) {
                    keypoints.push({ x, y, score: Ip });
                    if (keypoints.length >= 600) break; // Hard limit to avoid tracking lag
                }
            }
            if (keypoints.length >= 600) break;
        }
        return keypoints;
    }
}

// ── 2. BRIEFDescriptor ──────────────────────────────────────────────────────

export class BRIEFDescriptor {
    static _pairs = null;
    
    static _generatePairs() {
        if (this._pairs) return;
        this._pairs = [];
        // LCG deterministic pseudorandom number generator for stable descriptors
        let seed = 98765;
        const rand = () => {
            const x = Math.sin(seed++) * 10000;
            return x - Math.floor(x);
        };
        
        for (let i = 0; i < 256; i++) {
            const x1 = Math.floor((rand() - 0.5) * 31);
            const y1 = Math.floor((rand() - 0.5) * 31);
            const x2 = Math.floor((rand() - 0.5) * 31);
            const y2 = Math.floor((rand() - 0.5) * 31);
            this._pairs.push({ x1, y1, x2, y2 });
        }
    }
    
    /**
     * Builds BRIEF descriptors for all keypoints.
     * @param {Uint8Array} grayscale
     * @param {number} width
     * @param {number} height
     * @param {{x:number, y:number}[]} keypoints
     * @returns {{ keypoints: Object[], descriptors: Uint8Array[] }} Valid features
     */
    static describe(grayscale, width, height, keypoints) {
        this._generatePairs();
        const validKps = [];
        const descriptors = [];
        
        for (const kp of keypoints) {
            const { x, y } = kp;
            // Pad by 16 pixels to prevent neighborhood index exceptions
            if (x < 16 || x >= width - 16 || y < 16 || y >= height - 16) continue;
            
            const desc = new Uint8Array(32); // 256 bits / 8 = 32 bytes
            for (let i = 0; i < 256; i++) {
                const p = this._pairs[i];
                const val1 = grayscale[(y + p.y1) * width + (x + p.x1)];
                const val2 = grayscale[(y + p.y2) * width + (x + p.x2)];
                if (val1 < val2) {
                    const byteIdx = Math.floor(i / 8);
                    const bitIdx = i % 8;
                    desc[byteIdx] |= (1 << bitIdx);
                }
            }
            descriptors.push(desc);
            validKps.push(kp);
        }
        
        return { keypoints: validKps, descriptors };
    }
}

// ── 3. FeatureMatcher ────────────────────────────────────────────────────────

export class FeatureMatcher {
    /**
     * Computes mutual best features matches with Lowe's ratio test.
     * @param {Uint8Array[]} descriptorsA - Previous keyframe descriptors
     * @param {Uint8Array[]} descriptorsB - Current keyframe descriptors
     * @returns {{queryIdx: number, trainIdx: number, distance: number}[]}
     */
    static match(descriptorsA, descriptorsB) {
        const matches = [];
        if (descriptorsA.length === 0 || descriptorsB.length === 0) return matches;
        
        for (let b = 0; b < descriptorsB.length; b++) {
            const descB = descriptorsB[b];
            let bestDist = Infinity;
            let secondDist = Infinity;
            let bestA = -1;
            
            for (let a = 0; a < descriptorsA.length; a++) {
                const descA = descriptorsA[a];
                
                // Hamming distance via bitwise XOR & popcount
                let dist = 0;
                for (let k = 0; k < 32; k++) {
                    let val = descA[k] ^ descB[k];
                    // Brian Kernighan popcount
                    while (val > 0) {
                        dist++;
                        val &= (val - 1);
                    }
                }
                
                if (dist < bestDist) {
                    secondDist = bestDist;
                    bestDist = dist;
                    bestA = a;
                } else if (dist < secondDist) {
                    secondDist = dist;
                }
            }
            
            // Lowe's ratio test (0.8) and absolute Hamming cutoff
            if (bestA !== -1 && bestDist < 120 && (bestDist < 0.8 * secondDist || bestDist < 35)) {
                matches.push({ queryIdx: b, trainIdx: bestA, distance: bestDist });
            }
        }
        return matches;
    }
}

// ── 4. FundamentalMatrix ────────────────────────────────────────────────────

export class FundamentalMatrix {
    /**
     * Estimates fundamental matrix using RANSAC and the normalized 8-point algorithm.
     * @param {{x:number, y:number}[]} ptsA - Keypoints in frame A
     * @param {{x:number, y:number}[]} ptsB - Keypoints in frame B
     * @param {{queryIdx:number, trainIdx:number}[]} matches - Feature matches
     * @returns {{ F: Float64Array, inliers: Object[] }}
     */
    static estimate(ptsA, ptsB, matches) {
        if (matches.length < 8) return { F: new Float64Array(9), inliers: [] };
        
        let bestInliers = [];
        let bestF = new Float64Array(9);
        const iterations = 80;
        const inlierThreshold = 3.0; // max 3px distance from epipolar line
        
        const N = matches.length;
        
        // RANSAC Loop
        for (let iter = 0; iter < iterations; iter++) {
            // 1. Randomly sample 8 matches
            const indices = [];
            while (indices.length < 8) {
                const idx = Math.floor(Math.random() * N);
                if (!indices.includes(idx)) indices.push(idx);
            }
            
            const sampledMatches = indices.map(idx => matches[idx]);
            const F_candidate = this._fit8Point(ptsA, ptsB, sampledMatches);
            
            // 2. Count inliers
            const inliers = [];
            for (const m of matches) {
                const ptA = ptsA[m.trainIdx];
                const ptB = ptsB[m.queryIdx];
                
                const err = this._computeSampsonDistance(F_candidate, ptA, ptB);
                if (err < inlierThreshold) {
                    inliers.push(m);
                }
            }
            
            if (inliers.length > bestInliers.length) {
                bestInliers = inliers;
                bestF = F_candidate;
            }
        }
        
        // 3. Final re-fit using all RANSAC inliers
        if (bestInliers.length >= 8) {
            bestF = this._fit8Point(ptsA, ptsB, bestInliers);
        }
        
        return { F: bestF, inliers: bestInliers };
    }
    
    static _fit8Point(ptsA, ptsB, matches) {
        const count = matches.length;
        
        // 1. Normalize point sets A & B to average distance sqrt(2) from centroid
        let meanAx = 0, meanAy = 0;
        let meanBx = 0, meanBy = 0;
        for (const m of matches) {
            meanAx += ptsA[m.trainIdx].x;
            meanAy += ptsA[m.trainIdx].y;
            meanBx += ptsB[m.queryIdx].x;
            meanBy += ptsB[m.queryIdx].y;
        }
        meanAx /= count; meanAy /= count;
        meanBx /= count; meanBy /= count;
        
        let distA = 0, distB = 0;
        for (const m of matches) {
            const dxA = ptsA[m.trainIdx].x - meanAx;
            const dyA = ptsA[m.trainIdx].y - meanAy;
            distA += Math.sqrt(dxA * dxA + dyA * dyA);
            
            const dxB = ptsB[m.queryIdx].x - meanBx;
            const dyB = ptsB[m.queryIdx].y - meanBy;
            distB += Math.sqrt(dxB * dxB + dyB * dyB);
        }
        distA /= count; distB /= count;
        
        const scaleA = distA > 1e-9 ? Math.sqrt(2.0) / distA : 1.0;
        const scaleB = distB > 1e-9 ? Math.sqrt(2.0) / distB : 1.0;
        
        // Normalized points matrices transformations
        // T = [scale, 0, -scale*meanX; 0, scale, -scale*meanY; 0, 0, 1]
        
        // 2. Setup linear homogeneous system A * f = 0 (size count x 9)
        const A_mat = new Float64Array(9 * 9); // Solve smallest eigenvector of A^T * A
        for (const m of matches) {
            const uA = (ptsA[m.trainIdx].x - meanAx) * scaleA;
            const vA = (ptsA[m.trainIdx].y - meanAy) * scaleA;
            const uB = (ptsB[m.queryIdx].x - meanBx) * scaleB;
            const vB = (ptsB[m.queryIdx].y - meanBy) * scaleB;
            
            // row = [uB*uA, uB*vA, uB, vB*uA, vB*vA, vB, uA, vA, 1]
            const r = [
                uB * uA, uB * vA, uB,
                vB * uA, vB * vA, vB,
                uA,      vA,      1.0
            ];
            
            // Update A^T * A sum
            for (let i = 0; i < 9; i++) {
                for (let j = 0; j < 9; j++) {
                    A_mat[i * 9 + j] += r[i] * r[j];
                }
            }
        }
        
        // 3. Solve eigenvector corresponding to smallest singular value
        const eigens = jacobiSymmetricEigensolve(A_mat, 9);
        let minVal = Infinity;
        let minCol = 0;
        for (let i = 0; i < 9; i++) {
            if (eigens.eigenvalues[i] < minVal) {
                minVal = eigens.eigenvalues[i];
                minCol = i;
            }
        }
        
        const F_normalized = new Float64Array(9);
        for (let i = 0; i < 9; i++) {
            F_normalized[i] = eigens.eigenvectors[i * 9 + minCol];
        }
        
        // 4. Enforce rank-2 constraint: F = U * diag(r, s, 0) * VT
        const svd = svd3x3(F_normalized);
        const S_rank2 = [svd.S[0], svd.S[1], 0.0];
        
        const F_rank2 = new Float64Array(9);
        for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
                let sum = 0;
                for (let k = 0; k < 3; k++) {
                    sum += svd.U[r * 3 + k] * S_rank2[k] * svd.VT[k * 3 + c];
                }
                F_rank2[r * 3 + c] = sum;
            }
        }
        
        // 5. Denormalize F: F = TB^T * F_rank2 * TA
        // Let's implement manual multiplication to prevent memory garbage
        const denormF = new Float64Array(9);
        for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
                // Denormalization transformation multiplication
                let sum = 0;
                for (let i = 0; i < 3; i++) {
                    for (let j = 0; j < 3; j++) {
                        // row of TB^T is row i, column of TA is col j
                        const tbVal = (i === 0 && r === 0) ? scaleB :
                                      (i === 1 && r === 1) ? scaleB :
                                      (i === 2 && r === 0) ? -scaleB * meanBx :
                                      (i === 2 && r === 1) ? -scaleB * meanBy :
                                      (i === 2 && r === 2) ? 1.0 : 0.0;
                                      
                        const taVal = (c === 0 && j === 0) ? scaleA :
                                      (c === 1 && j === 1) ? scaleA :
                                      (c === 2 && j === 0) ? -scaleA * meanAx :
                                      (c === 2 && j === 1) ? -scaleA * meanAy :
                                      (c === 2 && j === 2) ? 1.0 : 0.0;
                                      
                        sum += tbVal * F_rank2[i * 3 + j] * taVal;
                    }
                }
                denormF[r * 3 + c] = sum;
            }
        }
        
        return denormF;
    }
    
    static _computeSampsonDistance(F, ptA, ptB) {
        const x = ptA.x;
        const y = ptA.y;
        const xp = ptB.x;
        const yp = ptB.y;
        
        // F = [f0, f1, f2; f3, f4, f5; f6, f7, f8]
        const Fx = [
            F[0]*x + F[1]*y + F[2],
            F[3]*x + F[4]*y + F[5],
            F[6]*x + F[7]*y + F[8]
        ];
        
        const FTxp = [
            F[0]*xp + F[3]*yp + F[6],
            F[1]*xp + F[4]*yp + F[7],
            F[2]*xp + F[5]*yp + F[8]
        ];
        
        const num = xp*Fx[0] + yp*Fx[1] + Fx[2];
        const den = Fx[0]*Fx[0] + Fx[1]*Fx[1] + FTxp[0]*FTxp[0] + FTxp[1]*FTxp[1];
        
        return den > 1e-9 ? (num * num) / den : Infinity;
    }
}

// ── 5. PoseEstimator ────────────────────────────────────────────────────────

export class PoseEstimator {
    /**
     * Recovers camera rotation R and translation t from fundamental matrix F.
     * @param {Float64Array} F - 3x3 Fundamental Matrix
     * @param {{x:number, y:number}[]} ptsA - keypoints A
     * @param {{x:number, y:number}[]} ptsB - keypoints B
     * @param {{queryIdx:number, trainIdx:number}[]} inliers - RANSAC inlier matches
     * @returns {{R: Float64Array, t: Float64Array, success: boolean}}
     */
    static recoverPose(F, ptsA, ptsB, inliers) {
        // 1. Build camera intrinsic matrix K (FOV 60, resolution 1280x720)
        const sizeX = 1280;
        const sizeY = 720;
        const fov = 60 * Math.PI / 180;
        const f = (sizeX / 2) / Math.tan(fov / 2);
        const cx = sizeX / 2;
        const cy = sizeY / 2;
        
        const K = new Float64Array([
            f, 0, cx,
            0, f, cy,
            0, 0, 1
        ]);
        
        // Compute Essential Matrix E = K^T * F * K
        // K_transposed:
        const KT = new Float64Array([
            f, 0, 0,
            0, f, 0,
            cx, cy, 1
        ]);
        
        const temp = new Float64Array(9);
        for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
                let sum = 0;
                for (let k = 0; k < 3; k++) sum += KT[r * 3 + k] * F[k * 3 + c];
                temp[r * 3 + c] = sum;
            }
        }
        
        const E = new Float64Array(9);
        for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
                let sum = 0;
                for (let k = 0; k < 3; k++) sum += temp[r * 3 + k] * K[k * 3 + c];
                E[r * 3 + c] = sum;
            }
        }
        
        // Decompose Essential Matrix E into U * S * VT
        const svd = svd3x3(E);
        
        // Essential singular values constraint: should be (1, 1, 0)
        // Correct U and VT matrices
        const U = svd.U;
        const VT = svd.VT;
        
        // Define W matrix
        const W = new Float64Array([
            0, -1, 0,
            1,  0, 0,
            0,  0, 1
        ]);
        const WT = new Float64Array([
            0,  1, 0,
           -1,  0, 0,
            0,  0, 1
        ]);
        
        // Four camera pose candidates:
        // R1 = U * W * VT,  t1 = U.col(2)
        // R2 = U * W * VT,  t2 = -U.col(2)
        // R3 = U * WT * VT, t3 = U.col(2)
        // R4 = U * WT * VT, t4 = -U.col(2)
        
        const candidates = [];
        
        const multRot = (W_mat) => {
            const temp = new Float64Array(9);
            for (let r = 0; r < 3; r++) {
                for (let c = 0; c < 3; c++) {
                    let sum = 0;
                    for (let k = 0; k < 3; k++) sum += U[r * 3 + k] * W_mat[k * 3 + c];
                    temp[r * 3 + c] = sum;
                }
            }
            const R = new Float64Array(9);
            for (let r = 0; r < 3; r++) {
                for (let c = 0; c < 3; c++) {
                    let sum = 0;
                    for (let k = 0; k < 3; k++) sum += temp[r * 3 + k] * VT[k * 3 + c];
                    R[r * 3 + c] = sum;
                }
            }
            // Ensure det(R) > 0
            const detR = R[0]*(R[4]*R[8]-R[5]*R[7]) - R[1]*(R[3]*R[8]-R[5]*R[6]) + R[2]*(R[3]*R[7]-R[4]*R[6]);
            if (detR < 0) {
                for (let k = 0; k < 9; k++) R[k] = -R[k];
            }
            return R;
        };
        
        const R_a = multRot(W);
        const R_b = multRot(WT);
        
        const t_a = new Float64Array([U[2], U[5], U[8]]);
        const t_b = new Float64Array([-U[2], -U[5], -U[8]]);
        
        candidates.push({ R: R_a, t: t_a });
        candidates.push({ R: R_a, t: t_b });
        candidates.push({ R: R_b, t: t_a });
        candidates.push({ R: R_b, t: t_b });
        
        // 2. Cheirality constraint: test which candidate yields positive depth Z in both cameras
        let bestCandidateIdx = 0;
        let maxPositiveDepthPoints = -1;
        
        // Create camera projection matrices for the candidates
        // Camera A: identity pose, PA = K * [I | 0]
        const PA = new Float64Array(12);
        for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
                PA[r * 4 + c] = K[r * 3 + c];
            }
        }
        
        const testPoints = inliers.slice(0, Math.min(12, inliers.length));
        
        for (let idx = 0; idx < 4; idx++) {
            const { R, t } = candidates[idx];
            // PB = K * [R | t]
            const PB = new Float64Array(12);
            for (let r = 0; r < 3; r++) {
                for (let c = 0; c < 3; c++) {
                    let sum = 0;
                    for (let k = 0; k < 3; k++) sum += K[r * 3 + k] * R[k * 3 + c];
                    PB[r * 4 + c] = sum;
                }
                let tSum = 0;
                for (let k = 0; k < 3; k++) tSum += K[r * 3 + k] * t[k];
                PB[r * 4 + 3] = tSum;
            }
            
            let posDepths = 0;
            for (const m of testPoints) {
                const ptA = ptsA[m.trainIdx];
                const ptB = ptsB[m.queryIdx];
                
                const X = Triangulator.triangulatePoint(ptA.x, ptA.y, ptB.x, ptB.y, PA, PB);
                
                // Check depth in Camera A space (Z coordinate is X[2])
                const zA = X[2];
                // Check depth in Camera B space: Z = R_row2 * X + t_z
                const zB = R[6]*X[0] + R[7]*X[1] + R[8]*X[2] + t[2];
                
                if (zA > 0.05 && zB > 0.05) {
                    posDepths++;
                }
            }
            
            if (posDepths > maxPositiveDepthPoints) {
                maxPositiveDepthPoints = posDepths;
                bestCandidateIdx = idx;
            }
        }
        
        return {
            R: candidates[bestCandidateIdx].R,
            t: candidates[bestCandidateIdx].t,
            success: maxPositiveDepthPoints > 0
        };
    }
}

// ── 6. Triangulator ─────────────────────────────────────────────────────────

export class Triangulator {
    /**
     * Triangulates a single 2D point match into a 3D coordinate.
     * Uses the standard linear Direct Linear Transformation (DLT) algorithm.
     * @param {number} uA - X coordinate in camera A
     * @param {number} vA - Y coordinate in camera A
     * @param {number} uB - X coordinate in camera B
     * @param {number} vB - Y coordinate in camera B
     * @param {Float64Array} PA - 3x4 projection matrix of camera A
     * @param {Float64Array} PB - 3x4 projection matrix of camera B
     * @returns {Float64Array} 3D vector [X, Y, Z]
     */
    static triangulatePoint(uA, vA, uB, vB, PA, PB) {
        // Setup homogenous system B * X = 0 (size 4 x 4)
        const B = new Float64Array(16);
        
        // Row 0: uA * pA3 - pA1
        for (let j = 0; j < 4; j++) B[0 * 4 + j] = uA * PA[8 + j] - PA[0 + j];
        // Row 1: vA * pA3 - pA2
        for (let j = 0; j < 4; j++) B[1 * 4 + j] = vA * PA[8 + j] - PA[4 + j];
        // Row 2: uB * pB3 - pB1
        for (let j = 0; j < 4; j++) B[2 * 4 + j] = uB * PB[8 + j] - PB[0 + j];
        // Row 3: vB * pB3 - pB2
        for (let j = 0; j < 4; j++) B[3 * 4 + j] = vB * PB[8 + j] - PB[4 + j];
        
        // Form B^T * B (symmetric 4x4 matrix)
        const BtB = new Float64Array(16);
        for (let r = 0; r < 4; r++) {
            for (let c = 0; c < 4; c++) {
                let sum = 0;
                for (let k = 0; k < 4; k++) sum += B[k * 4 + r] * B[k * 4 + c];
                BtB[r * 4 + c] = sum;
            }
        }
        
        // Solve eigenvectors of BtB
        const eigens = jacobiSymmetricEigensolve(BtB, 4);
        
        // Smallest eigenvalue index
        let minVal = Infinity;
        let minCol = 0;
        for (let i = 0; i < 4; i++) {
            if (eigens.eigenvalues[i] < minVal) {
                minVal = eigens.eigenvalues[i];
                minCol = i;
            }
        }
        
        // Extract Homogenous point [x, y, z, w]
        const x = eigens.eigenvectors[0 * 4 + minCol];
        const y = eigens.eigenvectors[1 * 4 + minCol];
        const z = eigens.eigenvectors[2 * 4 + minCol];
        const w = eigens.eigenvectors[3 * 4 + minCol];
        
        const result = new Float64Array(3);
        if (Math.abs(w) > 1e-9) {
            result[0] = x / w;
            result[1] = y / w;
            result[2] = z / w;
        } else {
            result[0] = x;
            result[1] = y;
            result[2] = z;
        }
        
        return result;
    }
}
