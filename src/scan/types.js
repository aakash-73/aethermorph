/**
 * @typedef {Object} ScannedFrame
 * @property {string} pose
 * @property {ImageBitmap} imageBitmap
 * @property {Float32Array} depthMap
 * @property {number} width
 * @property {number} height
 */

/**
 * @typedef {Object} AssembledCloud
 * @property {Float32Array} points  - flat [x,y,z,intensity] quads
 * @property {number} count         - number of valid points
 * @property {number} voxelSize     - final voxel size used after auto-tuning
 * @property {{ min: Object, max: Object }} bounds - world bounds before centering (min/max THREE.Vector3)
 */

