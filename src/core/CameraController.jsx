import { Quaternion, Vector3, Vector2, Euler } from 'three/webgpu';

export class CameraController {
    constructor(camera, domElement) {
        this.camera = camera;
        this.dom = domElement;
        this.enabled = true;
        this.autoSpin = false;
        this.spinSpeed = 0.003;

        this._quat = new Quaternion();
        this._dragging = false;
        this._prev = new Vector2();
        this._curr = new Vector2();
        this._radius = 8.0;
        this._targetRad = 8.0;
        this.euler = new Euler();

        this._onDown = this._onDown.bind(this);
        this._onMove = this._onMove.bind(this);
        this._onUp = this._onUp.bind(this);
        this._onWheel = this._onWheel.bind(this);

        domElement.addEventListener('mousedown', this._onDown);
        domElement.addEventListener('mousemove', this._onMove);
        domElement.addEventListener('mouseup', this._onUp);
        domElement.addEventListener('mouseleave', this._onUp);
        domElement.addEventListener('wheel', this._onWheel, { passive: true });
    }

    _onDown(e) {
        if (!this.enabled) return;
        this._dragging = true;
        this._prev.set(e.clientX, e.clientY);
        this.dom.style.cursor = 'grabbing';
    }

    _onMove(e) {
        if (!this.enabled || !this._dragging) return;

        this._curr.set(e.clientX, e.clientY);

        const dx = this._curr.x - this._prev.x;
        const dy = this._curr.y - this._prev.y;

        const s = 0.004;

        const qX = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), dy * s);
        const qY = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), dx * s);

        this._quat.premultiply(qY).premultiply(qX).normalize();
        this._prev.copy(this._curr);
    }

    _onUp() {
        this._dragging = false;
        this.dom.style.cursor = 'grab';
    }

    _onWheel(e) {
        if (!this.enabled) return;
        this._targetRad = Math.max(1.5, Math.min(22, this._targetRad + e.deltaY * 0.01));
    }

    resetView() {
        this._quat.identity();
        this._targetRad = 8.0;
    }

    // Snap to a preset angle for galaxy observation (tilted ~45° from above so the disk is visible)
    setGalaxyView() {
        this._quat.identity();
        // Tilt the camera 50° down so the galaxy disk faces the viewer instead of edge-on
        const tiltQ = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), -Math.PI * 0.28);
        this._quat.premultiply(tiltQ);
        this._targetRad = 10.0;
    }

    update(dt) {
        this._radius += (this._targetRad - this._radius) * Math.min(dt * 8, 1);

        if (this.autoSpin && !this._dragging) {
            const q = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), this.spinSpeed);
            this._quat.premultiply(q);
        }

        const offset = new Vector3(0, 0, this._radius).applyQuaternion(this._quat);

        this.camera.position.copy(offset);
        this.camera.lookAt(0, 0, 0);

        this.euler.setFromQuaternion(this._quat);
    }

    dispose() {
        this.dom.removeEventListener('mousedown', this._onDown);
        this.dom.removeEventListener('mousemove', this._onMove);
        this.dom.removeEventListener('mouseup', this._onUp);
        this.dom.removeEventListener('mouseleave', this._onUp);
        this.dom.removeEventListener('wheel', this._onWheel);
    }
}