import {
    BufferGeometry,
    Points,
    PointsNodeMaterial,
    AdditiveBlending,
    NormalBlending,
    DynamicDrawUsage,
    BufferAttribute,
    Vector4,
    uniform,
    color,
    attribute,
    vec3,
    vec2,
    vec4,
    mix,
    clamp,
    step,
    dot,
    normalize,
    length,
    abs,
    negate,
    sin,
    varying,
    cameraPosition,
    float,
    sqrt,
    pow,
} from 'three/webgpu';

import { BOIDS_WGSL } from '../shaders/particles.jsx';
import { loadWhalePoints } from '../shaders/whale_data.jsx';

const COUNT = 1_000_000;
const WORKGROUP = 256;
const WHALE_PTS = 50_000;

export class ParticleSystem {
    constructor() {
        this.count = COUNT;
        this.params = {
            deltaTime: 0.016,
            separationW: 0.35,
            cohesionW: 0.15,
            alignmentW: 0.25,
            radius: 0.40,
            maxSpeed: 0.50,
            boundary: 4.0,
            time: 0,
            mode: 0,
            renderMode: 0,
            size: 0.04,
            particleCount: COUNT,
        };

        this._device = null;
        this._pipeline = null;
        this._bindGroups = [null, null];
        this._posBuffers = [null, null];
        this._velBuffers = [null, null];
        this._paramsUBO = null;
        this._modeUBO = null;
        this._whalePtsBuffer = null;
        this._readbackBuffer = null;
        this._ping = 0;
        this._readbackPending = false;
        this._readbackFrame = 0;

        this._transitionBlend = 1.0;
        this._transitionRate = 0.55;

        // Render mode: 'additive' | 'normal' | 'heat' | 'depth'
        this._renderMode = 'additive';

        this._positionArray = new Float32Array(COUNT * 4);
        this._posXYZ = new Float32Array(COUNT * 3);
        this._wData = new Float32Array(COUNT);

        this._uC0 = null;
        this._uC1 = null;
        this._uC2 = null;
        this._uC3 = null;

        this._sizeNode = null;

        this.points = null;
        this.geometry = null;
        this.material = null;
    }

    updateCamera(camera) {
        const e = camera.matrixWorldInverse.elements;
        if (!this._uC0) {
            this._uC0 = uniform(new Vector4(e[0], e[1], e[2], e[3]));
            this._uC1 = uniform(new Vector4(e[4], e[5], e[6], e[7]));
            this._uC2 = uniform(new Vector4(e[8], e[9], e[10], e[11]));
            this._uC3 = uniform(new Vector4(e[12], e[13], e[14], e[15]));
        } else {
            this._uC0.value.set(e[0], e[1], e[2], e[3]);
            this._uC1.value.set(e[4], e[5], e[6], e[7]);
            this._uC2.value.set(e[8], e[9], e[10], e[11]);
            this._uC3.value.set(e[12], e[13], e[14], e[15]);
        }
    }

    async init(renderer) {
        this._device = renderer.backend.device;
        if (!this._device) throw new Error('No GPUDevice');

        // ── Load whale surface point cloud ───────────────────────────────────
        console.log('[AM] Loading whale surface cloud...');
        const whalePts = await loadWhalePoints();   // Float32Array(WHALE_PTS * 4)
        console.log(`[AM] Whale points loaded: ${whalePts.length / 4} vec4s`);

        // ── Fisher-Yates shuffle on the whale surface point cloud ────────────
        //
        // WHY THIS IS NEEDED:
        // Area-weighted barycentric sampling concentrates surface points on
        // large mesh faces (broad dorsal/flank) and places fewer points on
        // small-face regions (abdomen, pectoral fins, rostrum).
        //
        // The WGSL shader assigns each particle a fixed target via:
        //   wIdx = idx % WHALE_PTS
        //
        // Without shuffling, setDrawRange(0, N) always activates particles
        // whose indices — and therefore whose surface targets — cluster around
        // the same anatomical regions. At reduced counts (100k–500k), the
        // sparsely-sampled abdomen/fin regions get proportionally fewer active
        // particles chasing them, making those areas visually thin and lighter
        // compared to the dense dorsal surface.
        //
        // Shuffling once at startup randomises which surface points sit at
        // which indices, so any contiguous slice of active particles covers
        // the full body surface proportionally — abdomen included.
        // Cost: ~1ms on the CPU, runs once, zero GPU overhead.
        //
        console.log('[AM] Shuffling whale surface points for uniform coverage...');
        for (let i = WHALE_PTS - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            const bi = i * 4;
            const bj = j * 4;
            for (let k = 0; k < 4; k++) {
                const tmp = whalePts[bi + k];
                whalePts[bi + k] = whalePts[bj + k];
                whalePts[bj + k] = tmp;
            }
        }
        console.log('[AM] Shuffle complete.');

        // Upload shuffled surface cloud to GPU
        this._whalePtsBuffer = this._device.createBuffer({
            size: WHALE_PTS * 4 * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            label: 'whalePoints',
        });
        this._device.queue.writeBuffer(this._whalePtsBuffer, 0, whalePts);

        this._buildPositions();
        this._initGPUBuffers();
        await this._initPipeline();
        this._initBindGroups();
        this._initReadbackBuffer();
        this._buildThreeObject();

        this._device.lost.then(info => {
            console.error('WebGPU device lost:', info.message);
            setTimeout(() => location.reload(), 1000);
        });

        const enc = this._device.createCommandEncoder();
        enc.copyBufferToBuffer(this._posBuffers[0], 0, this._readbackBuffer, 0, COUNT * 4 * 4);
        this._device.queue.submit([enc.finish()]);
        await this._readbackPositions();
        console.log('[AM] Init complete — 1M UHD particles ready.');
    }

    _buildPositions() {
        this._initPosData = new Float32Array(COUNT * 4);
        this._initVelData = new Float32Array(COUNT * 4);
        for (let i = 0; i < COUNT; i++) {
            const b = i * 4;
            const theta = Math.random() * Math.PI * 2;
            const phi = Math.acos(2 * Math.random() - 1);
            const r = Math.cbrt(Math.random()) * 2.5;
            this._initPosData[b] = r * Math.sin(phi) * Math.cos(theta);
            this._initPosData[b + 1] = r * Math.sin(phi) * Math.sin(theta);
            this._initPosData[b + 2] = r * Math.cos(phi);
            this._initPosData[b + 3] = 1.0;
            this._initVelData[b] = (Math.random() - 0.5) * 0.08;
            this._initVelData[b + 1] = (Math.random() - 0.5) * 0.08;
            this._initVelData[b + 2] = (Math.random() - 0.5) * 0.08;
        }
    }

    _initGPUBuffers() {
        const dev = this._device;
        const size = COUNT * 4 * 4;
        const flags = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

        this._posBuffers[0] = dev.createBuffer({ size, usage: flags });
        this._velBuffers[0] = dev.createBuffer({ size, usage: flags });
        this._posBuffers[1] = dev.createBuffer({ size, usage: flags });
        this._velBuffers[1] = dev.createBuffer({ size, usage: flags });

        dev.queue.writeBuffer(this._posBuffers[0], 0, this._initPosData);
        dev.queue.writeBuffer(this._velBuffers[0], 0, this._initVelData);

        // 10 floats in Params struct → pad to 48 bytes
        this._paramsUBO = dev.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this._modeUBO = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

        // Scan target positions — one vec4 per particle, written once per scan
        this._scanTargetBuffer = dev.createBuffer({
            size: COUNT * 16, // vec4 = 16 bytes
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            label: 'scanTargetBuffer'
        });
    }

    async _initPipeline() {
        const dev = this._device;
        const module = dev.createShaderModule({ code: BOIDS_WGSL });
        const info = await module.getCompilationInfo();
        info.messages
            .filter(m => m.type === 'error')
            .forEach(m => console.error(`[AM] WGSL error line ${m.lineNum}: ${m.message}`));

        const bgl = dev.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
                { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // scanTargetBuffer
                { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }, // whalePoints
                { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }, // modeUBO
            ],
        });
        this._bgl = bgl;

        this._pipeline = await dev.createComputePipelineAsync({
            layout: dev.createPipelineLayout({ bindGroupLayouts: [bgl] }),
            compute: { module, entryPoint: 'main' },
        });
    }

    _initBindGroups() {
        for (let i = 0; i < 2; i++) {
            this._bindGroups[i] = this._device.createBindGroup({
                layout: this._bgl,
                entries: [
                    { binding: 0, resource: { buffer: this._posBuffers[i] } },
                    { binding: 1, resource: { buffer: this._velBuffers[i] } },
                    { binding: 2, resource: { buffer: this._posBuffers[1 - i] } },
                    { binding: 3, resource: { buffer: this._velBuffers[1 - i] } },
                    { binding: 4, resource: { buffer: this._paramsUBO } },
                    { binding: 5, resource: { buffer: this._scanTargetBuffer } },
                    { binding: 6, resource: { buffer: this._whalePtsBuffer } },
                    { binding: 7, resource: { buffer: this._modeUBO } },
                ],
            });
        }
    }

    _initReadbackBuffer() {
        this._readbackBuffer = this._device.createBuffer({
            size: COUNT * 4 * 4,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
    }

    _buildThreeObject() {
        this.geometry = new BufferGeometry();

        this._posXYZAttr = new BufferAttribute(this._posXYZ, 3);
        this._posXYZAttr.usage = DynamicDrawUsage;
        this.geometry.setAttribute('position', this._posXYZAttr);

        this._wDataAttr = new BufferAttribute(this._wData, 1);
        this._wDataAttr.usage = DynamicDrawUsage;
        this.geometry.setAttribute('wData', this._wDataAttr);

        this.material = new PointsNodeMaterial({
            transparent: true,
            blending: AdditiveBlending,
            depthWrite: false,
            depthTest: false,
            sizeAttenuation: true,
        });

        this._sizeNode = uniform(this.params.size);
        this.material.sizeNode = this._sizeNode.mul(80.0);
        this.material.colorNode = vec3(0.5, 0.5, 0.5);
        this.material.opacityNode = uniform(0.4);

        this.points = new Points(this.geometry, this.material);
        this.points.frustumCulled = false;

        this.geometry.setDrawRange(0, this.params.particleCount);
        this.setMode(this.params.mode);
    }

    async update(dt) {
        const p = this.params;
        p.deltaTime = Math.min(dt, 0.033);
        p.time += dt;

        if (this._transitionBlend < 1.0) {
            this._transitionBlend = Math.min(1.0, this._transitionBlend + dt * this._transitionRate);
        }

        if (this._sizeNode) this._sizeNode.value = p.size;

        this._device.queue.writeBuffer(this._paramsUBO, 0, new Float32Array([
            p.deltaTime, p.separationW, p.cohesionW, p.alignmentW,
            p.radius, p.maxSpeed, p.boundary, p.time,
            p.particleCount, this._transitionBlend, 0, 0,
        ]));
        this._device.queue.writeBuffer(this._modeUBO, 0, new Uint32Array([p.mode, 0, 0, 0]));

        const enc = this._device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(this._pipeline);
        pass.setBindGroup(0, this._bindGroups[this._ping]);
        pass.dispatchWorkgroups(Math.ceil(COUNT / WORKGROUP));
        pass.end();

        // Throttle readback to every other frame for 60+ FPS
        this._readbackFrame++;
        const doReadback = !this._readbackPending && (this._readbackFrame % 2 === 0);

        if (doReadback) {
            const byteSize = p.particleCount * 4 * 4;
            enc.copyBufferToBuffer(
                this._posBuffers[1 - this._ping], 0,
                this._readbackBuffer, 0,
                byteSize
            );
        }

        this._device.queue.submit([enc.finish()]);
        if (doReadback) this._readbackPositions();
        this._ping = 1 - this._ping;
    }

    async _readbackPositions() {
        if (this._readbackPending) return;
        this._readbackPending = true;
        try {
            const byteSize = this.params.particleCount * 4 * 4;
            await this._readbackBuffer.mapAsync(GPUMapMode.READ, 0, byteSize);
            const src = new Float32Array(this._readbackBuffer.getMappedRange(0, byteSize));
            this._positionArray.set(src);
            this._readbackBuffer.unmap();

            const count = this.params.particleCount;
            for (let i = 0; i < count; i++) {
                const s = i * 4;
                const d = i * 3;
                this._posXYZ[d] = this._positionArray[s];
                this._posXYZ[d + 1] = this._positionArray[s + 1];
                this._posXYZ[d + 2] = this._positionArray[s + 2];
                this._wData[i] = this._positionArray[s + 3];
            }

            this.geometry.attributes.position.needsUpdate = true;
            this.geometry.attributes.wData.needsUpdate = true;
        } catch (err) {
            console.error('[AM] Readback error:', err);
        } finally {
            this._readbackPending = false;
        }
    }

    // ── Applies active render mode on top of sim-mode colours.
    //    Called at the end of setMode() every time either changes.
    _applyRenderMode() {
        const rm = this._renderMode ?? 'additive';

        switch (rm) {

            case 'additive':
                this.material.blending = AdditiveBlending;
                this.material.depthTest = false;
                break;

            case 'normal':
                // Normal blending — particles occlude each other, solid/volumetric
                this.material.blending = NormalBlending;
                this.material.opacityNode = uniform(0.85);
                this.material.depthTest = true;
                this.material.depthWrite = false;
                break;

            case 'heat': {
                // Full colour override: black → red → orange → yellow → white
                this.material.blending = AdditiveBlending;
                this.material.depthTest = false;
                const w = varying(attribute('wData'));
                const intensity = clamp(w, 0.0, 1.0);
                let heat = mix(color(0x000000), color(0x8b0000),
                    clamp(intensity.mul(4.0), 0.0, 1.0));
                heat = mix(heat, color(0xff4500),
                    clamp(intensity.sub(0.25).mul(4.0), 0.0, 1.0));
                heat = mix(heat, color(0xffa500),
                    clamp(intensity.sub(0.50).mul(4.0), 0.0, 1.0));
                heat = mix(heat, color(0xffff00),
                    clamp(intensity.sub(0.75).mul(4.0), 0.0, 1.0));
                heat = mix(heat, color(0xffffff),
                    clamp(intensity.sub(0.90).mul(10.0), 0.0, 1.0));
                this.material.colorNode = varying(heat);
                this.material.opacityNode = mix(uniform(0.05), uniform(0.30), intensity);
                break;
            }

            case 'depth': {
                // Colour by camera-space Z: white = near, deep blue = far
                this.material.blending = AdditiveBlending;
                this.material.depthTest = false;
                const pos = attribute('position');
                const camZ = negate(this._uC2.dot(vec4(pos, 1.0)));
                const t = clamp(camZ.div(float(20.0)), 0.0, 1.0);
                const depthCol = mix(color(0xffffff), color(0x0033aa), t);
                this.material.colorNode = varying(depthCol);
                this.material.opacityNode = mix(uniform(0.25), uniform(0.06), t);
                break;
            }
        }
    }

    setMode(mode) {
        if (this.params.mode !== mode) this._transitionBlend = 0.0;
        this.params.mode = mode;
        if (!this.material) return;

        // Reset render state so previous render-mode overrides don't bleed through
        this.material.blending = AdditiveBlending;
        this.material.depthTest = false;
        this.material.depthWrite = false;

        // Restore draw range if leaving mode 4
        if (mode !== 4 && this.geometry) {
            this.geometry.setDrawRange(0, this.params.particleCount);
        }

        const w = varying(attribute('wData'));

        switch (mode) {

            case 0: { // Murmuration
                const intensity = clamp(w, 0.0, 1.0);
                const base = mix(color(0x8ba6c9), color(0x2a446b),
                    clamp(intensity.mul(2.0), 0.0, 1.0));
                const burst = clamp(intensity.sub(0.6).mul(2.5), 0.0, 1.0);
                this.material.colorNode = varying(mix(base, color(0xffc547), burst));
                this.material.opacityNode = uniform(0.135);
                break;
            }

            case 1: { // Galaxy
                const intensity = clamp(w, 0.0, 1.0);
                let plasma = mix(color(0x190833), color(0xe64ccc),
                    clamp(intensity.mul(3.3), 0.0, 1.0));
                plasma = mix(plasma, color(0x3380ff),
                    clamp(intensity.sub(0.3).mul(3.3), 0.0, 1.0));
                plasma = mix(plasma, color(0xffe5b3),
                    clamp(intensity.sub(0.6).mul(4.0), 0.0, 1.0));
                plasma = mix(plasma, color(0xffffff),
                    clamp(intensity.sub(0.85).mul(6.6), 0.0, 1.0));
                this.material.colorNode = varying(plasma);
                this.material.opacityNode = mix(uniform(0.045), uniform(0.27), intensity);
                break;
            }

            case 2: { // Tornado
                const intensity = clamp(w, 0.0, 1.0);
                this.material.colorNode = varying(mix(color(0x4a4f54), color(0x362c24), intensity));
                this.material.opacityNode = uniform(0.18);
                break;
            }

            case 3: { // Blue Whale
                const intensity = clamp(w, 0.0, 1.0);
                let col = mix(color(0x0d1f2d), color(0x1e4d6b),
                    clamp(intensity.mul(3.0), 0.0, 1.0));
                col = mix(col, color(0x3d7a9e),
                    clamp(intensity.sub(0.28).mul(3.5), 0.0, 1.0));
                col = mix(col, color(0x7ab8d4),
                    clamp(intensity.sub(0.55).mul(3.5), 0.0, 1.0));
                col = mix(col, color(0xc8eaf5),
                    clamp(intensity.sub(0.80).mul(5.0), 0.0, 1.0));
                col = mix(col, color(0xe8f8ff),
                    clamp(intensity.sub(0.92).mul(12.0), 0.0, 1.0));
                this.material.colorNode = varying(col);
                this.material.opacityNode = mix(uniform(0.075), uniform(0.24), intensity);
                break;
            }

            case 4: { // Scan target visualization
                const intensity = clamp(w, 0.0, 1.0);
                let col = mix(color(0x0a2540), color(0x00d2ff), clamp(intensity.mul(2.0), 0.0, 1.0));
                col = mix(col, color(0xffffff), clamp(intensity.sub(0.5).mul(2.0), 0.0, 1.0));
                this.material.colorNode = varying(col);
                this.material.opacityNode = mix(uniform(0.15), uniform(0.6), intensity);
                break;
            }
        }

        // Apply active render mode on top of sim-mode colours
        this._applyRenderMode();

        this.material.needsUpdate = true;
    }

    // Stores the render mode and re-runs setMode() so _applyRenderMode() fires.
    // Was broken before: discarded the mode argument entirely.
    setRenderMode(mode) {
        this._renderMode = mode;
        this.setMode(this.params.mode);
    }

    setParticleCount(count) {
        this.params.particleCount = Math.min(Math.max(count, 1000), COUNT);
        if (this.geometry) {
            if (this.params.mode === 4 && this._lastScanCount) {
                this.geometry.setDrawRange(0, Math.min(this._lastScanCount, this.params.particleCount));
            } else {
                this.geometry.setDrawRange(0, this.params.particleCount);
            }
        }
    }

    reset() {
        this._buildPositions();
        const zeros = new Float32Array(COUNT * 4);
        if (this._positionArray && this.geometry) {
            this._positionArray.set(this._initPosData);
            this.geometry.attributes.position.needsUpdate = true;
        }
        this._device.queue.writeBuffer(this._posBuffers[0], 0, this._initPosData);
        this._device.queue.writeBuffer(this._velBuffers[0], 0, this._initVelData);
        this._device.queue.writeBuffer(this._posBuffers[1], 0, zeros);
        this._device.queue.writeBuffer(this._velBuffers[1], 0, zeros);
        this._ping = 0;
        this.params.time = 0;
        this._transitionBlend = 0.0;
    }

    loadScanCloud(points, count) {
        const paddedArray = new Float32Array(COUNT * 4);
        
        // Pad input points cyclically up to 1M
        for (let i = 0; i < COUNT; i++) {
            const destIdx = i * 4;
            const srcIdx = (i % count) * 4;
            paddedArray[destIdx]     = points[srcIdx];
            paddedArray[destIdx + 1] = points[srcIdx + 1];
            paddedArray[destIdx + 2] = points[srcIdx + 2];
            paddedArray[destIdx + 3] = points[srcIdx + 3];
        }

        this._lastScanCount = count;

        // Write directly to scan target positions buffer
        this._device.queue.writeBuffer(this._scanTargetBuffer, 0, paddedArray);

        // Start particles immediately at target scan positions
        this._device.queue.writeBuffer(this._posBuffers[this._ping], 0, paddedArray);

        this.setMode(4);

        if (this.geometry) {
            this.geometry.setDrawRange(0, Math.min(count, this.params.particleCount));
        }
    }

    updateScanCloudLive(points, count) {
        // Same as loadScanCloud but:
        // 1. Does NOT reset _transitionBlend — particles already in Mode 4 just update positions
        // 2. Only writes the first `count * 16` bytes to _scanTargetBuffer (partial update)
        // 3. Sets geometry.setDrawRange(0, Math.min(count, this.params.particleCount))
        // 4. Does NOT call queue.writeBuffer on posBuffer — targets update smoothly via spring
        if (this.params.mode !== 4) {
            this.loadScanCloud(points, count);  // first time: full init
            return;
        }
        const slice = points.subarray(0, count * 4);
        this._device.queue.writeBuffer(this._scanTargetBuffer, 0, slice);
        if (this.geometry) {
            this.geometry.setDrawRange(0, Math.min(count, this.params.particleCount));
        }
    }

    dispose() {
        this.geometry?.dispose();
        this.material?.dispose();
        this._posBuffers[0]?.destroy();
        this._posBuffers[1]?.destroy();
        this._velBuffers[0]?.destroy();
        this._velBuffers[1]?.destroy();
        this._paramsUBO?.destroy();
        this._modeUBO?.destroy();
        this._whalePtsBuffer?.destroy();
        this._readbackBuffer?.destroy();
        this._scanTargetBuffer?.destroy();
    }
}