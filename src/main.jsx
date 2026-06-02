// AetherMorph — Main

import {
    Scene, PerspectiveCamera, FogExp2, Clock, MathUtils, WebGPURenderer
} from 'three/webgpu';

import { ParticleSystem }    from './core/ParticleSystem.jsx';
import { CameraController }  from './core/CameraController.jsx';
import { scanUI }            from './scan/ScanUI.js';
import { depthEstimator }    from './scan/DepthEstimator.js';
import { samSegmentor }      from './scan/segmentation/SAMSegmentor.js';
import { realtimeScanLoop }  from './scan/realtime/RealtimeScanLoop.js';

const $ = id => document.getElementById(id);

function setProgress(pct, lbl) {
    const fill = $('loading-fill');
    const sub = $('loading-sub');
    if (fill) fill.style.width = pct + '%';
    if (sub) sub.textContent = lbl;
}

// ── WebGPU check ──────────────────────────────────────────────────────────────
if (!navigator.gpu) {
    $('loading').style.display = 'none';
    $('webgpu-warning').style.display = 'flex';
    throw new Error('WebGPU not supported');
}

// ── Scene ─────────────────────────────────────────────────────────────────────
const scene = new Scene();
scene.fog = new FogExp2(0x000005, 0.014);

const camera = new PerspectiveCamera(60, innerWidth / innerHeight, 0.01, 200);
camera.position.set(0, 0, 8);

setProgress(10, 'creating renderer...');

const renderer = new WebGPURenderer({ antialias: false });
renderer.setPixelRatio(devicePixelRatio);
renderer.setSize(innerWidth, innerHeight);
document.getElementById('canvas-container').appendChild(renderer.domElement);
renderer.domElement.style.cursor = 'grab';

setProgress(25, 'initializing gpu...');
await renderer.init();

if (!renderer.backend.device) {
    $('loading').style.display = 'none';
    const warn = $('webgpu-warning');
    warn.style.display = 'flex';
    warn.innerHTML = `
        <div class="warn-title">WEBGPU ADAPTER KILLED</div>
        <div class="warn-sub">
            The previous GPU freeze caused Chrome to temporarily disable WebGPU for safety.<br><br>
            <b>Please close this tab completely and open a new one.</b><br>
            If the issue persists, completely restart your browser to restore GPU access.
        </div>
    `;
    throw new Error('WebGPU disabled by browser.');
}

renderer.backend.device.lost.then(info => {
    console.error('WebGPU device lost:', info.message);
    setTimeout(() => location.reload(), 1000);
});

setProgress(50, 'building particle system...');
const particles = new ParticleSystem();
await particles.init(renderer);
scene.add(particles.points);

const camCtrl = new CameraController(camera, renderer.domElement);

setProgress(75, 'pre-warming depth model...');
try {
    await depthEstimator.init(); // Non-fatal: model will be fetched lazily on first scan
} catch (warmErr) {
    console.warn('[main] Depth model pre-warm failed (network?). Will retry on first scan.', warmErr.message);
}

// Pre-warm SAM 2 at startup alongside the existing simulation init — lazy load, background, no blocking
samSegmentor.init(progress => {
    console.log('SAM 2 loading:', progress + '%');
}).catch(e => console.warn('SAM 2 preload failed, will load on first scan:', e));

// Wire onCloudUpdate callback from RealtimeScanLoop to particleSystem.updateScanCloudLive()
let lastLiveUpdate = 0;
realtimeScanLoop._onCloudUpdateWired = (liveCloud) => {
    const now = Date.now();
    if (now - lastLiveUpdate >= 100) {
        particles.updateScanCloudLive(liveCloud.points, liveCloud.count);
        lastLiveUpdate = now;
    }
};

renderer.renderAsync(scene, camera);
setProgress(100, 'ready');

setTimeout(() => {
    const el = $('loading');
    el?.classList.add('fade-out');
    setTimeout(() => el?.remove(), 800);
}, 300);

const clock = new Clock();
let paused = false;
let frameCount = 0;
let fpsTimer = 0;

async function animate() {
    requestAnimationFrame(animate);

    const dt = clock.getDelta();
    fpsTimer += dt;
    frameCount++;

    if (fpsTimer >= 0.5) {
        const fps = Math.round(frameCount / fpsTimer);
        fpsTimer = frameCount = 0;
        const el = $('stat-fps');
        if (el) {
            el.textContent = fps;
            el.className = 'stat-value ' + (fps >= 55 ? 'good' : fps >= 30 ? 'accent' : '');
        }
        const fe = $('stat-frame');
        if (fe) fe.textContent = (dt * 1000).toFixed(1) + 'ms';
    }

    if (!paused) await particles.update(dt);

    camera.updateMatrixWorld();
    particles.updateCamera(camera);

    camCtrl.update(dt);

    const e = camCtrl.euler;
    const rx = $('rot-x'); if (rx) rx.textContent = MathUtils.radToDeg(e.x).toFixed(1) + '°';
    const ry = $('rot-y'); if (ry) ry.textContent = MathUtils.radToDeg(e.y).toFixed(1) + '°';
    const rz = $('rot-z'); if (rz) rz.textContent = MathUtils.radToDeg(e.z).toFixed(1) + '°';

    await renderer.renderAsync(scene, camera);
}

requestAnimationFrame(animate);

// ── Resize ────────────────────────────────────────────────────────────────────
window.addEventListener('resize', () => {
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
});

// ── Keyboard ──────────────────────────────────────────────────────────────────
window.addEventListener('keydown', e => {
    if (e.code === 'Space') { e.preventDefault(); paused = !paused; }
    if (e.code === 'KeyR') camCtrl.resetView();
    if (e.code === 'KeyF') {
        if (!document.fullscreenElement) document.documentElement.requestFullscreen();
        else document.exitFullscreen();
    }
});

// ── Top bar mode buttons ──────────────────────────────────────────────────────
function setActive(id) {
    // Deactivate topbar buttons AND the scan mode-btn
    document.querySelectorAll('.topbar-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.mode-btn').forEach(b => {
        if (b.id === 'btn-scan') b.classList.remove('active');
    });
    $(id)?.classList.add('active');

    if (id === 'btn-whale') {
        document.body.classList.add('mode-whale');
    } else {
        document.body.classList.remove('mode-whale');
    }
}

$('btn-boids')?.addEventListener('click', () => {
    particles.setMode(0);
    setActive('btn-boids');
});

$('btn-galaxy')?.addEventListener('click', () => {
    particles.setMode(1);
    setActive('btn-galaxy');
    camCtrl.setGalaxyView();
});

$('btn-vortex')?.addEventListener('click', () => {
    particles.setMode(2);
    setActive('btn-vortex');
});

$('btn-whale')?.addEventListener('click', () => {
    particles.setMode(3);
    setActive('btn-whale');
});

$('btn-reset')?.addEventListener('click', () => {
    particles.reset();
    particles.setMode(0);
    camCtrl.resetView();
    setActive('btn-boids');
});

// ── Auto spin ─────────────────────────────────────────────────────────────────
$('btn-spin')?.addEventListener('click', () => {
    camCtrl.autoSpin = !camCtrl.autoSpin;
    const btn = $('btn-spin');
    if (btn) {
        btn.textContent = camCtrl.autoSpin ? 'ON' : 'OFF';
        btn.classList.toggle('active', camCtrl.autoSpin);
    }
});

// ── Simulation sliders ────────────────────────────────────────────────────────
function bindSlider(slId, valId, key) {
    const sl = $(slId), vl = $(valId);
    if (!sl) return;
    sl.addEventListener('input', () => {
        particles.params[key] = parseFloat(sl.value);
        if (vl) vl.textContent = parseFloat(sl.value).toFixed(2);
    });
}

const slCount = $('sl-count');
if (slCount) {
    slCount.addEventListener('input', () => {
        const c = parseInt(slCount.value);
        particles.setParticleCount(c);
        $('val-count').textContent = (c / 1000).toFixed(0) + 'k';
        $('stat-count').textContent = c.toLocaleString();
    });
}

bindSlider('sl-sep', 'val-sep', 'separationW');
bindSlider('sl-coh', 'val-coh', 'cohesionW');
bindSlider('sl-ali', 'val-ali', 'alignmentW');
bindSlider('sl-spd', 'val-spd', 'maxSpeed');
bindSlider('sl-rad', 'val-rad', 'radius');
bindSlider('sl-size', 'val-size', 'size');

// ── Render mode buttons ───────────────────────────────────────────────────────
// Each button carries data-mode="additive|normal|heat|depth".
// setRenderMode() now correctly stores the mode in particles._renderMode
// and re-runs setMode() so _applyRenderMode() fires on top of the sim colours.
document.querySelectorAll('.mode-btn').forEach(btn => {
    // Skip the SCAN button — it doesn't carry a data-mode attribute
    if (!btn.dataset.mode) return;
    btn.addEventListener('click', () => {
        document.querySelectorAll('.mode-btn[data-mode]').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        particles.setRenderMode(btn.dataset.mode);
    });
});

// ── Scan capture button ────────────────────────────────────────────────────
$('btn-scan')?.addEventListener('click', () => {
    // Open the scan modal; callback fires when user clicks LAUNCH IN AETHERMORPH
    scanUI.show((assembledCloud) => {
        // assembledCloud: { points: Float32Array, count, voxelSize, scaleFactor, bounds }
        console.log('[main] Scan cloud received — loading into GPU buffers…', {
            count: assembledCloud.count,
            scaleFactor: assembledCloud.scaleFactor,
        });

        // Upload to GPU and switch to Mode 4 (Scan)
        particles.loadScanCloud(assembledCloud.points, assembledCloud.count);

        // Mark the SCAN button as the active simulation mode
        setActive('btn-scan');
        $('btn-scan')?.classList.add('active');

        // Sync the particle-count slider and display to the scan cloud size
        const clampedCount = Math.min(assembledCloud.count, 1_000_000);
        particles.params.particleCount = clampedCount;
        const slCount = $('sl-count');
        if (slCount) slCount.value = clampedCount;
        const valCount = $('val-count');
        if (valCount) valCount.textContent = (clampedCount / 1000).toFixed(0) + 'k';
        const statCount = $('stat-count');
        if (statCount) statCount.textContent = clampedCount.toLocaleString();

        console.log('[main] Mode 4 (Scan) active — particles locked to scan positions ✓');
    });
});