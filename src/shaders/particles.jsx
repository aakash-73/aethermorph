import { MURMURATION_WGSL, MURMURATION_WDATA_WGSL } from './murmuration.jsx';
import { GALAXY_WGSL, GALAXY_WDATA_WGSL } from './galaxy.jsx';
import { TORNADO_WGSL, TORNADO_WDATA_WGSL } from './tornado.jsx';
import { WHALE_WGSL, WHALE_WDATA_WGSL } from './whale_data.jsx';
import { scanShaderFragment } from './scan.jsx';

export const BOIDS_WGSL = `

fn hash_u(n: u32) -> f32 {
  var x: u32 = n;
  x ^= x >> 16u;
  x *= 0x45d9f3bu;
  x ^= x >> 16u;
  return f32(x) / 4294967295.0;
}

fn safeNorm(v: vec3<f32>) -> vec3<f32> {
  let l = length(v);
  return select(vec3<f32>(0.0), v / (l + 1e-6), l > 1e-6);
}

fn clampLen(v: vec3<f32>, m: f32) -> vec3<f32> {
  let l = length(v);
  return select(v, v / (l + 1e-6) * m, l > m);
}

fn boundaryForce(pos: vec3<f32>, size: f32) -> vec3<f32> {
  let margin = size * 0.22;
  let edge   = size - margin;
  var f = vec3<f32>(0.0);
  let a = abs(pos);
  let sx = smoothstep(edge, size, a.x);
  let sy = smoothstep(edge, size, a.y);
  let sz = smoothstep(edge, size, a.z);
  f.x = -sign(pos.x) * sx * sx * 2.5;
  f.y = -sign(pos.y) * sy * sy * 2.5;
  f.z = -sign(pos.z) * sz * sz * 2.5;
  return f;
}

struct Params {
  dt              : f32,
  sepW            : f32,
  cohW            : f32,
  aliW            : f32,
  radius          : f32,
  maxSpeed        : f32,
  boundary        : f32,
  time            : f32,
  pCount          : f32,
  transitionBlend : f32,
}

struct Mode {
  id : u32,
}

// ── Whale surface point cloud (50k × vec4) ────────────────
// Loaded from blue_whale.glb via area-weighted barycentric sampling.
// xyz = normalised world position, w = belly brightness [0=dorsal,1=belly]
@group(0) @binding(6) var<storage, read> whalePoints : array<vec4<f32>>;

@group(0) @binding(0) var<storage, read>       posIn  : array<vec4<f32>>;
@group(0) @binding(1) var<storage, read>       velIn  : array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> posOut : array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> velOut : array<vec4<f32>>;
@group(0) @binding(4) var<uniform> params : Params;
@group(0) @binding(5) var<storage, read> scanTargets: array<vec4<f32>>;
@group(0) @binding(7) var<uniform> mode   : Mode;

${scanShaderFragment}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {

  let idx   = gid.x;
  let total = min(arrayLength(&posIn), u32(params.pCount));
  if (idx >= total) { return; }

  let dt      = params.dt;
  let maxSpeed= params.maxSpeed;
  let boundary= params.boundary;
  let t       = params.time;
  let tBlend  = params.transitionBlend;

  var pos   = posIn[idx].xyz;
  var vel   = velIn[idx].xyz;
  var accel = vec3<f32>(0.0);

  // ── MODE 0 — MURMURATION ──────────────────────────────────
  if (mode.id == 0u) {
${MURMURATION_WGSL}
  }

  // ── MODE 1 — BARRED SPIRAL GALAXY ─────────────────────────
  else if (mode.id == 1u) {
${GALAXY_WGSL}
  }

  // ── MODE 2 — TORNADO ──────────────────────────────────────
  else if (mode.id == 2u) {
${TORNADO_WGSL}
  }

  // ── MODE 3 — BLUE WHALE (GLB surface cloud) ───────────────
  // Each particle is assigned a fixed target on the whale's surface
  // from the actual GLB mesh (50k sampled surface points, vec4 xyz+w).
  // The whale swims in a gentle circle. Particles follow their assigned
  // surface position with a spring force + CFD wake for trailing particles.
  else if (mode.id == 3u) {
${WHALE_WGSL}
  }

  // ── MODE 4 — SCAN ────────────────────────────────
  // Particles spring-lock to scan targets and write directly —
  // bypasses the shared integration block to avoid boundary fighting.
  else if (mode.id == 4u) {
    let newVel  = mode_scan(idx, pos, vel, params);
    let newPos  = pos + newVel * dt;
    let wData4  = scanTargets[idx].w;
    posOut[idx] = vec4<f32>(newPos, wData4);
    velOut[idx] = vec4<f32>(newVel, 0.0);
    return;
  }


  // ── STABILITY & INTEGRATION ───────────────────────────────
  accel += boundaryForce(pos, boundary) * select(1.0, 0.3, mode.id == 3u);
  accel  = clampLen(accel, 60.0);
  vel   += accel * dt;
  if (mode.id != 1u) { vel *= 0.985; }
  let spd = length(vel);
  if (spd > maxSpeed * 2.0 && spd > 1e-6) { vel = vel / spd * maxSpeed * 2.0; }
  pos += vel * dt;

  // ── wData ─────────────────────────────────────────────────
  var wData = clamp(spd * 2.0, 0.0, 1.0);

  if (mode.id == 0u) {
${MURMURATION_WDATA_WGSL}
  }

  if (mode.id == 1u) {
${GALAXY_WDATA_WGSL}
  }

  if (mode.id == 2u) {
${TORNADO_WDATA_WGSL}
  }

  if (mode.id == 3u) {
${WHALE_WDATA_WGSL}
  }

  if (mode.id == 4u) {
    wData = scanTargets[idx].w;
  }

  posOut[idx] = vec4<f32>(pos, wData);
  velOut[idx] = vec4<f32>(vel, 0.0);
}
`;