export const scanShaderFragment = `
// Mode 4: Scan
// Particles are attracted to their assigned scan position (stored in wData's xyz)
// with a stiff spring. A tiny noise perturbation keeps them visually alive.

fn mode_scan(idx: u32, pos: vec3<f32>, vel: vec3<f32>, params: Params) -> vec3<f32> {
  // Scan target position stored in binding @group(0) @binding(5)
  let scanPos = scanTargets[idx].xyz;
  let diff = scanPos - pos;
  let dist = length(diff);

  // Spring force toward target
  let spring = diff * 45.0;

  // Micro-drift: tiny sinusoidal noise to keep particles visually alive
  let t = params.time;
  let noise = vec3<f32>(
    sin(f32(idx) * 0.0013 + t * 1.1) * 0.004,
    cos(f32(idx) * 0.0017 + t * 0.9) * 0.004,
    sin(f32(idx) * 0.0011 + t * 1.3) * 0.004
  );

  let accel = spring + noise;
  let newVel = (vel + accel * params.dt) * 0.78;  // strong damping
  return newVel;
}
`;
