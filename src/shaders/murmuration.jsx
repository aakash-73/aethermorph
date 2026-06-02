export const MURMURATION_WGSL = `
    let flow = vec3<f32>(
      sin(pos.z * 0.6 + t * 0.8),
      sin(pos.x * 0.4 + t * 0.6) * 0.5,
      cos(pos.x * 0.6 + t * 0.8)
    );
    let swirl = vec3<f32>(
      sin(pos.y * 2.0 + t * 1.5),
      cos(pos.z * 2.0 + t * 1.2),
      sin(pos.x * 2.0 + t * 1.3)
    );
    accel += flow * 2.2 + swirl * 0.6 + safeNorm(flow - vel) * 1.5;
    let predator = vec3<f32>(sin(t*1.3)*3.5, sin(t*2.1)*1.5, cos(t*1.7)*3.5);
    let d = length(pos - predator);
    accel += safeNorm(pos - predator) * exp(-d*1.2) * sin(d*6.0-t*8.0) * 25.0;
    accel += -pos * 0.25;
    accel.y -= pos.y * 1.4;
    accel *= tBlend;
`;

export const MURMURATION_WDATA_WGSL = `
    wData = clamp(spd * 2.0, 0.0, 1.0);
`;
