export const TORNADO_WGSL = `
    // Invert the vertical axis for calculations:
    // Original ny goes 0->1 from bottom to top. 
    // Now, invertedY goes 0->1 from top to bottom.
    let invertedY = -pos.y;
    let ny = clamp((invertedY + boundary) / (2.0 * boundary), 0.0, 1.0);
    
    let down = 1.0 - ny; 
    let mB = smoothstep(0.2, 0.8, down);
    var tR = mix(boundary * 0.2, boundary * 0.5, mB);
    tR = mix(tR, boundary * 0.9, smoothstep(0.6, 1.0, down));
    tR = mix(tR, boundary * 0.99, smoothstep(0.9, 1.0, down));
    
    let wph = t * 1.4 + ny * 6.5;
    let axX = sin(wph) * mix(0.2, 1.2, down); 
    let axZ = cos(wph * 1.3) * mix(0.2, 1.2, down);
    let dA = vec3<f32>(pos.x - axX, 0.0, pos.z - axZ);
    let curR = max(length(dA), 0.01); 
    let nD = dA / curR;
    let tang = vec3<f32>(nD.z, 0.0, -nD.x);
    
    let radialAttraction = mix(55.0, 15.0, smoothstep(0.7, 1.0, down));
    accel += nD * (tR - curR) * radialAttraction + tang * mix(95.0, 30.0, ny) * mix(2.0, 1.0, ny);
    
    // Invert the vertical acceleration (subtract instead of add)
    let yForce = mix(25.0, 55.0, smoothstep(0.15, 0.85, ny) * (1.0 - smoothstep(0.7, 1.0, ny))) * clamp(1.0 - curR / (tR + 0.001), 0.0, 1.0);
    accel.y += yForce;
    
    pos.y = clamp(pos.y, -boundary, pos.y); // prevent going below boundary
    
    let dB = vec3<f32>(pos.x - axX, 0.0, pos.z - axZ);
    let cRB = max(length(dB), 0.01); 
    let nB = dB / cRB;
    let dRB = tR * (1.15 + hash_u(idx + 21u) * 0.5);
    let radialAttractionB = mix(40.0, 10.0, smoothstep(0.7, 1.0, down));
    accel += nB * (dRB - cRB) * radialAttractionB;
    
    let sp = length(vel); 
    let pku = clamp(1.0 - sp / 30.0, 0.0, 1.0); 
    let spn = 1.0 - pku;
    let ddB = 1.0 - clamp((invertedY + boundary) / (2.0 * boundary), 0.0, 1.0);
    accel += -nB * 70.0 * pku;
    
    // Invert the vertical acceleration
    accel.y += 45.0 * clamp(1.0 - cRB / (dRB + 0.01), 0.0, 1.0) * pku * ddB;
    
    let tgB = vec3<f32>(nB.z, 0.0, -nB.x);
    accel += tgB * 130.0 * (0.7 + 0.3 * hash_u(idx + 27u)) * spn;
    
    let nph = dot(pos, vec3<f32>(0.61, 0.0, -0.39)) * 3.1 + t * 4.2; 
    let nmg = sin(nph) * 8.0;
    accel += vec3<f32>(tgB.x * nmg * 0.3 * spn, 0.0, tgB.z * nmg * 0.3 * spn);
    // Invert vertical noise
    accel.y += sin(nph * 0.5) * 4.5 * pku;
    
    // Respawn at the bottom
    if (pos.y > boundary * 0.9) {
      let a = hash_u(idx * 31u) * 6.28318; 
      let rS = 6.0 + hash_u(idx + 5u) * 8.0;
      pos = vec3<f32>(cos(a) * rS, -boundary + hash_u(idx + 3u) * 0.4, sin(a) * rS); 
      vel = vec3<f32>(0.0);
    }
    accel *= tBlend;
`;

export const TORNADO_WDATA_WGSL = `
    // Invert the coloring mapping so it looks correct with the upside-down form
    wData = clamp((-pos.y + boundary) / (2.0 * boundary), 0.0, 1.0);
`;
