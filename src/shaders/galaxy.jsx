export const GALAXY_WGSL = `
    let u1=hash_u(idx); let u2=hash_u(idx+1u); let u3=hash_u(idx+2u);
    let u4=hash_u(idx+3u); let u5=hash_u(idx+4u);
    let radius   = min(pow(u1,2.0)*boundary*1.5, boundary*1.5);
    let armIndex = floor(u2*2.0);
    let armPhase = armIndex*3.14159265;
    let dWA      = t*1.5+(-4.2)*radius;
    let barBlend = smoothstep(0.6,1.0,radius);
    let eAng     = mix(t*0.25, dWA, barBlend);
    let majX=cos(eAng); let majZ=sin(eAng);
    let minX=-sin(eAng); let minZ=cos(eAng);
    let eM=mix(2.0,1.1,barBlend); let em=mix(0.25,0.82,barBlend);
    let bRnd    = hash_u(u32(radius*6.0)*13u+u32(armIndex+1.0)*7u);
    let armAsym = select(0.0,1.0,armIndex==1.0);
    let blobAO  = (bRnd-0.5)*(0.4+0.4*armAsym)*barBlend;
    let kId=idx/6u;
    let kA=(hash_u(kId*19u)-0.5)*1.2; let kR=(hash_u(kId*31u)-0.5)*0.12;
    let tA=(hash_u(idx+9u)-0.5)*0.10; let tR=(hash_u(idx+11u)-0.5)*0.05;
    let sV=u3; let isPri=sV<0.15; let isSec=sV>=0.15&&sV<0.50;
    var sAmp=0.70; if(isPri){sAmp=0.03;} else if(isSec){sAmp=0.14;}
    let sC=log(radius*2.0+1.0)/0.45*barBlend;
    let fAO=(u4-0.5)*sAmp+select(kA*0.4,0.0,isPri)+tA;
    let fRO=select(kR+tR*(1.0+0.7*armAsym),tR,isPri);
    let fAng=armPhase-sC+blobAO+fAO;
    let fRad=max(radius+fRO*barBlend,0.01);
    let cA=fAng-t*7.0/pow(fRad+0.5,0.6);
    let cx=cos(cA)*fRad; let cz=sin(cA)*fRad;
    let pM=cx*majX+cz*majZ; let pm=cx*minX+cz*minZ;
    let tgt=vec3<f32>(pM*eM*majX+pm*em*minX,
      (u5-0.5)*(0.05+exp(-radius*2.5)*1.4)*sin(t*1.2+u1*6.28),
      pM*eM*majZ+pm*em*minZ);
    let lF=select(select(0.08,0.25,isSec),1.0,isPri);
    pos=mix(pos,tgt,lF*tBlend); vel=vec3<f32>(0.0); accel=vec3<f32>(0.0);
`;

export const GALAXY_WDATA_WGSL = `
    let u1g=hash_u(idx); let u3g=hash_u(idx+2u);
    let rG=min(pow(u1g,2.0)*params.boundary*1.5,params.boundary*1.5);
    let sG=u3g; let pG=sG<0.15; let sG2=sG>=0.15&&sG<0.50;
    var sg=0.0;
    if(pG){sg=exp(-rG*0.35)*0.9;} else if(sG2){sg=exp(-rG*0.60)*0.5;} else{sg=exp(-rG*1.00)*0.18;}
    wData=clamp(exp(-rG*1.8)*1.7+sg,0.0,1.0);
`;
