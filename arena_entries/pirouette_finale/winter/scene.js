// "The Last Pirouette" on a frozen pond in a snowy park, on New Year's Eve. Z is up, as in MuJoCo.
// Everything moves as a function of the frame, so every render is the same.
import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { Reflector } from "three/addons/objects/Reflector.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

const W = 1920, H = 1080, POND = 3.3;
const V = (x, y, z) => new THREE.Vector3(x, y, z);
function random(seed) {
  return () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const rng = random(2027);
const between = (a, b) => a + (b - a) * rng();
const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

const [info, mesh, poses] = await Promise.all([
  fetch("data/scene.json").then((r) => r.json()),
  fetch("data/mesh.bin").then((r) => r.arrayBuffer()).then((b) => new Float32Array(b)),
  fetch("data/poses.bin").then((r) => r.arrayBuffer()).then((b) => new Float32Array(b)),
]);

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const renderer = new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true, powerPreference: "high-performance" });
renderer.setSize(W, H);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
document.body.append(renderer.domElement);
const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x16244a, 0.03);
const camera = new THREE.PerspectiveCamera(45, W / H, 0.03, 200);

// Sky: a night gradient, stars and a moon.
const sky = new THREE.Mesh(new THREE.SphereGeometry(90, 48, 32), new THREE.ShaderMaterial({
  side: THREE.BackSide, depthWrite: false, fog: false,
  vertexShader: "varying vec3 d; void main(){ d = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }",
  fragmentShader: `varying vec3 d; void main(){ float h = clamp(d.z, 0., 1.);
    vec3 c = mix(vec3(.075,.10,.23), vec3(.012,.022,.085), smoothstep(0., .35, h)); c = mix(c, vec3(.003,.006,.03), smoothstep(.35, 1., h));
    c += vec3(.16,.09,.07) * exp(-h * 16.); gl_FragColor = vec4(c, 1.); }`,
}));
scene.add(sky);
{
  const p = [], c = [];
  for (let i = 0; i < 2600; i++) {
    const a = between(0, 6.283), h = between(0.03, 1), r = Math.sqrt(1 - h * h), b = 0.25 + 1.3 * rng() ** 4;
    p.push(85 * r * Math.cos(a), 85 * r * Math.sin(a), 85 * h); c.push(b * 0.9, b * 0.95, b * 1.1);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(p, 3)); g.setAttribute("color", new THREE.Float32BufferAttribute(c, 3));
  scene.add(new THREE.Points(g, new THREE.PointsMaterial({ size: 2.2, sizeAttenuation: false, vertexColors: true, fog: false, transparent: true, depthWrite: false })));
  const moon = new THREE.Mesh(new THREE.SphereGeometry(2.1, 40, 24), new THREE.MeshBasicMaterial({ color: new THREE.Color(1.5, 1.45, 1.25), fog: false }));
  moon.position.set(-72, -34, 15); scene.add(moon);
}

// Light: moonlight, a warm key from the audience's side and the lamps.
scene.add(new THREE.HemisphereLight(0x6f8fd8, 0x39466e, 0.9));
const moonlight = new THREE.DirectionalLight(0x9db8ff, 0.9); moonlight.position.set(-6, -5, 7); scene.add(moonlight);
const key = new THREE.SpotLight(0xffe3bd, 135, 14, 0.42, 0.75, 1.9);
key.position.set(4.2, 2.6, 4.2); key.target.position.set(0, 0, 0); key.castShadow = true;
key.shadow.mapSize.set(4096, 4096); key.shadow.camera.near = 2; key.shadow.camera.far = 11; key.shadow.bias = -0.0002; key.shadow.normalBias = 0.004; key.shadow.radius = 5;
scene.add(key, key.target);
const rim = new THREE.SpotLight(0x86a8ff, 60, 14, 0.5, 0.8, 1.9); rim.position.set(-4, -3, 3.6); rim.target.position.set(0.2, 0, 0); scene.add(rim, rim.target);
const flash = new THREE.PointLight(0xffffff, 0, 60, 1.2); flash.position.set(-8, 0, 7); scene.add(flash);

// Snow: flat round the pond, drifts farther out.
const noise = (x, y) => Math.sin(x * 0.9 + 1.3) * Math.cos(y * 0.8 - 0.4) + 0.5 * Math.sin(x * 2.1 - y * 1.7) + 0.25 * Math.sin(x * 4.3 + y * 3.9 + 2);
function snowHeight(x, y) {
  const r = Math.hypot(x, y) + 0.12 * Math.sin(Math.atan2(y, x) * 7) + 0.07 * Math.sin(Math.atan2(y, x) * 13 + 1);
  return -0.05 + 0.13 * smooth(POND - 0.25, POND + 0.25, r) + (0.09 + 0.09 * noise(x, y)) * smooth(POND + 0.1, POND + 2.5, r) + 0.0022 * Math.max(0, r - 9) ** 2;
}
const snowMaterial = new THREE.MeshStandardMaterial({ color: 0xe9f0ff, roughness: 0.92 });
{
  const g = new THREE.PlaneGeometry(76, 76, 620, 620), p = g.attributes.position;
  for (let i = 0; i < p.count; i++) p.setZ(i, snowHeight(p.getX(i), p.getY(i)) + 0.006 * (rng() - 0.5));
  g.computeVertexNormals();
  const ground = new THREE.Mesh(g, snowMaterial); ground.receiveShadow = true; scene.add(ground);
}

// The ice: a blurred reflection under a frosted, scratched surface; its shadows are a layer of their own.
const ice = new Reflector(new THREE.CircleGeometry(POND + 0.35, 96), {
  textureWidth: W, textureHeight: H, clipBias: 0.001, multisample: 4,
  shader: {
    name: "Ice", uniforms: { color: { value: null }, tDiffuse: { value: null }, textureMatrix: { value: null } },
    vertexShader: "uniform mat4 textureMatrix; varying vec4 vUv; varying vec3 w; void main(){ vUv = textureMatrix * vec4(position, 1.); w = (modelMatrix * vec4(position, 1.)).xyz; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }",
    fragmentShader: `uniform sampler2D tDiffuse; varying vec4 vUv; varying vec3 w;
      float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
      float vnoise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.-2.*f); return mix(mix(hash(i), hash(i+vec2(1,0)), f.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y); }
      float fbm(vec2 p){ float a = .5, s = 0.; for (int i = 0; i < 5; i++){ s += a * vnoise(p); p = p * 2.03 + 7.1; a *= .5; } return s; }
      float scratch(vec2 p, float n){ float s = 0.; for (float i = 0.; i < 9.; i++){ vec2 c = 4. * (vec2(hash(vec2(i, n)), hash(vec2(n, i + 3.))) - .5); float r = 1.2 + 3. * hash(vec2(i + 5., n));
        float d = abs(length(p - c * 1.6) - r); s += smoothstep(.006, .0, d) * smoothstep(.35, .6, vnoise(p * 1.3 + i)); } return s; }
      void main(){ vec2 uv = vUv.xy / vUv.w; vec3 eye = normalize(cameraPosition - w); float far = length(cameraPosition - w);
        vec2 wob = (vec2(fbm(w.xy * 9.), fbm(w.xy * 9. + 31.)) - .5) * .012; vec3 r = vec3(0.); float n = 0.;
        float turn = 6.2832 * hash(gl_FragCoord.xy); for (int i = 0; i < 48; i++){ float k = float(i) + .5, a = k * 2.39996 + turn, q = sqrt(k / 48.); vec2 o = q * vec2(cos(a) * .0034, sin(a) * .0095); float s = 1. - .75 * q * q; r += s * min(texture2D(tDiffuse, uv + wob + o).rgb, vec3(3.)); n += s; } r /= n;
        float frost = smoothstep(.42, .72, fbm(w.xy * 1.6 + 3.)); float fres = mix(.30, .75, pow(1. - eye.z, 4.));
        vec3 base = mix(vec3(.030,.065,.13), vec3(.15,.21,.32), frost) + .05 * scratch(w.xy, 1.) + .035 * scratch(w.yx, 7.);
        float pool = exp(-dot(w.xy, w.xy) * .22); base *= .65 + 1.0 * pool * vec3(1.12, 1., .86);
        gl_FragColor = vec4(base + r * fres * (1. - .45 * frost), 1.);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  },
});
scene.add(ice);
const iceShadow = new THREE.Mesh(new THREE.CircleGeometry(POND + 0.35, 64), new THREE.ShadowMaterial({ opacity: 0.5, color: 0x030816 }));
iceShadow.position.z = 0.0015; iceShadow.receiveShadow = true; scene.add(iceShadow);

// Pines: cones of small branches, white where they face the sky.
function pine(height, radius, count, snow, seed) {
  const r = random(seed), parts = [], up = V(0, 0, 1);
  for (let i = 0; i < count; i++) {
    const h = 0.07 + 0.93 * (1 - Math.sqrt(1 - (i + r()) / count * 0.995)), tier = 1 - 0.28 * ((h * 9) % 1);
    const reach = radius * (1 - h) * tier * (0.85 + 0.3 * r()) + 0.03 * height, a = i * 2.39996 + r() * 0.5;
    const g = new THREE.ConeGeometry(0.030 * height * (1.15 - 0.5 * h), reach, 5, 1); // points along +y
    g.translate(0, reach / 2, 0); g.scale(1, 1, 0.45);
    g.rotateX(-0.28 - 0.25 * r()); g.rotateZ(a); g.translate(0, 0, h * height);
    const flat = g.toNonIndexed(); flat.computeVertexNormals(); g.dispose(); flat.deleteAttribute("uv");
    const n = flat.attributes.normal, c = new Float32Array(n.count * 3), shade = 0.6 + 0.6 * r();
    for (let k = 0; k < n.count; k++) {
      const s = smooth(0.35, 0.75, n.getZ(k)) * snow;
      c[3 * k] = (1 - s) * 0.018 * shade + s * 0.72; c[3 * k + 1] = (1 - s) * 0.085 * shade + s * 0.8; c[3 * k + 2] = (1 - s) * 0.045 * shade + s * 0.95;
    }
    flat.setAttribute("color", new THREE.BufferAttribute(c, 3)); parts.push(flat);
  }
  const trunk = new THREE.CylinderGeometry(0.02 * height, 0.035 * height, height * 0.2, 8).toNonIndexed(); trunk.rotateX(Math.PI / 2); trunk.translate(0, 0, height * 0.06); trunk.deleteAttribute("uv");
  trunk.setAttribute("color", new THREE.Float32BufferAttribute(Array(trunk.attributes.position.count).fill([0.05, 0.028, 0.016]).flat(), 3));
  return mergeGeometries([...parts, trunk]);
}
const leaves = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.9 });
{
  const kinds = [pine(1, 0.36, 520, 1, 1), pine(1, 0.3, 460, 1, 2), pine(1, 0.42, 560, 1, 3)], spots = kinds.map(() => []);
  for (let i = 0, tries = 0; i < 230 && tries < 9000; tries++) {
    const a = between(0.55, 5.73), r = between(6.2, 30), x = r * Math.cos(a), y = r * Math.sin(a);
    if (x > 1.5 || (Math.abs(y) < 2.3 && x > -9) || spots.flat().some((q) => Math.hypot(q[0] - x, q[1] - y) < 0.95)) continue;
    spots[i++ % 3].push([x, y, between(1.5, 2.9) * (1 + r * 0.025), between(0, 6.283)]);
  }
  kinds.forEach((g, k) => {
    const m = new THREE.InstancedMesh(g, leaves, spots[k].length), o = new THREE.Object3D();
    spots[k].forEach(([x, y, s, a], i) => { o.position.set(x, y, snowHeight(x, y) - 0.05); o.rotation.set(0, 0, a); o.scale.setScalar(s); o.updateMatrix(); m.setMatrixAt(i, o.matrix); });
    m.frustumCulled = false; scene.add(m);
  });
}

// Coloured bulbs, all in one instanced mesh: they twinkle by their index.
const bulbs = [];
const PALETTE = [[1, 0.16, 0.08], [1, 0.62, 0.16], [0.12, 0.85, 0.25], [0.2, 0.45, 1], [1, 0.25, 0.65]];
const addBulb = (p, size, color, power, twinkle) => bulbs.push({ p, size, color, power, twinkle, phase: rng() * 6.283, speed: between(1.2, 3) });

// The Christmas tree.
const TREE = V(-4.4, 0, 0.02), TREE_H = 2.2, TREE_R = 0.86;
{
  const tree = new THREE.Mesh(pine(TREE_H, TREE_R, 2600, 0.55, 9), leaves); tree.position.copy(TREE); scene.add(tree);
  const balls = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 20, 14), new THREE.MeshStandardMaterial({ roughness: 0.18, metalness: 0.75 }), 90), o = new THREE.Object3D();
  for (let i = 0; i < 90; i++) {
    const h = 0.1 + 0.82 * (1 - Math.sqrt(1 - (i + 0.5) / 90)), a = i * 2.39996 + 1, r = TREE_R * (1 - h) * 0.95 + 0.05;
    o.position.set(TREE.x + r * Math.cos(a), TREE.y + r * Math.sin(a), TREE.z + h * TREE_H - 0.05); o.scale.setScalar(between(0.032, 0.05)); o.updateMatrix(); balls.setMatrixAt(i, o.matrix);
    balls.setColorAt(i, new THREE.Color([0xc81420, 0xe0a020, 0xc81420, 0xd8dde8][i % 4]));
  }
  scene.add(balls);
  for (let i = 0; i < 420; i++) {
    const h = 0.05 + 0.92 * (i / 420), a = i * 0.21, r = TREE_R * (1 - h) * 1.02 + 0.045;
    addBulb(V(TREE.x + r * Math.cos(a), TREE.y + r * Math.sin(a), TREE.z + h * TREE_H - 0.02), 0.011, i % 3 ? [1, 0.6, 0.2] : PALETTE[(i / 3) % 5 | 0], 7, 0.65);
  }
  const shape = new THREE.Shape();
  for (let i = 0; i < 10; i++) { const r = i % 2 ? 0.07 : 0.17, a = Math.PI / 2 + i * Math.PI / 5; shape[i ? "lineTo" : "moveTo"](r * Math.cos(a), r * Math.sin(a)); }
  const star = new THREE.Mesh(new THREE.ExtrudeGeometry(shape, { depth: 0.03, bevelSize: 0.01, bevelThickness: 0.012 }), new THREE.MeshBasicMaterial({ color: new THREE.Color(5, 3.3, 1.1) }));
  star.rotation.set(Math.PI / 2, Math.PI / 2, 0, "ZXY"); star.rotation.set(Math.PI / 2, 0, 0); 
  const mount = new THREE.Group(); mount.add(star); mount.rotation.z = Math.PI / 2; mount.position.set(TREE.x, TREE.y, TREE.z + TREE_H + 0.12); scene.add(mount);
  const glow = new THREE.PointLight(0xffb45e, 7, 7, 1.7); glow.position.set(TREE.x + 1.3, 0, 1); scene.add(glow);
}

// Lamp posts round the pond, with strings of lights between them.
{
  const dark = new THREE.MeshStandardMaterial({ color: 0x14181f, roughness: 0.5, metalness: 0.6 }), tops = [];
  const cap = new THREE.SphereGeometry(0.1, 20, 10, 0, 6.284, 0, Math.PI / 2).rotateX(Math.PI / 2);
  for (const a of [1.35, 2.05, 2.62, -2.62, -2.05, -1.35]) {
    const r = POND + 0.75, x = r * Math.cos(a), y = r * Math.sin(a), z = snowHeight(x, y), g = new THREE.Group();
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.028, 1.45, 12).rotateX(Math.PI / 2), dark); post.position.z = 0.72;
    const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.06, 0.12, 12).rotateX(Math.PI / 2), dark); foot.position.z = 0.06;
    const lamp = new THREE.Mesh(new THREE.SphereGeometry(0.068, 24, 16), new THREE.MeshBasicMaterial({ color: new THREE.Color(4.2, 2.5, 1.05) })); lamp.position.z = 1.5;
    const hat = new THREE.Mesh(cap, dark); hat.scale.z = 0.45; hat.position.z = 1.55;
    const snow = new THREE.Mesh(cap, snowMaterial); snow.scale.set(0.97, 0.97, 0.5); snow.position.z = 1.572;
    g.add(post, foot, lamp, hat, snow); g.position.set(x, y, z); scene.add(g); tops.push(V(x, y, z + 1.42));
    const light = new THREE.PointLight(0xffa850, 3.4, 6, 1.8); light.position.set(x * 0.94, y * 0.94, z + 1.4); scene.add(light);
  }
  const wire = new THREE.LineBasicMaterial({ color: 0x0c0f16 });
  tops.slice(1).forEach((b, i) => {
    const a = tops[i], n = Math.round(a.distanceTo(b) / 0.13), sag = a.distanceTo(b) * 0.11, line = [];
    for (let k = 0; k <= n; k++) {
      const u = k / n, p = a.clone().lerp(b, u); p.z -= sag * 4 * u * (1 - u); line.push(p);
      if (k && k < n) addBulb(p.clone().add(V(0, 0, -0.022)), 0.015, PALETTE[k % 5], 5, 0.35);
    }
    scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(line), wire));
  });
}

// A snowman, presents and a bench.
const solid = (geometry, color, more = {}) => new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color, roughness: 0.7, ...more }));
{
  const man = new THREE.Group(), ball = (r, z) => { const m = new THREE.Mesh(new THREE.SphereGeometry(r, 40, 28), snowMaterial); m.position.z = z; man.add(m); };
  ball(0.27, 0.22); ball(0.19, 0.58); ball(0.135, 0.85);
  const at = (m, x, y, z) => { m.position.set(x, y, z); man.add(m); return m; };
  for (const y of [-0.05, 0.05]) at(solid(new THREE.SphereGeometry(0.017, 12, 10), 0x08090b), 0.122, y, 0.885);
  at(solid(new THREE.ConeGeometry(0.022, 0.15, 12).rotateZ(-Math.PI / 2), 0xf06a10), 0.2, 0, 0.85);
  for (const z of [0.5, 0.58, 0.66]) at(solid(new THREE.SphereGeometry(0.018, 12, 10), 0x08090b), 0.187 - 6 * (z - 0.58) ** 2, 0, z);
  at(solid(new THREE.TorusGeometry(0.128, 0.036, 14, 40), 0xb8101c), 0, 0, 0.735);
  at(solid(new THREE.BoxGeometry(0.03, 0.065, 0.2), 0xb8101c), 0.16, 0.07, 0.63).rotation.y = -0.15;
  at(solid(new THREE.CylinderGeometry(0.16, 0.16, 0.015, 32).rotateX(Math.PI / 2), 0x101218), 0, 0, 0.955);
  at(solid(new THREE.CylinderGeometry(0.095, 0.1, 0.16, 32).rotateX(Math.PI / 2), 0x101218), 0, 0, 1.035);
  at(solid(new THREE.CylinderGeometry(0.102, 0.103, 0.035, 32).rotateX(Math.PI / 2), 0xb8101c), 0, 0, 0.985);
  for (const s of [-1, 1]) { const arm = at(solid(new THREE.CylinderGeometry(0.008, 0.012, 0.34, 8), 0x3a2414), 0.03, s * 0.31, 0.68); arm.rotation.x = s * 0.5; }
  man.position.set(-3.1, 2.05, 0.06); man.rotation.z = -0.4; man.scale.setScalar(0.95); scene.add(man);
  const gifts = [[-3.55, -0.62, 0.3, 0xb0121e, 0xf0c050], [-3.4, -0.98, 0.21, 0x14603a, 0xe8e8f0], [-3.5, 0.62, 0.27, 0x1d3f9a, 0xf0c050], [-3.35, 0.95, 0.19, 0xe6e2da, 0xb0121e], [-3.85, -1.12, 0.26, 0xd8a028, 0xb0121e]];
  for (const [x, y, s, paper, ribbon] of gifts) {
    const g = new THREE.Group(), h = s * 0.85; const put = (m, z) => { m.position.z = z; g.add(m); return m; };
    put(solid(new THREE.BoxGeometry(s, s, h), paper, { roughness: 0.45 }), h / 2);
    put(solid(new THREE.BoxGeometry(s * 1.02, s * 0.16, h * 1.02), ribbon, { roughness: 0.3 }), h / 2); put(solid(new THREE.BoxGeometry(s * 0.16, s * 1.02, h * 1.02), ribbon, { roughness: 0.3 }), h / 2);
    for (const t of [-1, 1]) { const bow = put(solid(new THREE.TorusGeometry(s * 0.13, s * 0.035, 10, 24), ribbon, { roughness: 0.3 }), h + s * 0.09); bow.rotation.set(Math.PI / 2, t * 0.7, 0); bow.position.y = t * s * 0.12; }
    g.position.set(x, y, snowHeight(x, y) - 0.01); g.rotation.z = rng() * 1.2 - 0.6; scene.add(g);
  }
  const bench = new THREE.Group(), wood = 0x5a3820, add = (m, x, z) => { m.position.set(x, m.position.y, z); bench.add(m); };
  for (let i = 0; i < 3; i++) add(solid(new THREE.BoxGeometry(0.085, 0.95, 0.022), wood), 0.1 * i - 0.1, 0.27);
  for (let i = 0; i < 2; i++) add(solid(new THREE.BoxGeometry(0.02, 0.95, 0.08), wood), -0.18, 0.39 + 0.11 * i);
  for (const y of [-0.38, 0.38]) { const leg = solid(new THREE.BoxGeometry(0.3, 0.03, 0.27), 0x14181f); leg.position.y = y; add(leg, -0.02, 0.13); }
  const cover = new THREE.Mesh(new THREE.BoxGeometry(0.27, 0.93, 0.035), snowMaterial); add(cover, 0, 0.295);
  bench.position.set(-3.0, -2.25, 0.07); bench.rotation.z = 0.62; scene.add(bench);
}
const bulbMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 10, 8), new THREE.MeshBasicMaterial({ color: 0xffffff }), bulbs.length);
bulbs.forEach((b, i) => { bulbMesh.setMatrixAt(i, new THREE.Matrix4().makeScale(b.size, b.size, b.size).setPosition(b.p)); bulbMesh.setColorAt(i, new THREE.Color()); });
bulbMesh.frustumCulled = false; scene.add(bulbMesh);

// The ducks: one instanced mesh per body.
const duckMaterial = new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.42, metalness: 0.0, clearcoat: 0.25, clearcoatRoughness: 0.35 });
let offset = 0;
const parts = info.sizes.map((count) => {
  const buffer = new THREE.InterleavedBuffer(mesh.subarray(offset * 9, (offset + count) * 9), 9), g = new THREE.BufferGeometry(); offset += count;
  ["position", "normal", "color"].forEach((name, i) => g.setAttribute(name, new THREE.InterleavedBufferAttribute(buffer, 3, 3 * i)));
  const m = new THREE.InstancedMesh(g, duckMaterial, info.ducks); m.castShadow = m.receiveShadow = true; m.frustumCulled = false; scene.add(m); return m;
});

// Falling snow, in performance time: it slows down with the pirouette.
const sprite = (() => {
  const c = document.createElement("canvas"); c.width = c.height = 64; const x = c.getContext("2d"), g = x.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0, "rgba(255,255,255,1)"); g.addColorStop(0.35, "rgba(255,255,255,.75)"); g.addColorStop(1, "rgba(255,255,255,0)"); x.fillStyle = g; x.fillRect(0, 0, 64, 64); return new THREE.CanvasTexture(c);
})();
const FLAKES = 9000, flakes = Array.from({ length: FLAKES }, () => [between(-13, 3.2), between(-8, 8), between(0, 6), between(0.28, 0.6), between(0, 6.283), between(0.02, 0.09)]);
const flakeGeometry = new THREE.BufferGeometry(); flakeGeometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(FLAKES * 3), 3));
const snowfall = new THREE.Points(flakeGeometry, new THREE.PointsMaterial({ map: sprite, size: 0.032, transparent: true, opacity: 0.9, depthWrite: false, color: 0xdfe8ff }));
snowfall.frustumCulled = false; scene.add(snowfall);

// Fireworks behind the tree, once the ducks hold their pose.
const SPARKS = 300, TRAIL = 6, END = info.frames / info.fps;
const shells = [[-6.6, 5.2, 4.6, 1], [-6.0, -5.0, 5.2, 3], [-5.1, 1.9, 6.0, 0], [-4.4, -7.4, 4.2, 4], [-3.7, 6.9, 5.4, 2], [-3.2, -2.6, 6.0, 1], [-2.5, 3.6, 4.9, 3], [-1.9, -5.8, 5.6, 0], [-1.3, 7.8, 4.4, 4]]
  .map(([t, y, z, k]) => ({ at: END + t, c: V(-15, y, z), color: PALETTE[k], size: between(2.0, 2.9), dirs: Array.from({ length: SPARKS }, (_, i) => { const u = 1 - 2 * (i + 0.5) / SPARKS, a = i * 2.39996, r = Math.sqrt(1 - u * u); return V(r * Math.cos(a), r * Math.sin(a), u).multiplyScalar(between(0.82, 1.05)); }) }));
const sparkGeometry = new THREE.BufferGeometry(), sparkCount = shells.length * SPARKS * TRAIL;
for (const n of ["position", "color"]) sparkGeometry.setAttribute(n, new THREE.BufferAttribute(new Float32Array(sparkCount * 3), 3));
const sparks = new THREE.Points(sparkGeometry, new THREE.PointsMaterial({ map: sprite, size: 0.15, vertexColors: true, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, fog: false }));
sparks.frustumCulled = false; scene.add(sparks);
function burn(v) {
  const p = sparkGeometry.attributes.position.array, c = sparkGeometry.attributes.color.array; let i = 0, light = 0;
  for (const s of shells) for (let k = 0; k < SPARKS; k++) for (let j = 0; j < TRAIL; j++, i += 3) {
    const age = v - s.at, a = age - j * 0.045, alive = age > 0 && a > 0 && age < 2.6;
    const reach = s.size * (1 - Math.exp(-2.4 * a)), power = alive ? 6.0 * Math.exp(-1.5 * age) * (1 - j / TRAIL) * (1 - smooth(1.7, 2.6, age)) : 0, hot = Math.exp(-7 * Math.max(0, age));
    p[i] = s.c.x + s.dirs[k].x * reach; p[i + 1] = s.c.y + s.dirs[k].y * reach; p[i + 2] = alive ? s.c.z + s.dirs[k].z * reach - 0.32 * a * a : -50;
    for (let q = 0; q < 3; q++) c[i + q] = power * (s.color[q] * (1 - hot) + hot);
    if (!k && !j && age > 0) light += Math.exp(-3.5 * age);
  }
  sparkGeometry.attributes.position.needsUpdate = sparkGeometry.attributes.color.needsUpdate = true; flash.intensity = 26 * light;
}

const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.HalfFloatType, samples: 8 });
const composer = new EffectComposer(renderer, target);
composer.addPass(new RenderPass(scene, camera));
composer.addPass(new UnrealBloomPass(new THREE.Vector2(W, H), 0.42, 0.55, 1.0));
composer.addPass(new OutputPass());

const matrix = new THREE.Matrix4(), quaternion = new THREE.Quaternion(), one = V(1, 1, 1), color = new THREE.Color();
window.info = info;
window.draw = (frame) => {
  const t = info.times[frame] + Math.max(0, frame / info.fps - END + 4.5), v = frame / info.fps;
  parts.forEach((m, b) => {
    for (let k = 0; k < info.ducks; k++) {
      const i = 7 * ((frame * info.ducks + k) * parts.length + b);
      m.setMatrixAt(k, matrix.compose(V(poses[i], poses[i + 1], poses[i + 2]), quaternion.set(poses[i + 4], poses[i + 5], poses[i + 6], poses[i + 3]), one));
    }
    m.instanceMatrix.needsUpdate = true;
  });
  bulbs.forEach((b, i) => { const p = b.power * (1 - b.twinkle * (0.5 + 0.5 * Math.sin(b.phase + b.speed * v))); bulbMesh.setColorAt(i, color.setRGB(b.color[0] * p, b.color[1] * p, b.color[2] * p)); });
  bulbMesh.instanceColor.needsUpdate = true;
  const p = flakeGeometry.attributes.position.array;
  flakes.forEach(([x, y, z, fall, phase, sway], i) => { p[3 * i] = x + sway * Math.sin(phase + t * 0.9); p[3 * i + 1] = y + sway * Math.cos(phase * 1.7 + t * 0.7) + 0.05 * t; p[3 * i + 2] = (((z - fall * t) % 6) + 6) % 6; });
  flakeGeometry.attributes.position.needsUpdate = true;
  burn(v);
  const [x, y, z, distance, azimuth, elevation] = info.camera[frame], a = THREE.MathUtils.degToRad(azimuth), e = THREE.MathUtils.degToRad(elevation);
  camera.position.set(x - distance * Math.cos(e) * Math.cos(a), y - distance * Math.cos(e) * Math.sin(a), z - distance * Math.sin(e)); camera.lookAt(x, y, z); camera.updateMatrixWorld();
  composer.render();
};
// As a data URL: blobs pile up until Chromium runs out of room for them.
window.shoot = (frame, type = "image/jpeg") => {
  window.draw(frame);
  return renderer.domElement.toDataURL(type, 0.97).split(",")[1];
};
window.ready = true;
