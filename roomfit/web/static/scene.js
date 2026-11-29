// The room as an architect's scale model on drafting paper, rendered with three.js
// (WebGPU when the browser has it, WebGL 2 otherwise).
//
// Room coordinates are centimetres: x grows east, y grows north, z is height.
// In the scene, 1 unit = 1 cm, y is up, and the room is centred on the origin, so
// room (x, y, z) -> scene (x - W/2, z, D/2 - y). North is "into the screen".
import * as THREE from "three/webgpu";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSS2DRenderer, CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";

const C = {
  bg: 0xe6e2da, mat: 0xebe7df, matBase: "#ebe7df", matLine: "#dcd6cb", matMajor: "#cdc5b7",
  foam: 0xf3f1ec, foamEdge: 0xdcd7cc, floor: "#eadfcb",
  wood: 0xd8b88a, fabric: 0xcbc4b8, soft: 0xf6f4ef, metal: 0x3b3a36,
  tape: 0x2f86d6, measure: 0xe9b949, glass: 0x9ccbe6, door: 0x9a8f7d,
};
const PALETTES = {
  normal: { wood: C.wood, fabric: C.fabric, soft: C.soft, metal: C.metal },
  fixed: { wood: 0xb9b6ae, fabric: 0xb9b6ae, soft: 0xd2cfc8, metal: 0x8d8a83 },
  new: { wood: 0x2f86d6, fabric: 0x4f9be0, soft: 0xd9eaf8, metal: 0x1d5f9e },
  moved: { wood: 0xe9b949, fabric: 0xefc96c, soft: 0xfbf1d3, metal: 0x8a6a12 },
  suggested: { wood: 0x9cc6ec, fabric: 0xb7d6f2, soft: 0xe4f0fb, metal: 0x5f93c4 },
};
const BOOK_COLORS = [0xb85c4a, 0x4f7a8a, 0xd9a441, 0x6b8f5e, 0xf3f1ec, 0x8b6f9c];
const NEAR_CUT = 28;  // the walls between you and the room are cut this low, dollhouse style
const WALL_T = 10;
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

// ------------------------------------------------------------------ helpers

const ease = {
  outBack: (t) => { const c = 1.5; return 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2; },
  inOut: (t) => (t < .5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2),
  out: (t) => 1 - (1 - t) ** 3,
};

const matCache = new Map();
function mat(color, opts = {}) {
  const key = `${color}|${JSON.stringify(opts)}`;
  if (!matCache.has(key)) {
    matCache.set(key, new THREE.MeshStandardMaterial({ color, roughness: .82, metalness: 0, ...opts }));
  }
  return matCache.get(key);
}

function rbox(w, h, d, color, r = 2) {
  const rr = Math.max(0.2, Math.min(r, w / 2 - .1, h / 2 - .1, d / 2 - .1));
  const m = new THREE.Mesh(new RoundedBoxGeometry(Math.max(w, .5), Math.max(h, .5), Math.max(d, .5), 2, rr), mat(color));
  m.castShadow = true; m.receiveShadow = true;
  return m;
}
function box(w, h, d, color) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(Math.max(w, .5), Math.max(h, .5), Math.max(d, .5)), mat(color));
  m.castShadow = true; m.receiveShadow = true;
  return m;
}
function cyl(rTop, rBot, h, color, seg = 24) {
  const m = new THREE.Mesh(new THREE.CylinderGeometry(rTop, rBot, h, seg), mat(color));
  m.castShadow = true; m.receiveShadow = true;
  return m;
}
function at(mesh, x, y, z) { mesh.position.set(x, y, z); return mesh; }

function seeded(str) {
  let h = 2166136261;
  for (const ch of str) h = Math.imul(h ^ ch.charCodeAt(0), 16777619);
  return () => ((h = Math.imul(h ^ (h >>> 15), 2246822507) ^ Math.imul(h ^ (h >>> 13), 3266489909)) >>> 0) / 4294967296;
}

// ------------------------------------------------------------------ furniture
// Each builder works in local space: footprint centred on the origin, floor at y=0,
// `a` = width along the front, `d` = depth front-to-back, the front faces +z.

const BUILDERS = {
  bed(a, d, h, p) {
    const g = new THREE.Group();
    const base = h * .42, matt = Math.max(h * .3, 12);
    g.add(at(rbox(a, base, d, p.wood, 3), 0, base / 2, 0));
    g.add(at(rbox(a - 6, matt, d - 10, p.soft, 5), 0, base + matt / 2, 3));
    g.add(at(rbox(a, h + 45, 7, p.wood, 3), 0, (h + 45) / 2, -d / 2 + 3.5));
    const pw = Math.min(a * .4, 62);
    for (const sx of a > 120 ? [-1, 1] : [0]) {
      g.add(at(rbox(pw, 12, 34, p.soft, 5), sx * (a / 4.2), base + matt + 5, -d / 2 + 30));
    }
    g.add(at(rbox(a - 2, 7, d * .6, p.fabric, 3), 0, base + matt + 2, d / 2 - d * .3 - 2));
    return g;
  },
  sofa(a, d, h, p) {
    const g = new THREE.Group();
    const seat = h * .48, arm = Math.min(Math.max(a * .1, 14), 24);
    g.add(at(rbox(a, seat, d, p.fabric, 5), 0, seat / 2, 0));
    g.add(at(rbox(a, h, d * .28, p.fabric, 6), 0, h / 2, -d / 2 + d * .14));
    for (const sx of [-1, 1]) g.add(at(rbox(arm, h * .7, d, p.fabric, 5), sx * (a / 2 - arm / 2), h * .35, 0));
    const n = Math.max(1, Math.round((a - 2 * arm) / 70));
    const cw = (a - 2 * arm) / n;
    for (let i = 0; i < n; i++) {
      g.add(at(rbox(cw - 3, 10, d * .62, p.soft, 4), -a / 2 + arm + cw * (i + .5), seat + 5, d * .1));
    }
    return g;
  },
  chair(a, d, h, p) {
    const g = new THREE.Group();
    if (h > 100) {  // office chair
      g.add(at(cyl(a * .42, a * .42, 4, p.metal, 5), 0, 4, 0));
      g.add(at(cyl(2.5, 2.5, 40, p.metal), 0, 24, 0));
      g.add(at(rbox(a * .85, 9, d * .8, p.fabric, 4), 0, 48, 2));
      g.add(at(rbox(a * .78, h - 58, 7, p.fabric, 4), 0, 52 + (h - 58) / 2, -d / 2 + 8));
      return g;
    }
    return BUILDERS.sofa(a, d, h, p);
  },
  desk(a, d, h, p) {
    const g = new THREE.Group();
    g.add(at(rbox(a, 4, d, p.wood, 1.5), 0, h - 2, 0));
    const lx = a / 2 - 4, lz = d / 2 - 4;
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) g.add(at(box(4, h - 4, 4, p.metal), sx * lx, (h - 4) / 2, sz * lz));
    if (a > 90) {
      const pw = Math.min(a * .32, 45);
      g.add(at(rbox(pw, h - 8, d - 8, p.wood, 1.5), a / 2 - pw / 2 - 4, (h - 8) / 2, 0));
      for (let i = 0; i < 3; i++) g.add(at(box(pw - 6, (h - 14) / 3 - 3, 1, p.soft), a / 2 - pw / 2 - 4, 4 + (h - 14) / 3 * (i + .5), d / 2 - 3.6));
    }
    return g;
  },
  drawers(a, d, h, p, rows) {
    const g = new THREE.Group();
    g.add(at(rbox(a, h - 6, d, p.wood, 2), 0, 6 + (h - 6) / 2, 0));
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) g.add(at(box(4, 6, 4, p.metal), sx * (a / 2 - 5), 3, sz * (d / 2 - 5)));
    const cols = a > 110 ? 2 : 1;
    const n = rows || Math.max(2, Math.min(6, Math.round((h - 10) / 24)));
    const rh = (h - 12) / n, cw = (a - 6) / cols;
    for (let c = 0; c < cols; c++) for (let r = 0; r < n; r++) {
      const x = -a / 2 + 3 + cw * (c + .5), y = 9 + rh * (r + .5);
      g.add(at(rbox(cw - 3, rh - 3, 1.6, p.soft, .6), x, y, d / 2 + .6));
      g.add(at(box(Math.min(cw * .3, 14), 1.6, 1.6, p.metal), x, y, d / 2 + 2));
    }
    return g;
  },
  wardrobe(a, d, h, p) {
    const g = new THREE.Group();
    g.add(at(rbox(a, h, d, p.wood, 2), 0, h / 2, 0));
    const n = a > 140 ? 3 : 2, dw = (a - 4) / n;
    for (let i = 0; i < n; i++) {
      const x = -a / 2 + 2 + dw * (i + .5);
      g.add(at(rbox(dw - 2, h - 8, 1.6, p.soft, .6), x, h / 2, d / 2 + .6));
      g.add(at(box(1.6, 24, 1.6, p.metal), x + (i % 2 ? -1 : 1) * (dw / 2 - 6), h * .55, d / 2 + 2));
    }
    return g;
  },
  bookshelf(a, d, h, p, name = "") {
    const g = new THREE.Group();
    const t = 2.2;
    for (const sx of [-1, 1]) g.add(at(box(t, h, d, p.wood), sx * (a / 2 - t / 2), h / 2, 0));
    g.add(at(box(a, t, d, p.wood), 0, h - t / 2, 0));
    g.add(at(box(a, t, d, p.wood), 0, t / 2 + 4, 0));
    g.add(at(box(a, h, 1, p.wood), 0, h / 2, -d / 2 + .5));
    const n = Math.max(1, Math.round(h / 36));
    const sh = (h - 6) / n;
    const rnd = seeded(name || "shelf");
    for (let i = 0; i < n; i++) {
      const y = 6 + sh * i;
      if (i > 0) g.add(at(box(a - 2 * t, t, d - 1, p.wood), 0, y, .5));
      let x = -a / 2 + t + 1;
      while (x < a / 2 - t - 6 && rnd() > .08) {
        const bw = 2.5 + rnd() * 3, bh = Math.min(sh - 6, 16 + rnd() * 12);
        if (rnd() > .82) { x += 6; continue; }
        g.add(at(box(bw, bh, d * .72, BOOK_COLORS[Math.floor(rnd() * BOOK_COLORS.length)]), x + bw / 2, y + t / 2 + bh / 2, 0));
        x += bw + .4;
      }
    }
    return g;
  },
  radiator(a, d, h, p) {
    const g = new THREE.Group();
    const n = Math.max(3, Math.round(a / 6));
    for (let i = 0; i < n; i++) g.add(at(rbox(a / n - 1, h, d, p.soft, 1), -a / 2 + (a / n) * (i + .5), h / 2 + 6, 0));
    return g;
  },
  plant(a, d, h, p) {
    const g = new THREE.Group();
    const r = Math.min(a, d) / 2;
    g.add(at(cyl(r * .75, r * .6, h * .3, 0xc77b53), 0, h * .15, 0));
    const leaf = new THREE.Mesh(new THREE.IcosahedronGeometry(r * 1.05, 1), mat(0x5f8f5a, { flatShading: true }));
    leaf.castShadow = true;
    g.add(at(leaf, 0, h * .3 + r * .9, 0));
    return g;
  },
  lamp(a, d, h, p) {
    const g = new THREE.Group();
    g.add(at(cyl(a * .35, a * .4, 3, p.metal), 0, 1.5, 0));
    g.add(at(cyl(1.2, 1.2, h - 25, p.metal), 0, (h - 25) / 2, 0));
    g.add(at(cyl(a * .3, a * .5, 25, p.soft), 0, h - 12.5, 0));
    return g;
  },
  basket(a, d, h, p) {
    const g = new THREE.Group();
    g.add(at(cyl(Math.min(a, d) / 2, Math.min(a, d) / 2.3, h, p.fabric, 20), 0, h / 2, 0));
    return g;
  },
  tv(a, d, h, p, obj) {
    // A flat panel. Standing on furniture it gets feet; mounted, it sits flat to the wall.
    const g = new THREE.Group();
    const standing = Boolean(obj.support);
    const ph = standing ? h - 8 : h * .93;
    const y0 = standing ? 8 : 0;
    const zBack = standing ? 0 : -d / 2 + 2.2;
    const bezel = p === PALETTES.new ? C.tape : 0x26272a;
    g.add(at(rbox(a, ph, 3.4, bezel, 1), 0, y0 + ph / 2, zBack));
    g.add(at(box(a - 3, ph - 3, .5, 0x111820), 0, y0 + ph / 2, zBack + 1.8));
    if (standing) {
      for (const sx of [-1, 1]) g.add(at(box(4, 8, Math.max(d * .8, 12), 0x26272a), sx * a * .36, 4, 0));
    }
    return g;
  },
  mirror(a, d, h, p) {
    const g = new THREE.Group();
    g.add(at(rbox(a, h, 2.5, p.wood, 1), 0, h / 2, -d / 2 + 1.3));
    g.add(at(box(a - 6, h - 6, .5, 0xc9d6de), 0, h / 2, -d / 2 + 2.8));
    return g;
  },
  frame(a, d, h, p) {
    const g = new THREE.Group();
    g.add(at(rbox(a, h, 2.5, p.metal, .8), 0, h / 2, -d / 2 + 1.3));
    g.add(at(box(a - 8, h - 8, .5, p.soft), 0, h / 2, -d / 2 + 2.8));
    return g;
  },
  ottoman(a, d, h, p) {
    const g = new THREE.Group();
    if (Math.abs(a - d) < Math.min(a, d) * .2) {
      const r = Math.min(a, d) / 2;
      g.add(at(cyl(r, r * .96, h - 4, p.fabric, 32), 0, (h - 4) / 2, 0));
      g.add(at(cyl(r * .97, r * .97, 4, p.soft, 32), 0, h - 2, 0));
    } else {
      g.add(at(rbox(a, h - 4, d, p.fabric, 5), 0, (h - 4) / 2, 0));
      g.add(at(rbox(a - 2, 4, d - 2, p.soft, 2), 0, h - 2, 0));
    }
    return g;
  },
  rug(a, d, h, p) {
    // Flat on the floor with a border; furniture stands on it, so it throws no shadow.
    const g = new THREE.Group();
    const t = Math.min(Math.max(h, .8), 2.5);
    const base = box(a, t, d, p.fabric), field = box(Math.max(a - 10, 1), .4, Math.max(d - 10, 1), p.soft);
    base.castShadow = field.castShadow = false;
    g.add(at(base, 0, t / 2, 0), at(field, 0, t + .2, 0));
    return g;
  },
  vase(a, d, h, p, obj) {
    const g = new THREE.Group();
    const r = Math.min(a, d) / 2;
    const flowers = /flower|rose|bouquet|arrangement|stem|hydrangea|tulip|peony|floral|bloom/i.test(obj.name || "");
    const vh = flowers ? h * .5 : h;
    g.add(at(cyl(r * .55, r * .75, vh, p.soft, 20), 0, vh / 2, 0));
    if (flowers) {
      const head = new THREE.Mesh(new THREE.IcosahedronGeometry(Math.max(r * 1.3, h * .22), 1),
        mat(p === PALETTES.new ? 0x8fbbe8 : 0xe58fa0, { flatShading: true }));
      head.castShadow = true;
      g.add(at(head, 0, vh + h * .25, 0));
    }
    return g;
  },
  structure(a, d, h) {
    // Part of the building (alcove walls, partitions, pillars): foam board like the walls.
    const g = new THREE.Group();
    g.add(at(box(a, h, d, C.foam), 0, h / 2, 0));
    return g;
  },
  generic(a, d, h, p) {
    const g = new THREE.Group();
    g.add(at(rbox(a, h, d, p.fabric, 3), 0, h / 2, 0));
    return g;
  },
};

const CATEGORY = {
  bed: "bed", sofa: "sofa", couch: "sofa", loveseat: "sofa", chair: "chair", armchair: "chair", stool: "chair",
  desk: "desk", table: "desk", dining_table: "desk", coffee_table: "desk", vanity: "desk", side_table: "desk",
  dresser: "drawers", chest: "drawers", cabinet: "drawers", nightstand: "nightstand", tv_stand: "drawers",
  media_console: "drawers", sideboard: "drawers", wardrobe: "wardrobe", closet: "wardrobe", armoire: "wardrobe",
  bookshelf: "bookshelf", shelf: "bookshelf", bookcase: "bookshelf", radiator: "radiator", plant: "plant",
  lamp: "lamp", floor_lamp: "lamp", basket: "basket", bin: "basket", laundry_basket: "basket", hamper: "basket",
  tv: "tv", television: "tv", mirror: "mirror", wall_art: "frame", painting: "frame", clock: "frame",
  wall_shelf: "frame", floating_shelf: "frame", structure: "structure", built_in: "structure", column: "structure",
  ottoman: "ottoman", pouf: "ottoman", whiteboard: "frame", booth: "sofa", bench: "ottoman",
  rug: "rug", mat: "rug", carpet: "rug", vase: "vase", candle: "vase", bowl: "vase", table_lamp: "lamp",
  planter: "plant", monitor: "tv",
};

function buildPiece(obj, palette) {
  // Turn the room footprint (w along x, d along y) into a model whose front faces `facing`.
  const sideways = obj.facing === "east" || obj.facing === "west";
  const a = sideways ? obj.d : obj.w, d = sideways ? obj.w : obj.d;
  const kind = CATEGORY[obj.category] || "generic";
  let g;
  if (kind === "nightstand") g = BUILDERS.drawers(a, d, obj.h, palette, 2);
  else if (kind === "drawers") g = BUILDERS.drawers(a, d, obj.h, palette);
  else if (kind === "bookshelf") g = BUILDERS.bookshelf(a, d, obj.h, palette, obj.name);
  else g = BUILDERS[kind](a, d, obj.h, palette, obj);
  g.rotation.y = { south: 0, north: Math.PI, east: Math.PI / 2, west: -Math.PI / 2 }[obj.facing] ?? 0;
  const outer = new THREE.Group();
  outer.add(g);
  return outer;
}

// ------------------------------------------------------------------ textures

function matTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 512;  // one tile = 100 cm
  const x = c.getContext("2d");
  x.fillStyle = C.matBase; x.fillRect(0, 0, 512, 512);
  x.strokeStyle = C.matLine; x.lineWidth = 1;
  for (let i = 0; i <= 10; i++) {
    const p = i * 51.2;
    x.beginPath(); x.moveTo(p, 0); x.lineTo(p, 512); x.stroke();
    x.beginPath(); x.moveTo(0, p); x.lineTo(512, p); x.stroke();
  }
  x.strokeStyle = C.matMajor; x.lineWidth = 1.6;
  for (const p of [0, 256, 512]) {
    x.beginPath(); x.moveTo(p, 0); x.lineTo(p, 512); x.stroke();
    x.beginPath(); x.moveTo(0, p); x.lineTo(512, p); x.stroke();
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

function floorTexture() {
  const c = document.createElement("canvas");
  c.width = 512; c.height = 512;  // one tile = 200 cm of birch planks
  const x = c.getContext("2d");
  x.fillStyle = C.floor; x.fillRect(0, 0, 512, 512);
  const rnd = seeded("planks");
  const plank = 512 / 11;
  for (let i = 0; i < 11; i++) {
    let y = -rnd() * 300;
    while (y < 512) {
      const len = 160 + rnd() * 260;
      const shade = 225 + Math.floor(rnd() * 16);
      x.fillStyle = `rgb(${shade + 9}, ${shade - 4}, ${shade - 26})`;
      x.fillRect(i * plank + 1, y + 1, plank - 2, len - 2);
      y += len;
    }
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

// ------------------------------------------------------------------ the scene

export class Maquette {
  constructor(stage, labelLayer, tip) {
    this.stage = stage;
    this.labelLayer = labelLayer;
    this.tip = tip;
    this.tweens = [];
    this.pieces = new Map();  // object id -> { group, obj, label }
    this.proposalNodes = [];
    this.view = "model";
    this.insets = { left: 0, right: 0, top: 0, bottom: 0 };  // px covered by floating UI
  }

  async init() {
    this.renderer = new THREE.WebGPURenderer({ antialias: true });
    await this.renderer.init();
    this.engine = this.renderer.backend?.isWebGPUBackend ? "WebGPU" : "WebGL 2";
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.stage.appendChild(this.renderer.domElement);

    this.labels = new CSS2DRenderer({ element: this.labelLayer });

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(C.bg);
    this.scene.fog = new THREE.Fog(C.bg, 2800, 5600);  // only softens the far edge of the paper

    this.camera = new THREE.PerspectiveCamera(36, 1, 5, 8000);
    this.camera.position.set(500, 700, 900);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = .08;
    this.controls.maxPolarAngle = Math.PI / 2.15;
    this.controls.minDistance = 150;
    this.controls.maxDistance = 2600;

    this.scene.add(new THREE.HemisphereLight(0xfff6e8, 0xb8b0a2, 1.25));
    const sun = new THREE.DirectionalLight(0xfff0dc, 2.6);
    sun.position.set(-420, 900, 520);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.bias = -0.0008;
    sun.shadow.normalBias = 1.5;
    Object.assign(sun.shadow.camera, { left: -500, right: 500, top: 500, bottom: -500, near: 100, far: 2400 });
    this.scene.add(sun);
    this.sun = sun;
    const fill = new THREE.DirectionalLight(0xcfe3ff, .55);
    fill.position.set(600, 400, -300);
    this.scene.add(fill);

    const matTex = matTexture();
    matTex.repeat.set(60, 60);
    const cutMat = new THREE.Mesh(new THREE.PlaneGeometry(6000, 6000), new THREE.MeshStandardMaterial({ map: matTex, roughness: .95 }));
    cutMat.rotation.x = -Math.PI / 2;
    cutMat.position.y = -4;
    cutMat.receiveShadow = true;
    this.scene.add(cutMat);

    this.room = new THREE.Group();
    this.scene.add(this.room);

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2(9, 9);
    this.renderer.domElement.addEventListener("pointermove", (e) => this._hover(e));
    this.renderer.domElement.addEventListener("pointerleave", () => this._hideTip());
    // Capture phase, so a drag on a piece wins over the camera controls.
    this.renderer.domElement.addEventListener("pointerdown", (e) => this._editDown(e), { capture: true });
    addEventListener("pointermove", (e) => this._editMove(e));
    addEventListener("pointerup", () => this._editUp());

    this.ready = true;
    new ResizeObserver(() => this._resize()).observe(this.stage);
    this._resize();
    this.renderer.setAnimationLoop((t) => this._tick(t));
    return this.engine;
  }

  _resize() {
    const w = this.stage.clientWidth || innerWidth, h = this.stage.clientHeight || innerHeight;
    this.size = { w, h };
    this.renderer.setSize(w, h);
    this.labels.setSize(w, h);
    this.camera.aspect = w / h;
    // Shift the picture so the room centres in the part of the screen the panels leave free.
    const i = this.insets;
    this.camera.setViewOffset(w, h, (i.right - i.left) / 2, (i.bottom - i.top) / 2, w, h);
    this.camera.updateProjectionMatrix();
  }

  setInsets(insets) {
    this.insets = { left: 0, right: 0, top: 0, bottom: 0, ...insets };
    if (!this.ready) return;  // init() applies the insets once it has finished
    this._resize();
    if (this.W) this.setView(this.view, { instant: true });
  }

  _fitDistance(extX, extZ) {
    // Camera distance that fits extX x extZ (cm, on screen) into the visible region.
    const { w, h } = this.size, i = this.insets;
    const visW = Math.max(w - i.left - i.right, 200), visH = Math.max(h - i.top - i.bottom, 200);
    const tanV = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    const byH = (extZ / 2) / tanV * (h / visH);
    const byW = (extX / 2) / (tanV * (w / h)) * (w / visW);
    return Math.max(byH, byW);
  }

  _tick(now) {
    this.tweens = this.tweens.filter((tw) => {
      if (tw.start === undefined) tw.start = now + (tw.delay || 0);
      const t = Math.min(Math.max((now - tw.start) / tw.dur, 0), 1);
      if (now >= tw.start) tw.step((tw.ease || ease.inOut)(t));
      if (t >= 1 && now >= tw.start) { tw.done?.(); return false; }
      return true;
    });
    if (this.autoSpin && !this.tweens.length) {
      this.controls.autoRotate = true;
      this.controls.autoRotateSpeed = .35;
    }
    this.controls.update();
    this._cutaway();
    this.renderer.render(this.scene, this.camera);
    this.labels.render(this.scene, this.camera);
  }

  _cutaway() {
    if (!this.shell || !this.W) return;
    const c = this.camera.position, W = this.W, D = this.D;
    const near = { south: c.z > D / 2, north: c.z < -D / 2, east: c.x > W / 2, west: c.x < -W / 2 };
    if (this.view === "plan") for (const k in near) near[k] = false;
    const key = JSON.stringify(near);
    if (key === this.nearKey) return;
    this.nearKey = key;
    this.shell.traverse((m) => {
      const u = m.userData;
      if (!u.wall) return;
      const h = u.z1 - u.z0;
      if (!near[u.wall]) {
        m.visible = true;
        m.scale.y = 1;
        m.position.y = (u.z0 + u.z1) / 2;
        return;
      }
      const keep = Math.min(Math.max(NEAR_CUT - u.z0, 0), h);
      m.visible = keep > .5 && !u.glass;
      m.scale.y = Math.max(keep / h, .001);
      m.position.y = u.z0 + keep / 2;
    });
    for (const p of this.pieces?.values() || []) {
      const u = p.group.userData;
      if (!u.cutWith) continue;
      const cut = u.cutWith.some((w) => near[w]);
      p.group.scale.y = cut ? Math.min(1, NEAR_CUT / u.fullH) : 1;
    }
  }

  tween(dur, step, opts = {}) {
    if (reduceMotion) { step(1); opts.done?.(); return; }
    this.tweens.push({ dur, step, ...opts });
  }

  // ---- coordinates
  P(x, y, z = 0) { return new THREE.Vector3(x - this.W / 2, z, this.D / 2 - y); }

  // ---- build the room
  setRoom(room, { intro = false, spin = false } = {}) {
    this.clearProposal(true);
    this.scene.remove(this.room);
    this._disposeLabels(this.room);
    this.room = new THREE.Group();
    this.scene.add(this.room);
    this.pieces.clear();
    this.data = room;
    this.W = room.width; this.D = room.depth;
    this.wallH = Math.min(room.height, 320);  // true ceiling height, so furniture reads at its real scale
    this.nearKey = "";
    this.autoSpin = spin;
    this.controls.autoRotate = false;

    this.shell = new THREE.Group();
    this.room.add(this.shell);
    this._buildShell(room);
    this._buildDims(room);
    room.objects.forEach((o, i) => {
      const piece = this._addPiece(o, o.movable ? PALETTES.normal : PALETTES.fixed);
      if (intro && !reduceMotion) {
        const g = piece.group, y0 = g.position.y;
        g.position.y = y0 + 260;
        g.visible = false;
        this.tween(650, (t) => { g.visible = true; g.position.y = y0 + 260 * (1 - t); }, { delay: 250 + i * 110, ease: ease.outBack });
      }
    });

    const span = Math.max(this.W, this.D);
    const s = Math.max(this.sun.shadow.camera.right, span * .9);
    Object.assign(this.sun.shadow.camera, { left: -s, right: s, top: s, bottom: -s });
    this.sun.shadow.camera.updateProjectionMatrix();
    this.setView(this.view, { instant: !intro });
  }

  _buildShell(room) {
    const W = this.W, D = this.D, T = WALL_T, H = this.wallH;
    // Foam-board base slab and the birch floor
    const slab = box(W + 2 * T + 30, 6, D + 2 * T + 30, C.foam);
    slab.position.set(0, -3, 0);
    this.shell.add(slab);
    const ft = floorTexture();
    ft.repeat.set(W / 200, D / 200);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(W, D), new THREE.MeshStandardMaterial({ map: ft, roughness: .8 }));
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = .2;
    floor.receiveShadow = true;
    this.shell.add(floor);

    // Walls, cut down to model height, with real gaps for doors and windows
    const walls = {
      south: { len: W, at: (u0, u1, z0, z1) => this._wallBox(u0, u1, -T, 0, z0, z1, "x") },
      north: { len: W, at: (u0, u1, z0, z1) => this._wallBox(u0, u1, D, D + T, z0, z1, "x") },
      west: { len: D, at: (u0, u1, z0, z1) => this._wallBox(-T, 0, u0, u1, z0, z1, "y") },
      east: { len: D, at: (u0, u1, z0, z1) => this._wallBox(W, W + T, u0, u1, z0, z1, "y") },
    };
    for (const [name, wall] of Object.entries(walls)) {
      const H = this.wallH;
      this._wallName = name;
      const ops = (room.openings || []).filter((o) => o.wall === name).sort((a, b) => a.offset - b.offset);
      const ext = name === "south" || name === "north" ? T : 0;  // these two walls cover the corners
      let u = -ext;
      for (const op of ops) {
        if (op.offset > u) wall.at(u, op.offset, 0, H);
        if (op.kind === "window") {
          const sill = Math.min(op.sill || 0, H - 20);
          if (sill > 0) wall.at(op.offset, op.offset + op.width, 0, sill);
          const top = Math.min((op.sill || 0) + (op.height || 120), H);
          const glass = wall.at(op.offset, op.offset + op.width, sill, top);
          glass.material = mat(C.glass, { transparent: true, opacity: .45, roughness: .1 });
          glass.castShadow = false;
          glass.userData.glass = true;
          glass.scale.set(name === "south" || name === "north" ? 1 : .3, 1, name === "south" || name === "north" ? .3 : 1);
          if (top < H - 1) wall.at(op.offset, op.offset + op.width, top, H);
        } else {
          if (op.kind === "door" && op.swing !== 0) this._doorArc(name, op);
          const doorTop = Math.min(op.height || 205, H);
          if (doorTop < H - 1) wall.at(op.offset, op.offset + op.width, doorTop, H);
        }
        u = Math.max(u, op.offset + op.width);
      }
      if (u < wall.len + ext) wall.at(u, wall.len + ext, 0, H);
    }
  }

  _wallBox(x0, x1, y0, y1, z0, z1) {
    const m = box(x1 - x0, z1 - z0, y1 - y0, C.foam);
    m.castShadow = false;  // full-height walls would otherwise throw the whole room into shade
    m.userData.wall = this._wallName;
    m.userData.z0 = z0;
    m.userData.z1 = z1;
    m.position.copy(this.P((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2));
    this.shell.add(m);
    return m;
  }

  _doorArc(wall, op) {
    const r = op.width, pts = [];
    const hinge = { south: [op.offset, 0], north: [op.offset, this.D], west: [0, op.offset], east: [this.W, op.offset] }[wall];
    const inward = { south: [0, 1], north: [0, -1], west: [1, 0], east: [-1, 0] }[wall];
    const along = wall === "south" || wall === "north" ? [1, 0] : [0, 1];
    for (let i = 0; i <= 32; i++) {
      const a = (i / 32) * Math.PI / 2;
      const x = hinge[0] + along[0] * r * Math.cos(a) + inward[0] * r * Math.sin(a);
      const y = hinge[1] + along[1] * r * Math.cos(a) + inward[1] * r * Math.sin(a);
      pts.push(this.P(x, y, .8));
    }
    pts.push(this.P(hinge[0], hinge[1], .8));
    pts.push(this.P(hinge[0] + inward[0] * r, hinge[1] + inward[1] * r, .8));
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: C.door }));
    this.shell.add(line);
  }

  _buildDims(room) {
    // Architect-style dimension lines along the south and east walls
    const off = WALL_T + 38;
    const lines = [
      { a: [0, -off], b: [this.W, -off], tick: [0, 1], label: `${Math.round(this.W)}` },
      { a: [this.W + off, 0], b: [this.W + off, this.D], tick: [1, 0], label: `${Math.round(this.D)}` },
    ];
    const lm = new THREE.LineBasicMaterial({ color: 0x4a554f, transparent: true, opacity: .85 });
    for (const l of lines) {
      const pts = [this.P(...l.a, 1), this.P(...l.b, 1)];
      for (const e of [l.a, l.b]) {
        pts.push(this.P(e[0] - l.tick[0] * 10, e[1] - l.tick[1] * 10, 1), this.P(e[0] + l.tick[0] * 10, e[1] + l.tick[1] * 10, 1));
      }
      const seg = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), lm);
      this.room.add(seg);
      const el = document.createElement("div");
      el.className = "dim3d";
      el.textContent = `${l.label} cm`;
      const label = new CSS2DObject(el);
      label.position.copy(this.P((l.a[0] + l.b[0]) / 2, (l.a[1] + l.b[1]) / 2, 2));
      this.room.add(label);
    }
  }

  _addPiece(o, palette, cls = "") {
    const g = buildPiece(o, palette);
    g.position.copy(this.P(o.x + o.w / 2, o.y + o.d / 2, o.z || 0));
    g.traverse((c) => { c.userData.objId = o.id; });
    // Wall-mounted pieces would throw shadows over the cut-down walls onto the table.
    if ((o.z || 0) > 0 && !o.support) g.traverse((c) => { c.castShadow = false; });
    if (o.category === "structure") {
      // Alcove walls and partitions joined to a wall get cut down with it, dollhouse style.
      const t = 3, walls = [];
      if (o.y <= t) walls.push("south");
      if (o.y + o.d >= this.D - t) walls.push("north");
      if (o.x <= t) walls.push("west");
      if (o.x + o.w >= this.W - t) walls.push("east");
      g.traverse((c) => { c.castShadow = false; });  // a full-height wall's shadow would cross the whole floor
      g.userData.cutWith = walls;
      g.userData.fullH = o.h;
      this.nearKey = null;  // re-run the cutaway for the new piece
    }
    this.room.add(g);
    const el = document.createElement("div");
    el.className = `obj3d ${cls}`;
    el.textContent = o.name;
    const label = new CSS2DObject(el);
    label.position.set(0, Math.max(o.h, 20) + 26, 0);
    g.add(label);
    const piece = { group: g, obj: o, label: el };
    this.pieces.set(o.id, piece);
    this._syncLabels();
    return piece;
  }

  _syncLabels() {
    for (const p of this.pieces.values()) {
      const always = p.label.classList.contains("is-new") || p.label.classList.contains("is-moved");
      p.label.classList.toggle("show", always || this.view === "plan");
    }
  }

  // ---- camera
  setView(view, { instant = false } = {}) {
    this.view = view;
    this._syncLabels();
    if (!this.W) return;
    const span = Math.max(this.W, this.D);
    const target = new THREE.Vector3(0, view === "plan" ? 0 : 20, 0);
    const margin = 2 * (WALL_T + 70);
    let pos;
    if (view === "plan") {
      pos = new THREE.Vector3(0, this._fitDistance(this.W + margin, this.D + margin), 1);
    } else {
      // A three-quarter view from the south-east, far enough back to see the whole room.
      const dir = new THREE.Vector3(.42, 1.0, 1.25).normalize();
      pos = dir.multiplyScalar(this._fitDistance(span * 1.8, span * 1.6));
    }
    this.controls.maxPolarAngle = view === "plan" ? .05 : Math.PI / 2.15;
    this.controls.enableRotate = view !== "plan";
    this.flyTo(pos, target, instant ? 0 : 900);
  }

  flyTo(pos, target, dur = 900) {
    this.controls.autoRotate = false;
    const p0 = this.camera.position.clone(), t0 = this.controls.target.clone();
    if (!dur) { this.camera.position.copy(pos); this.controls.target.copy(target); return; }
    this.tween(dur, (t) => {
      this.camera.position.lerpVectors(p0, pos, t);
      this.controls.target.lerpVectors(t0, target, t);
    });
  }

  // ---- proposals: drop a deal into the room
  showProposal(meta) {
    this.clearProposal(true);
    const after = meta.room_after;
    const moves = meta.fit?.moves || [];
    let delay = 0;
    for (const mv of moves) {
      const piece = this.pieces.get(mv.object_id);
      const newObj = after.objects.find((o) => o.id === mv.object_id);
      if (!piece || !newObj) continue;
      this._tapeOutline(piece.obj, C.measure, true);
      // Rebuild the piece in tape-measure yellow, then slide it to its new spot.
      this.room.remove(piece.group);
      this._disposeLabels(piece.group);
      const moved = this._addPiece({ ...piece.obj }, PALETTES.moved, "is-moved");
      moved.label.textContent = `${piece.obj.name} moves here`;
      moved.original = piece.obj;
      const g = moved.group, from = g.position.clone(), to = this.P(newObj.x + newObj.w / 2, newObj.y + newObj.d / 2, 0);
      const rotFrom = g.children[0].rotation.y;
      const rotTo = { south: 0, north: Math.PI, east: Math.PI / 2, west: -Math.PI / 2 }[newObj.facing] ?? rotFrom;
      const sideFrom = piece.obj.facing === "east" || piece.obj.facing === "west";
      const sideTo = newObj.facing === "east" || newObj.facing === "west";
      this.tween(1100, (t) => {
        g.position.lerpVectors(from, to, t);
        g.position.y = Math.sin(t * Math.PI) * 30;
        if (sideFrom !== sideTo || rotFrom !== rotTo) g.children[0].rotation.y = rotFrom + (rotTo - rotFrom) * t;
      }, { delay });
      this._arrow(piece.obj, newObj, delay);
      this.proposalNodes.push({ restore: piece });
      delay += 450;
    }
    // Something else you'd buy for this option (a TV stand) goes in first, in a lighter blue.
    const extra = after.objects.find((o) => o.id === "__new_stand__");
    if (extra) {
      const sp = this._addPiece(extra, PALETTES.suggested, "is-new");
      sp.label.textContent = "TV stand you'd add";
      const g = sp.group, y0 = g.position.y;
      g.visible = false;
      this.tween(700, (t) => { g.visible = true; g.position.y = y0 + 260 * (1 - t); }, { delay: delay + 100, ease: ease.outBack });
      this._tapeOutline(extra, C.tape, true, delay);
      this.proposalNodes.push({ added: sp });
      delay += 500;
    }
    const n = after.objects.find((o) => o.id === "__new__");
    if (n) {
      const p = this._addPiece(n, PALETTES.new, "is-new");
      p.label.textContent = meta.title?.length > 34 ? `${meta.title.slice(0, 32)}...` : meta.title;
      const g = p.group, y0 = g.position.y;
      g.visible = false;
      this.tween(800, (t) => { g.visible = true; g.position.y = y0 + 320 * (1 - t); }, { delay: delay + 250, ease: ease.outBack });
      const mounted = (n.z || 0) > 0 && !n.support;
      if (mounted) {
        this._wallTape(p, n, delay + 150);
      } else if (!n.support) {
        this._tapeOutline(n, C.tape, false, delay + 150);
      }
      this.proposalNodes.push({ added: p });
      if (this.view === "model" && n.facing) {
        // Look at the new piece from its front, so the wall it stands against never hides it.
        const f = { south: [0, 1], north: [0, -1], east: [1, 0], west: [-1, 0] }[n.facing] || [0, 1];
        const c = this.P(n.x + n.w / 2, n.y + n.d / 2, (n.z || 0) * .6);
        const span = Math.max(this.W, this.D);
        const dir = new THREE.Vector3(f[0] * 1.2 + f[1] * .35, .95, f[1] * 1.2 - f[0] * .35).normalize();
        const target = new THREE.Vector3(c.x * .35, c.y, c.z * .35);
        this.flyTo(dir.multiplyScalar(this._fitDistance(span * 1.65, span * 1.45)).add(target), target, 1100);
      } else if (this.view === "model") {
        // Lean the camera gently towards the new piece without losing the room.
        const c = this.P(n.x + n.w / 2, n.y + n.d / 2, 0);
        const span = Math.max(this.W, this.D);
        const dir = new THREE.Vector3(.42, 1.0, 1.25).normalize();
        const target = new THREE.Vector3(c.x * .3, 20, c.z * .3);
        this.flyTo(dir.multiplyScalar(this._fitDistance(span * 1.6, span * 1.32)).add(target), target, 1100);
      }
    }
  }

  clearProposal(silent = false) {
    for (const node of this.proposalNodes) {
      if (node.added) {
        this.room.remove(node.added.group);
        this._disposeLabels(node.added.group);
        this.pieces.delete(node.added.obj.id);
      }
      if (node.restore) {
        const cur = this.pieces.get(node.restore.obj.id);
        if (cur) { this.room.remove(cur.group); this._disposeLabels(cur.group); }
        this._addPiece(node.restore.obj, node.restore.obj.movable ? PALETTES.normal : PALETTES.fixed);
      }
      if (node.mesh) this.room.remove(node.mesh);
    }
    this.proposalNodes = [];
    if (!silent && this.view === "model" && this.W) this.setView("model");
  }

  _tapeOutline(o, color, dashed, delay = 0) {
    // Painter's tape on the floor around the footprint, laid down strip by strip.
    const w = 5, z = .7;
    const strips = [
      [o.x - w, o.y - w, o.w + 2 * w, w], [o.x - w, o.y + o.d, o.w + 2 * w, w],
      [o.x - w, o.y, w, o.d], [o.x + o.w, o.y, w, o.d],
    ];
    const material = mat(color, { roughness: .6, transparent: dashed, opacity: dashed ? .9 : 1 });
    strips.forEach(([x, y, sw, sd], i) => {
      const long = sw > sd ? sw : sd;
      const pieces = dashed ? Math.max(2, Math.round(long / 22)) : 1;
      for (let k = 0; k < pieces; k++) {
        if (dashed && k % 2) continue;
        const f0 = k / pieces, f1 = (k + 1) / pieces;
        const rx = sw > sd ? x + sw * f0 : x, ry = sw > sd ? y : y + sd * f0;
        const rw = sw > sd ? sw * (f1 - f0) : sw, rd = sw > sd ? sd : sd * (f1 - f0);
        const m = new THREE.Mesh(new THREE.BoxGeometry(rw, .8, rd), material);
        m.position.copy(this.P(rx + rw / 2, ry + rd / 2, z));
        m.receiveShadow = true;
        const full = m.scale.clone();
        m.scale.set(.001, 1, .001);
        this.tween(260, (t) => m.scale.set(full.x * Math.max(t, .001), 1, full.z * Math.max(t, .001)), { delay: delay + i * 120, ease: ease.out });
        this.room.add(m);
        this.proposalNodes.push({ mesh: m });
      }
    });
  }

  _wallTape(piece, o, delay = 0) {
    // Painter's tape on the wall around where the panel will hang, the way you'd mark it at home.
    const inner = piece.group.children[0];
    const sideways = o.facing === "east" || o.facing === "west";
    const a = sideways ? o.d : o.w, d = sideways ? o.w : o.d;
    const ph = o.h * .93, w = 4, pad = 6, zWall = -d / 2 + .4;
    const material = mat(C.tape, { roughness: .6 });
    const strips = [
      [0, -pad - w / 2, a + 2 * (pad + w), w], [0, ph + pad + w / 2, a + 2 * (pad + w), w],
      [-a / 2 - pad - w / 2, ph / 2, w, ph + 2 * pad], [a / 2 + pad + w / 2, ph / 2, w, ph + 2 * pad],
    ];
    strips.forEach(([x, y, sw, sh], i) => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(sw, sh, .6), material);
      m.position.set(x, y, zWall);
      m.scale.set(.001, .001, 1);
      this.tween(260, (t) => m.scale.set(Math.max(t, .001), Math.max(t, .001), 1), { delay: delay + i * 120, ease: ease.out });
      inner.add(m);
    });
  }

  _arrow(from, to, delay) {
    const a = this.P(from.x + from.w / 2, from.y + from.d / 2, 1.2);
    const b = this.P(to.x + to.w / 2, to.y + to.d / 2, 1.2);
    const dist = a.distanceTo(b);
    if (dist < 25) return;
    const dir = b.clone().sub(a).normalize();
    const n = Math.floor(dist / 18);
    const material = mat(C.measure, { roughness: .6 });
    for (let i = 0; i < n - 1; i += 2) {
      const p = a.clone().add(dir.clone().multiplyScalar(i * 18 + 9));
      const m = new THREE.Mesh(new THREE.BoxGeometry(4, .8, 12), material);
      m.position.copy(p);
      m.lookAt(p.clone().add(dir));
      m.visible = false;
      this.tween(1, () => { m.visible = true; }, { delay: delay + i * 25 });
      this.room.add(m);
      this.proposalNodes.push({ mesh: m });
    }
  }

  // ---- hover
  _hover(e) {
    const r = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hit = this.raycaster.intersectObjects(this.room.children, true).find((h) => h.object.userData.objId);
    if (!hit) return this._hideTip();
    const piece = this.pieces.get(hit.object.userData.objId);
    if (!piece) return this._hideTip();
    const o = piece.obj;
    this.tip.hidden = false;
    this.tip.innerHTML = "";
    const b = document.createElement("b");
    b.textContent = o.name;
    const s = document.createElement("span");
    const up = o.z > 0 ? `, ${Math.round(o.z)} cm off the floor` : "";
    s.textContent = `${Math.round(o.w)} x ${Math.round(o.d)} x ${Math.round(o.h)} cm${up}${o.movable === false ? ", built in" : ""}`;
    this.tip.append(b, s);
    this.tip.style.left = `${e.clientX}px`;
    this.tip.style.top = `${e.clientY}px`;
    this.renderer.domElement.style.cursor = this.editing ? "grab" : "help";
  }

  // ---- fixing the layout by hand
  startEdit(onSelect) {
    this.clearProposal(true);
    this.editing = { onSelect, selected: null, drag: null };
    this.setView("plan");
  }

  stopEdit() {
    this._select(null);
    this.editing = null;
  }

  _pick(e) {
    const r = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hit = this.raycaster.intersectObjects(this.room.children, true)
      .find((h) => h.object.userData.objId && this.pieces.has(h.object.userData.objId));
    return hit ? this.pieces.get(hit.object.userData.objId) : null;
  }

  _floorPoint(e) {
    const r = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const p = new THREE.Vector3();
    if (!this.raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), p)) return null;
    return { x: p.x + this.W / 2, y: this.D / 2 - p.z };
  }

  _editDown(e) {
    if (!this.editing || e.button > 0) return;
    const piece = this._pick(e);
    if (!piece) { this._select(null); return; }  // empty floor: let the camera pan
    e.stopImmediatePropagation();
    e.preventDefault();
    this._select(piece);
    const f = this._floorPoint(e);
    if (f) this.editing.drag = { piece, dx: f.x - piece.obj.x, dy: f.y - piece.obj.y };
    this.renderer.domElement.style.cursor = "grabbing";
  }

  _editMove(e) {
    const d = this.editing?.drag;
    if (!d) return;
    const f = this._floorPoint(e);
    if (!f) return;
    const o = d.piece.obj, snap = (v) => Math.round(v / 5) * 5;
    o.x = Math.min(Math.max(snap(f.x - d.dx), 0), this.W - o.w);
    o.y = Math.min(Math.max(snap(f.y - d.dy), 0), this.D - o.d);
    d.piece.group.position.copy(this.P(o.x + o.w / 2, o.y + o.d / 2, o.z || 0));
  }

  _editUp() {
    if (!this.editing?.drag) return;
    this.editing.drag = null;
    this.renderer.domElement.style.cursor = "grab";
  }

  _select(piece) {
    for (const p of this.pieces.values()) p.label.classList.toggle("is-picked", p === piece);
    if (!this.editing) return;
    this.editing.selected = piece;
    this.editing.onSelect?.(piece?.obj || null);
  }

  _replacePiece(piece) {
    this.room.remove(piece.group);
    this._disposeLabels(piece.group);
    this.pieces.delete(piece.obj.id);
    const o = piece.obj;
    return this._addPiece(o, o.movable ? PALETTES.normal : PALETTES.fixed);
  }

  rotateSelected() {
    const piece = this.editing?.selected;
    if (!piece) return;
    const o = piece.obj, cx = o.x + o.w / 2, cy = o.y + o.d / 2;
    [o.w, o.d] = [Math.min(o.d, this.W), Math.min(o.w, this.D)];
    o.facing = { north: "east", east: "south", south: "west", west: "north" }[o.facing] ?? o.facing;
    o.x = Math.min(Math.max(Math.round((cx - o.w / 2) / 5) * 5, 0), this.W - o.w);
    o.y = Math.min(Math.max(Math.round((cy - o.d / 2) / 5) * 5, 0), this.D - o.d);
    this._select(this._replacePiece(piece));
  }

  removeSelected() {
    const piece = this.editing?.selected;
    if (!piece) return;
    this.data.objects = this.data.objects.filter((o) => o !== piece.obj);
    this.room.remove(piece.group);
    this._disposeLabels(piece.group);
    this.pieces.delete(piece.obj.id);
    this._select(null);
  }

  flipRoom() {
    // Mirror east-west: the usual mistake when a video has sideways frames.
    const W = this.W, swap = { east: "west", west: "east" };
    for (const o of this.data.objects) {
      o.x = W - o.x - o.w;
      if (swap[o.facing]) o.facing = swap[o.facing];
    }
    for (const op of this.data.openings || []) {
      if (swap[op.wall]) op.wall = swap[op.wall];
      else op.offset = W - op.offset - op.width;
    }
    this.setRoom(this.data);
    if (this.editing) this._select(null);
  }

  _hideTip() {
    this.tip.hidden = true;
    this.renderer.domElement.style.cursor = "";
  }

  _disposeLabels(root) {
    root.traverse((c) => { if (c.isCSS2DObject) c.element.remove(); });
  }
}
