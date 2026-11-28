// 3D room viewer: the room model as boxes, with orbit controls.
// Room coords (cm): x east, y north, height up. Three.js: x east, z south (so -y), y up. 1 unit = 1 cm.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const COLORS = {
  bed: 0x9fb4d0, sofa: 0xb7a3c9, desk: 0xc9a98a, chair: 0xd6c1a0, dresser: 0xb89a7a, wardrobe: 0xa58a6c,
  bookshelf: 0xb08f6e, nightstand: 0xc4a88a, tv_stand: 0x8f8f9a, radiator: 0xbdbdc4, plant: 0x7fb08a,
  default: 0xc9ced6,
};
const NEW = 0xf0a040, MOVED = 0x6fbf8f;

function label(text, color = "#1f1f24") {
  const pad = 10, size = 34;
  const c = document.createElement("canvas");
  const ctx = c.getContext("2d");
  ctx.font = `600 ${size}px system-ui, sans-serif`;
  c.width = Math.ceil(ctx.measureText(text).width) + pad * 2;
  c.height = size + pad * 2;
  ctx.font = `600 ${size}px system-ui, sans-serif`;
  ctx.fillStyle = "rgba(255,255,255,.92)";
  ctx.beginPath(); ctx.roundRect(0, 0, c.width, c.height, 12); ctx.fill();
  ctx.fillStyle = color; ctx.textBaseline = "middle"; ctx.fillText(text, pad, c.height / 2 + 2);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
  s.scale.set(c.width * 0.55, c.height * 0.55, 1);
  s.renderOrder = 10;
  return s;
}

export class RoomViewer {
  constructor(el) {
    this.el = el;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    el.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, 1, 1, 10000);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI / 2.05;
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xd8cfc0, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.4);
    sun.position.set(300, 800, 400);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -800, right: 800, top: 800, bottom: -800 });
    this.scene.add(sun);
    this.group = new THREE.Group();
    this.scene.add(this.group);
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
    const tick = () => { this.controls.update(); this.renderer.render(this.scene, this.camera); requestAnimationFrame(tick); };
    tick();
  }

  resize() {
    const w = this.el.clientWidth || 600, h = this.el.clientHeight || 400;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = "100%";
    this.renderer.domElement.style.height = "100%";
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  clear() {
    this.group.traverse(o => { o.geometry?.dispose?.(); o.material?.map?.dispose?.(); o.material?.dispose?.(); });
    this.scene.remove(this.group);
    this.group = new THREE.Group();
    this.scene.add(this.group);
  }

  // highlight: { newId: "__new__", moved: Set of object ids }
  show(room, highlight = {}) {
    this.clear();
    const W = room.width, D = room.depth, H = room.height;
    const g = this.group;
    g.position.set(-W / 2, 0, D / 2); // centre the room on the origin

    const floor = new THREE.Mesh(new THREE.PlaneGeometry(W, D),
      new THREE.MeshStandardMaterial({ color: 0xe9dfcf, roughness: .95 }));
    floor.rotation.x = -Math.PI / 2; floor.position.set(W / 2, 0, -D / 2); floor.receiveShadow = true;
    g.add(floor);
    const grid = new THREE.GridHelper(Math.max(W, D), Math.round(Math.max(W, D) / 50), 0xd2c6b2, 0xddd3c2);
    grid.position.set(W / 2, 0.2, -D / 2);
    g.add(grid);

    // Walls: low and translucent so you can see in from any angle.
    const wallH = Math.min(H, 120), t = 8;
    const wallMat = new THREE.MeshStandardMaterial({ color: 0xffffff, transparent: true, opacity: .55, roughness: 1 });
    const walls = [
      [W + 2 * t, t, W / 2, t / 2],        // south (z = 0 is the south wall; outside is +z)
      [W + 2 * t, t, W / 2, -D - t / 2],   // north
      [t, D, -t / 2, -D / 2],              // west
      [t, D, W + t / 2, -D / 2],           // east
    ];
    for (const [sx, sz, x, z] of walls) {
      const m = new THREE.Mesh(new THREE.BoxGeometry(sx, wallH, sz), wallMat);
      m.position.set(x, wallH / 2, z);
      g.add(m);
    }

    // Openings on the walls
    for (const op of room.openings || []) {
      const isWin = op.kind === "window";
      // Walls are cut down to wallH, so clip windows to the visible wall.
      const bottom = isWin ? Math.min(op.sill || 0, wallH - 30) : 0;
      const top = isWin ? Math.min((op.sill || 0) + (op.height || 100), wallH) : wallH;
      const h = Math.max(top - bottom, 20), y = bottom + h / 2;
      const mat = new THREE.MeshStandardMaterial({ color: isWin ? 0x6fb6ee : 0x9a6a3c, transparent: true, opacity: isWin ? .7 : .9 });
      const along = op.offset + op.width / 2;
      let m;
      if (op.wall === "south" || op.wall === "north") {
        m = new THREE.Mesh(new THREE.BoxGeometry(op.width, h, t + 2), mat);
        m.position.set(along, y, op.wall === "south" ? t / 2 : -D - t / 2);
      } else {
        m = new THREE.Mesh(new THREE.BoxGeometry(t + 2, h, op.width), mat);
        m.position.set(op.wall === "west" ? -t / 2 : W + t / 2, y, -along);
      }
      g.add(m);
    }

    for (const o of room.objects || []) {
      const isNew = o.id === highlight.newId;
      const isMoved = highlight.moved?.has(o.id);
      const color = isNew ? NEW : isMoved ? MOVED : (COLORS[o.category] ?? COLORS.default);
      const mat = new THREE.MeshStandardMaterial({ color, roughness: .8, emissive: isNew ? 0x402000 : 0x000000 });
      const box = new THREE.Mesh(new THREE.BoxGeometry(o.w, o.h, o.d), mat);
      box.position.set(o.x + o.w / 2, o.h / 2, -(o.y + o.d / 2));
      box.castShadow = box.receiveShadow = true;
      g.add(box);
      const edges = new THREE.LineSegments(new THREE.EdgesGeometry(box.geometry),
        new THREE.LineBasicMaterial({ color: isNew ? 0xa85a00 : 0x5a6474 }));
      edges.position.copy(box.position);
      g.add(edges);
      const lab = label(isNew ? `NEW: ${o.name}` : isMoved ? `${o.name} (moved)` : o.name,
        isNew ? "#8a4a06" : isMoved ? "#247a4a" : "#1f1f24");
      lab.position.set(box.position.x, o.h + 22, box.position.z);
      g.add(lab);
    }

    const span = Math.max(W, D);
    this.camera.position.set(span * 0.15, span * 1.05, span * 1.05);
    this.controls.target.set(0, 40, 0);
    this.controls.update();
  }
}
