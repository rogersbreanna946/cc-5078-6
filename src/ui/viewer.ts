/**
 * Volume raymarch + slice + isosurface renderer.
 *
 * Everything drawn here is uploaded from kernel arrays: the volume texture
 * holds the chosen scalar statistic and a second texture holds alpha; the
 * isosurface geometry comes from `extractIsosurface`. No image averaging of
 * member renders happens anywhere.
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export interface VolumePayload {
  nx: number;
  ny: number;
  nz: number;
  spacing: { x: number; y: number; z: number };
  /** Scalar statistic per voxel (NaN where nodata). */
  scalar: Float32Array;
  /** Alpha in [0,1] per voxel. 0 where nodata. */
  alpha: Float32Array;
  /** 1 where the voxel is undetermined (low coverage / low support). */
  undetermined: Uint8Array;
  scalarMin: number;
  scalarMax: number;
}

export interface IsoPayload {
  positions: Float32Array;
  indices: Uint32Array;
  triangleClass: Uint8Array;
  triangleCount: number;
  undeterminedTriangles: number;
}

export type SliceAxis = 'x' | 'y' | 'z';

export interface SliceState {
  enabled: boolean;
  axis: SliceAxis;
  /** Fractional position in [0,1] along the axis. */
  position: number;
}

export interface RenderOptions {
  showVolume: boolean;
  showIso: boolean;
  showUndetermined: boolean;
  showSlice: boolean;
  slice: SliceState;
  /** Line colour for the undetermined surface. */
  undeterminedColor: THREE.ColorRepresentation;
}

const VERT = /* glsl */ `
out vec3 vOrigin;
out vec3 vDir;
void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vOrigin = (inverse(modelMatrix) * vec4(cameraPosition, 1.0)).xyz;
  vDir = position - vOrigin;
  gl_Position = projectionMatrix * mv;
}
`;

const FRAG = /* glsl */ `
precision highp float;
precision highp sampler3D;

in vec3 vOrigin;
in vec3 vDir;

uniform sampler3D uData;      // scalar statistic, NaN -> 0
uniform sampler3D uAlpha;     // alpha (coverage/uncertainty mapping)
uniform sampler3D uStatus;    // 0 evidenced, 1 undetermined, 2 nodata
uniform vec3 uBoxMin;
uniform vec3 uBoxMax;
uniform float uScalarMin;
uniform float uScalarMax;
uniform float uStep;
uniform int uShowUndetermined;
uniform vec3 uUndeterminedColor;


vec3 inferno(float t) {
  // Compact approximation of the inferno colormap (perceptually ordered).
  const vec3 c0 = vec3(0.0002189403691192265, 0.001651004631001012, -0.01948089843709187);
  const vec3 c1 = vec3(0.1065134194856116, 0.5639564367884091, 3.932712388889277);
  const vec3 c2 = vec3(11.60249308247187, -3.972853965665698, -15.9423941062914);
  const vec3 c3 = vec3(-41.70399613139459, 17.43639888205313, 44.35414519872813);
  const vec3 c4 = vec3(77.162935699427, -33.40235894210092, -81.80730925738993);
  const vec3 c5 = vec3(-71.31942824499214, 32.62606426397723, 73.20951985803202);
  const vec3 c6 = vec3(25.13112622477341, -12.24266895238567, -23.07032500287172);
  return c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6)))));
}

vec3 samplePoint(vec3 p) { return (p - uBoxMin) / (uBoxMax - uBoxMin); }

void main() {
  vec3 rayDir = normalize(vDir);
  float t0 = 0.0;
  float t1 = length(vDir);
  // Clip against the box.
  vec3 invDir = 1.0 / rayDir;
  vec3 tA = (uBoxMin - vOrigin) * invDir;
  vec3 tB = (uBoxMax - vOrigin) * invDir;
  vec3 tmin = min(tA, tB);
  vec3 tmax = max(tA, tB);
  float enter = max(max(tmin.x, tmin.y), tmin.z);
  float exit = min(min(tmax.x, tmax.y), tmax.z);
  enter = max(enter, t0);
  exit = min(exit, t1);
  if (enter > exit) discard;

  float acc = 0.0;
  vec3 colAcc = vec3(0.0);
  float t = enter;
  int maxSteps = 512;
  for (int i = 0; i < 512; i++) {
    if (i >= maxSteps || t > exit || acc > 0.99) break;
    vec3 pos = vOrigin + rayDir * t;
    vec3 uvw = samplePoint(pos);
    float status = texture(uStatus, uvw).r;
    float a = texture(uAlpha, uvw).r;
    if (status > 1.0) { t += uStep; continue; } // nodata: never render
    float s = texture(uData, uvw).r;
    float norm = clamp((s - uScalarMin) / max(uScalarMax - uScalarMin, 1e-6), 0.0, 1.0);
    vec3 col = inferno(norm);
    if (status > 0.5) {
      // Undetermined voxel: only drawn if the user opts in, in a distinct colour.
      if (uShowUndetermined == 0) { t += uStep; continue; }
      col = mix(col, uUndeterminedColor, 0.75);
      a *= 0.5;
    }
    float aEff = a * uStep * 24.0;
    aEff = clamp(aEff, 0.0, 1.0);
    colAcc += (1.0 - acc) * aEff * col;
    acc += (1.0 - acc) * aEff;
    t += uStep;
  }
  if (acc < 0.01) discard;
  gl_FragColor = vec4(colAcc, acc);
}
`;

export class FieldView {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;
  private raf = 0;
  private volume: THREE.Mesh | null = null;
  private volumeMat: THREE.ShaderMaterial | null = null;
  private isoMesh: THREE.Mesh | null = null;
  private isoUndetermined: THREE.Mesh | null = null;
  private sliceMesh: THREE.Mesh | null = null;
  private gridHelper: THREE.GridHelper | null = null;
  private container: HTMLElement;
  private payload: VolumePayload | null = null;
  private opts: RenderOptions;
  private disposed = false;

  constructor(container: HTMLElement, opts: RenderOptions) {
    this.container = container;
    this.opts = opts;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x0b0e14, 1);
    container.appendChild(this.renderer.domElement);
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.01, 5000);
    this.camera.position.set(38, 26, 38);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;

    const ambient = new THREE.AmbientLight(0xffffff, 0.9);
    this.scene.add(ambient);
    const key = new THREE.DirectionalLight(0xffffff, 1.6);
    key.position.set(1, 2, 1.5);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0x88aaff, 0.5);
    rim.position.set(-1, -1, -0.5);
    this.scene.add(rim);

    this.resize();
    window.addEventListener('resize', this.resize);
    this.loop();
  }

  resize = (): void => {
    const w = this.container.clientWidth || 1;
    const h = this.container.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  };

  private loop = (): void => {
    if (this.disposed) return;
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.raf = requestAnimationFrame(this.loop);
  };

  setOptions(opts: RenderOptions): void {
    this.opts = opts;
    if (this.volumeMat) {
      this.volumeMat.uniforms.uShowUndetermined.value = opts.showUndetermined ? 1 : 0;
      (this.volumeMat.uniforms.uUndeterminedColor.value as THREE.Color).set(opts.undeterminedColor);
    }
    if (this.volume) this.volume.visible = opts.showVolume;
    if (this.isoMesh) this.isoMesh.visible = opts.showIso;
    if (this.isoUndetermined) this.isoUndetermined.visible = opts.showIso && opts.showUndetermined;
    this.updateSlice();
  }

  setVolume(payload: VolumePayload): void {
    this.payload = payload;
    const { nx, ny, nz, spacing, scalar, alpha, undetermined } = payload;

    const dataArr = new Float32Array(nx * ny * nz);
    const alphaArr = new Float32Array(nx * ny * nz);
    const statusArr = new Uint8Array(nx * ny * nz);
    for (let v = 0; v < nx * ny * nz; v++) {
      const s = scalar[v];
      if (!Number.isFinite(s)) {
        statusArr[v] = 2; // nodata
        dataArr[v] = 0;
        alphaArr[v] = 0;
      } else {
        dataArr[v] = s;
        alphaArr[v] = alpha[v];
        statusArr[v] = undetermined[v] === 1 ? 1 : 0;
      }
    }

    const dataTex = new THREE.Data3DTexture(dataArr, nx, ny, nz);
    dataTex.format = THREE.RedFormat;
    dataTex.type = THREE.FloatType;
    dataTex.minFilter = THREE.LinearFilter;
    dataTex.magFilter = THREE.LinearFilter;
    dataTex.unpackAlignment = 1;
    dataTex.needsUpdate = true;

    const alphaTex = new THREE.Data3DTexture(alphaArr, nx, ny, nz);
    alphaTex.format = THREE.RedFormat;
    alphaTex.type = THREE.FloatType;
    alphaTex.minFilter = THREE.LinearFilter;
    alphaTex.magFilter = THREE.LinearFilter;
    alphaTex.unpackAlignment = 1;
    alphaTex.needsUpdate = true;

    const statusTex = new THREE.Data3DTexture(statusArr, nx, ny, nz);
    statusTex.format = THREE.RedFormat;
    statusTex.type = THREE.UnsignedByteType;
    statusTex.minFilter = THREE.NearestFilter;
    statusTex.magFilter = THREE.NearestFilter;
    statusTex.unpackAlignment = 1;
    statusTex.needsUpdate = true;

    const boxMin = new THREE.Vector3(0, 0, 0);
    const boxMax = new THREE.Vector3((nx - 1) * spacing.x, (ny - 1) * spacing.y, (nz - 1) * spacing.z);

    if (this.volume) {
      this.scene.remove(this.volume);
      this.volume.geometry.dispose();
      this.volumeMat?.dispose();
    }
    const geom = new THREE.BoxGeometry(boxMax.x, boxMax.y, boxMax.z);
    geom.translate(boxMax.x / 2, boxMax.y / 2, boxMax.z / 2);

    const diag = boxMax.length();
    const mat = new THREE.ShaderMaterial({
      vertexShader: VERT,
      fragmentShader: FRAG,
      uniforms: {
        uData: { value: dataTex },
        uAlpha: { value: alphaTex },
        uStatus: { value: statusTex },
        uBoxMin: { value: boxMin },
        uBoxMax: { value: boxMax },
        uScalarMin: { value: payload.scalarMin },
        uScalarMax: { value: payload.scalarMax },
        uStep: { value: diag / 480 },
        uShowUndetermined: { value: this.opts.showUndetermined ? 1 : 0 },
        uUndeterminedColor: { value: new THREE.Color(this.opts.undeterminedColor) },
      },
      side: THREE.BackSide,
      transparent: true,
      depthWrite: false,
    });
    this.volumeMat = mat;
    this.volume = new THREE.Mesh(geom, mat);
    this.volume.visible = this.opts.showVolume;
    this.scene.add(this.volume);

    // Frame camera and grid once per dataset shape.
    this.frame(boxMax);
    if (this.gridHelper) {
      this.scene.remove(this.gridHelper);
      this.gridHelper.geometry.dispose();
      (this.gridHelper.material as THREE.Material).dispose();
    }
    const gridSize = Math.max(boxMax.x, boxMax.y, boxMax.z) * 1.6;
    this.gridHelper = new THREE.GridHelper(gridSize, 16, 0x1c2433, 0x141a24);
    this.gridHelper.position.set(boxMax.x / 2, -0.01, boxMax.z / 2);
    this.scene.add(this.gridHelper);

    if (this.sliceMesh) {
      this.scene.remove(this.sliceMesh);
      this.sliceMesh.geometry.dispose();
      (this.sliceMesh.material as THREE.Material).dispose();
      this.sliceMesh = null;
    }
    this.sliceMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(1, 1),
      new THREE.MeshBasicMaterial({ color: 0x2b3445, transparent: true, opacity: 0.55, side: THREE.DoubleSide }),
    );
    this.scene.add(this.sliceMesh);
    this.updateSlice();
  }

  private frame(boxMax: THREE.Vector3): void {
    const centre = boxMax.clone().multiplyScalar(0.5);
    const radius = boxMax.length() * 0.5;
    const dist = radius / Math.sin((this.camera.fov * Math.PI) / 360);
    this.camera.position.copy(centre).add(new THREE.Vector3(dist * 0.8, dist * 0.55, dist * 0.8));
    this.camera.near = Math.max(0.01, dist * 0.01);
    this.camera.far = dist * 10;
    this.controls.target.copy(centre);
    this.camera.updateProjectionMatrix();
    this.controls.update();
  }

  /** Set the 3D slice plane's data: RGBA bytes, row-major, with the given pixel dims. */
  setSliceTexture(rgba: Uint8Array, w: number, h: number): void {
    if (!this.sliceMesh) return;
    const mat = this.sliceMesh.material as THREE.MeshBasicMaterial;
    const old = mat.map;
    if (old) old.dispose();
    const tex = new THREE.DataTexture(rgba, w, h, THREE.RGBAFormat, THREE.UnsignedByteType);
    tex.needsUpdate = true;
    tex.magFilter = THREE.NearestFilter;
    tex.minFilter = THREE.LinearFilter;
    mat.map = tex;
    mat.color.set(0xffffff);
    mat.opacity = 1;
    mat.transparent = true;
    mat.needsUpdate = true;
  }

  setIso(payload: IsoPayload | null): void {
    for (const m of [this.isoMesh, this.isoUndetermined]) {
      if (m) {
        this.scene.remove(m);
        m.geometry.dispose();
        (m.material as THREE.Material).dispose();
      }
    }
    this.isoMesh = null;
    this.isoUndetermined = null;
    if (!payload || payload.triangleCount === 0) return;

    // Split evidenced vs undetermined triangles.
    const evIdx: number[] = [];
    const unIdx: number[] = [];
    for (let t = 0; t < payload.triangleCount; t++) {
      const a = payload.indices[t * 3], b = payload.indices[t * 3 + 1], c = payload.indices[t * 3 + 2];
      if (payload.triangleClass[t] === 0) evIdx.push(a, b, c);
      else unIdx.push(a, b, c);
    }
    if (evIdx.length > 0) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(payload.positions, 3));
      g.setIndex(evIdx);
      g.computeVertexNormals();
      const m = new THREE.MeshStandardMaterial({
        color: 0xdfe6f2,
        metalness: 0.02,
        roughness: 0.62,
        side: THREE.DoubleSide,
        flatShading: false,
      });
      // Colour the isosurface by a neutral ivory so it reads as "measured surface";
      // the field colouring belongs to the volume.
      const mesh = new THREE.Mesh(g, m);
      this.isoMesh = mesh;
      mesh.visible = this.opts.showIso;
      this.scene.add(mesh);
    }
    if (unIdx.length > 0) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(payload.positions, 3));
      g.setIndex(unIdx);
      g.computeVertexNormals();
      const m = new THREE.MeshBasicMaterial({
        color: this.opts.undeterminedColor,
        wireframe: true,
        transparent: true,
        opacity: 0.6,
        side: THREE.DoubleSide,
      });
      const mesh = new THREE.Mesh(g, m);
      this.isoUndetermined = mesh;
      mesh.visible = this.opts.showIso && this.opts.showUndetermined;
      this.scene.add(mesh);
    }
  }

  private updateSlice(): void {
    if (!this.sliceMesh || !this.payload) return;
    const { nx, ny, nz, spacing } = this.payload;
    const max = new THREE.Vector3((nx - 1) * spacing.x, (ny - 1) * spacing.y, (nz - 1) * spacing.z);
    const s = this.opts.slice;
    this.sliceMesh.visible = this.opts.showSlice && s.enabled;
    if (!this.sliceMesh.visible) return;
    const pos = THREE.MathUtils.clamp(s.position, 0, 1);
    if (s.axis === 'x') {
      this.sliceMesh.position.set(max.x * pos, max.y / 2, max.z / 2);
      this.sliceMesh.rotation.set(0, Math.PI / 2, 0);
      this.sliceMesh.scale.set(max.z, max.y, 1);
    } else if (s.axis === 'y') {
      this.sliceMesh.position.set(max.x / 2, max.y * pos, max.z / 2);
      this.sliceMesh.rotation.set(Math.PI / 2, 0, 0);
      this.sliceMesh.scale.set(max.x, max.z, 1);
    } else {
      this.sliceMesh.position.set(max.x / 2, max.y / 2, max.z * pos);
      this.sliceMesh.rotation.set(0, 0, 0);
      this.sliceMesh.scale.set(max.x, max.y, 1);
    }
  }

  /** Raycast from a client position to find the nearest grid voxel along the view ray. */
  pickVoxel(clientX: number, clientY: number): { voxel: number; point: THREE.Vector3 } | null {
    if (!this.payload) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1,
    );
    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(ndc, this.camera);
    const { nx, ny, nz, spacing } = this.payload;
    const box = new THREE.Box3(
      new THREE.Vector3(0, 0, 0),
      new THREE.Vector3((nx - 1) * spacing.x, (ny - 1) * spacing.y, (nz - 1) * spacing.z),
    );
    const hit = new THREE.Vector3();
    if (!raycaster.ray.intersectBox(box, hit)) return null;
    const i = Math.round(hit.x / spacing.x);
    const j = Math.round(hit.y / spacing.y);
    const k = Math.round(hit.z / spacing.z);
    const ci = Math.min(Math.max(i, 0), nx - 1);
    const cj = Math.min(Math.max(j, 0), ny - 1);
    const ck = Math.min(Math.max(k, 0), nz - 1);
    return { voxel: ci + nx * (cj + ny * ck), point: hit };
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    window.removeEventListener('resize', this.resize);
    this.controls.dispose();
    this.renderer.dispose();
  }
}
