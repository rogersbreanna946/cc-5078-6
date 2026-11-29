import './style.css';
import * as THREE from 'three';
import {
  EnsembleFieldKernel,
  DEFAULT_PARAMS,
  DEFAULT_SETTINGS,
  type AppState,
  type ScenarioId,
  type ViewSettings,
} from './app.js';
import { FieldView, type RenderOptions } from './viewer.js';
import { infernoCss, infernoGradientCss, inferno } from './colormapRgb.js';
import { describeOpacity, type OpacityMode } from '../kernel/colormap.js';
import { voxelCentre } from '../kernel/probe.js';
import type { VoxelProbe } from '../kernel/probe.js';

const kernel = new EnsembleFieldKernel(DEFAULT_PARAMS, DEFAULT_SETTINGS);

const app = document.getElementById('app')!;
app.innerHTML = `
  <header>
    <div class="brand"><img src="/favicon.svg" alt=""/> Ensemble Field Explorer</div>
    <div class="sub">local distributions · quantiles · threshold fractions · missing-data aware</div>
    <div class="spacer"></div>
    <div class="status">
      <span class="pill" id="status-members">— members</span>
      <span class="pill" id="status-grid">— grid</span>
      <span class="pill ok" id="status-kernel">kernel OK</span>
    </div>
  </header>

  <aside id="left"></aside>

  <main id="center">
    <div id="viewport">
      <div class="overlay" id="viewportLabel"></div>
      <div class="hint">drag to orbit · scroll to zoom · click a point to inspect members</div>
    </div>
    <div id="sliceBar">
      <canvas id="sliceCanvas"></canvas>
      <div class="slice-legend" id="sliceLegend"></div>
    </div>
  </main>

  <aside id="right"></aside>
`;

const left = document.getElementById('left')!;
const right = document.getElementById('right')!;
const viewportEl = document.getElementById('viewport')!;
const labelEl = document.getElementById('viewportLabel')!;
const statusMembers = document.getElementById('status-members')!;
const statusGrid = document.getElementById('status-grid')!;
const statusKernel = document.getElementById('status-kernel')!;

left.innerHTML = `
  <div class="section">
    <h3><span class="num">1</span> Ensemble &amp; grid</h3>
    <label class="field"><span class="lbl">Synthetic scenario</span>
      <select id="scenario">
        <option value="step">Step: known distribution change</option>
        <option value="ramp">Ramp: spread grows with x</option>
        <option value="blob">Gaussian blob</option>
      </select>
    </label>
    <div class="grid3">
      <label class="field"><span class="lbl">nx</span><input type="number" id="nx" min="4" max="64" step="1"/></label>
      <label class="field"><span class="lbl">ny</span><input type="number" id="ny" min="4" max="64" step="1"/></label>
      <label class="field"><span class="lbl">nz</span><input type="number" id="nz" min="4" max="64" step="1"/></label>
    </div>
    <div class="grid2">
      <label class="field"><span class="lbl">members</span><input type="number" id="nMembers" min="2" max="200" step="1"/></label>
      <label class="field"><span class="lbl">seed</span><input type="number" id="seed" step="1"/></label>
    </div>
    <label class="field"><span class="lbl">noise spread (sd) <span class="val" id="spreadVal"></span></span>
      <input type="range" id="spread" min="0.2" max="4" step="0.1"/>
    </label>
    <div class="row">
      <button class="btn primary" id="rebuild">Rebuild ensemble</button>
    </div>
    <div class="row" style="margin-top:6px">
      <button class="btn" id="downloadSample">Download format example</button>
      <label class="btn" style="text-align:center;cursor:pointer;margin:0">
        Import JSON
        <input type="file" id="importFile" accept=".json,application/json" style="display:none"/>
      </label>
    </div>
    <div id="importNote" class="tiny" style="margin-top:6px"></div>
  </div>

  <div class="section">
    <h3><span class="num">2</span> Statistic</h3>
    <div class="seg" id="modeSeg">
      <button data-mode="quantile">Quantile</button>
      <button data-mode="threshold">Threshold fraction</button>
    </div>
    <div id="quantileControls">
      <label class="field"><span class="lbl">quantile level <span class="val" id="qVal"></span></span>
        <input type="range" id="quantile" min="0.01" max="0.99" step="0.01"/>
      </label>
      <div class="grid2">
        <label class="field"><span class="lbl">band low</span><input type="number" id="qLo" min="0" max="1" step="0.05"/></label>
        <label class="field"><span class="lbl">band high</span><input type="number" id="qHi" min="0" max="1" step="0.05"/></label>
      </div>
    </div>
    <div id="thresholdControls">
      <label class="field"><span class="lbl">threshold value <span class="val" id="thrVal"></span></span>
        <input type="range" id="threshold" min="0" max="30" step="0.1"/>
      </label>
      <div class="seg" id="sideSeg">
        <button data-side="above">fraction ≥ t</button>
        <button data-side="below">fraction &lt; t</button>
      </div>
    </div>
  </div>

  <div class="section">
    <h3><span class="num">3</span> Coverage &amp; support</h3>
    <label class="field"><span class="lbl">min coverage to form an interval <span class="val" id="covVal"></span></span>
      <input type="range" id="minCoverage" min="0" max="1" step="0.05"/>
    </label>
    <label class="field"><span class="lbl">min support (members) <span class="val" id="supVal"></span></span>
      <input type="range" id="minSupport" min="1" max="20" step="1"/>
    </label>
    <label class="field"><span class="lbl">no-evidence floor (surface) <span class="val" id="floorVal"></span></span>
      <input type="range" id="hardFloor" min="1" max="20" step="1"/>
    </label>
    <p class="tiny">Voxels below the no-evidence floor are removed from the isosurface entirely; voxels between the floor and min support are drawn as undetermined.</p>
  </div>

  <div class="section">
    <h3><span class="num">4</span> Ensemble-only deletion</h3>
    <p class="tiny">Remove a narrow x-band from exactly one member. This is the test that missing data is not mistaken for low variance.</p>
    <div class="grid3">
      <label class="field"><span class="lbl">member</span><input type="number" id="delMember" min="1" max="200" step="1"/></label>
      <label class="field"><span class="lbl">x0</span><input type="number" id="delX0" min="0" max="63" step="1"/></label>
      <label class="field"><span class="lbl">x1</span><input type="number" id="delX1" min="1" max="64" step="1"/></label>
    </div>
    <div class="row">
      <button class="btn danger" id="applyDeletion">Delete band from member</button>
      <button class="btn" id="clearDeletion">Clear</button>
    </div>
    <div class="row" style="margin-top:6px">
      <button class="btn danger" id="applyDeletionAll">Delete band from ALL members</button>
    </div>
    <div id="deletionNote" class="tiny" style="margin-top:6px"></div>
  </div>

  <div class="section">
    <h3><span class="num">5</span> Controlled outlier member</h3>
    <p class="tiny">Shift one <b>present</b> member by a fixed offset (optionally only in an x-band). This tests that a single extreme member inflates the mean and interval without being confused with missing data.</p>
    <div class="grid3">
      <label class="field"><span class="lbl">member</span><input type="number" id="outMember" min="1" max="200" step="1" value="1"/></label>
      <label class="field"><span class="lbl">offset</span><input type="number" id="outOffset" step="1" value="30"/></label>
      <label class="field"><span class="lbl">band?</span>
        <select id="outBandMode"><option value="all">all x</option><option value="band">x-band</option></select>
      </label>
    </div>
    <div class="grid2" id="outBandRow" style="display:none">
      <label class="field"><span class="lbl">x0</span><input type="number" id="outX0" min="0" max="63" step="1" value="8"/></label>
      <label class="field"><span class="lbl">x1</span><input type="number" id="outX1" min="1" max="64" step="1" value="12"/></label>
    </div>
    <div class="row">
      <button class="btn danger" id="applyOutlier">Apply outlier</button>
      <button class="btn" id="clearOutlier">Clear</button>
    </div>
    <div id="outlierNote" class="tiny" style="margin-top:6px"></div>
  </div>

  <div class="section">
    <h3><span class="num">6</span> Member weights</h3>
    <p class="tiny">Weight is a reliability multiplier, never a substitute for a measured value. Effective n (Kish) is reported; equal weights give effective n = member count.</p>
    <div class="grid3">
      <label class="field"><span class="lbl">member</span><input type="number" id="wMember" min="1" max="200" step="1" value="1"/></label>
      <label class="field"><span class="lbl">weight</span><input type="number" id="wValue" min="0" step="0.1" value="1"/></label>
      <div class="field" style="display:flex;align-items:flex-end"><button class="btn" id="setWeight" style="width:100%">Set</button></div>
    </div>
    <button class="btn" id="resetWeights" style="width:100%">Reset all weights to 1</button>
    <div id="weightsNote" class="tiny" style="margin-top:6px"></div>
  </div>

  <div class="section">
    <h3><span class="num">7</span> Proportion caveat</h3>
    <div class="banner info" id="proportionCaveat">
      A threshold fraction is an <b>empirical proportion among the members with data</b>, not a
      confidence probability. It carries no statistical guarantee; it inherits the sample size shown as support.
    </div>
  </div>
`;

right.innerHTML = `
  <div id="errorHost"></div>

  <div class="section">
    <h3><span class="num">A</span> Field summary</h3>
    <div class="stat-grid" id="summaryStats"></div>
  </div>

  <div class="section">
    <h3><span class="num">B</span> Colour &amp; opacity</h3>
    <div class="legend">
      <div class="ticks"><span id="legendMin">—</span><span id="legendMax">—</span></div>
      <div class="bar" id="legendBar"></div>
      <div class="ticks"><span>low</span><span>high</span></div>
      <div class="caption" id="legendCaption"></div>
    </div>
    <label class="field" style="margin-top:10px"><span class="lbl">opacity encodes</span>
      <select id="opacityMode">
        <option value="coverage">coverage (support fraction)</option>
        <option value="confidence">confidence (coverage − 0.5)</option>
        <option value="uncertainty">uncertainty (wider = more transparent)</option>
        <option value="constant">constant (fully opaque)</option>
      </select>
    </label>
    <div class="caption tiny" id="opacityCaption"></div>
  </div>

  <div class="section">
    <h3><span class="num">C</span> Display</h3>
    <div class="grid2">
      <label class="toggle" id="tglVolume"><input type="checkbox" id="showVolume"/> Volume</label>
      <label class="toggle on" id="tglIso"><input type="checkbox" id="showIso" checked/> Isosurface</label>
      <label class="toggle on" id="tglUndet"><input type="checkbox" id="showUndetermined" checked/> Undetermined</label>
      <label class="toggle on" id="tglSlice"><input type="checkbox" id="showSlice" checked/> Slice overlay</label>
    </div>
    <label class="field"><span class="lbl">isosurface level <span class="val" id="isoVal"></span></span>
      <input type="range" id="isoValue" min="0" max="30" step="0.1"/>
    </label>
    <div class="grid2">
      <label class="field"><span class="lbl">slice axis</span>
        <select id="sliceAxis"><option value="x">x</option><option value="y">y</option><option value="z" selected>z</option></select>
      </label>
      <label class="field"><span class="lbl">slice pos</span><input type="range" id="slicePosition" min="0" max="1" step="0.01"/></label>
    </div>
  </div>

  <div class="section">
    <h3><span class="num">D</span> Surface integrity</h3>
    <div id="integrityHost"></div>
  </div>

  <div class="section">
    <h3><span class="num">E</span> Point inspector</h3>
    <div id="probeHost"><p class="tiny">Click inside the volume, or choose a voxel below.</p></div>
    <div class="grid3" style="margin-top:8px">
      <label class="field"><span class="lbl">i</span><input type="number" id="pickI" min="0" step="1" value="0"/></label>
      <label class="field"><span class="lbl">j</span><input type="number" id="pickJ" min="0" step="1" value="0"/></label>
      <label class="field"><span class="lbl">k</span><input type="number" id="pickK" min="0" step="1" value="0"/></label>
    </div>
    <button class="btn" id="pickBtn">Inspect voxel</button>
  </div>
`;

// ---------- DOM refs ----------
const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;

const els = {
  scenario: $<HTMLSelectElement>('scenario'),
  nx: $<HTMLInputElement>('nx'),
  ny: $<HTMLInputElement>('ny'),
  nz: $<HTMLInputElement>('nz'),
  nMembers: $<HTMLInputElement>('nMembers'),
  seed: $<HTMLInputElement>('seed'),
  spread: $<HTMLInputElement>('spread'),
  spreadVal: $('spreadVal'),
  rebuild: $<HTMLButtonElement>('rebuild'),
  downloadSample: $<HTMLButtonElement>('downloadSample'),
  importFile: $<HTMLInputElement>('importFile'),
  importNote: $('importNote'),
  modeSeg: $('modeSeg'),
  quantile: $<HTMLInputElement>('quantile'),
  qVal: $('qVal'),
  qLo: $<HTMLInputElement>('qLo'),
  qHi: $<HTMLInputElement>('qHi'),
  quantileControls: $('quantileControls'),
  thresholdControls: $('thresholdControls'),
  threshold: $<HTMLInputElement>('threshold'),
  thrVal: $('thrVal'),
  sideSeg: $('sideSeg'),
  minCoverage: $<HTMLInputElement>('minCoverage'),
  covVal: $('covVal'),
  minSupport: $<HTMLInputElement>('minSupport'),
  supVal: $('supVal'),
  hardFloor: $<HTMLInputElement>('hardFloor'),
  floorVal: $('floorVal'),
  delMember: $<HTMLInputElement>('delMember'),
  delX0: $<HTMLInputElement>('delX0'),
  delX1: $<HTMLInputElement>('delX1'),
  applyDeletion: $<HTMLButtonElement>('applyDeletion'),
  applyDeletionAll: $<HTMLButtonElement>('applyDeletionAll'),
  clearDeletion: $<HTMLButtonElement>('clearDeletion'),
  outMember: $<HTMLInputElement>('outMember'),
  outOffset: $<HTMLInputElement>('outOffset'),
  outBandMode: $<HTMLSelectElement>('outBandMode'),
  outBandRow: $('outBandRow'),
  outX0: $<HTMLInputElement>('outX0'),
  outX1: $<HTMLInputElement>('outX1'),
  applyOutlier: $<HTMLButtonElement>('applyOutlier'),
  clearOutlier: $<HTMLButtonElement>('clearOutlier'),
  outlierNote: $('outlierNote'),
  wMember: $<HTMLInputElement>('wMember'),
  wValue: $<HTMLInputElement>('wValue'),
  setWeight: $<HTMLButtonElement>('setWeight'),
  resetWeights: $<HTMLButtonElement>('resetWeights'),
  weightsNote: $('weightsNote'),
  deletionNote: $('deletionNote'),
  summaryStats: $('summaryStats'),
  legendMin: $('legendMin'),
  legendMax: $('legendMax'),
  legendBar: $('legendBar'),
  legendCaption: $('legendCaption'),
  opacityMode: $<HTMLSelectElement>('opacityMode'),
  opacityCaption: $('opacityCaption'),
  showVolume: $<HTMLInputElement>('showVolume'),
  showIso: $<HTMLInputElement>('showIso'),
  showUndetermined: $<HTMLInputElement>('showUndetermined'),
  showSlice: $<HTMLInputElement>('showSlice'),
  isoValue: $<HTMLInputElement>('isoValue'),
  isoVal: $('isoVal'),
  sliceAxis: $<HTMLSelectElement>('sliceAxis'),
  slicePosition: $<HTMLInputElement>('slicePosition'),
  integrityHost: $('integrityHost'),
  probeHost: $('probeHost'),
  pickI: $<HTMLInputElement>('pickI'),
  pickJ: $<HTMLInputElement>('pickJ'),
  pickK: $<HTMLInputElement>('pickK'),
  pickBtn: $<HTMLButtonElement>('pickBtn'),
  errorHost: $('errorHost'),
};

// ---------- Viewer ----------
const renderOpts: RenderOptions = {
  showVolume: false,
  showIso: true,
  showUndetermined: true,
  showSlice: true,
  slice: { enabled: true, axis: 'z', position: 0.5 },
  undeterminedColor: '#e0af68',
};
const view = new FieldView(viewportEl, renderOpts);

// ---------- State wiring ----------
let lastState: AppState | null = null;

function syncControls(state: AppState): void {
  const p = state.params;
  const s = state.settings;
  els.scenario.value = p.scenario;
  if (document.activeElement !== els.nx) els.nx.value = String(p.nx);
  if (document.activeElement !== els.ny) els.ny.value = String(p.ny);
  if (document.activeElement !== els.nz) els.nz.value = String(p.nz);
  if (document.activeElement !== els.nMembers) els.nMembers.value = String(p.nMembers);
  if (document.activeElement !== els.seed) els.seed.value = String(p.seed);
  els.spread.value = String(p.spread);
  els.spreadVal.textContent = p.spread.toFixed(1);
  els.delMember.max = String(p.nMembers);
  els.delMember.value = String(Math.min(Number(els.delMember.value) || 1, p.nMembers));
  els.delX0.max = String(p.nx - 1);
  els.delX1.max = String(p.nx);
  if (!els.delX0.value) els.delX0.value = String(Math.max(1, Math.floor(p.nx / 2)));
  if (!els.delX1.value) els.delX1.value = String(Math.max(2, Math.floor(p.nx / 2) + 1));

  els.quantile.value = String(s.quantile);
  els.qVal.textContent = `${(s.quantile * 100).toFixed(0)}%`;
  els.qLo.value = String(s.lowerQuantile);
  els.qHi.value = String(s.upperQuantile);
  els.threshold.value = String(s.threshold);
  els.thrVal.textContent = s.threshold.toFixed(1);
  els.minCoverage.value = String(s.minCoverage);
  els.covVal.textContent = `${(s.minCoverage * 100).toFixed(0)}%`;
  els.minSupport.value = String(s.minSupport);
  els.supVal.textContent = String(s.minSupport);
  els.hardFloor.value = String(s.hardFloor);
  els.floorVal.textContent = String(s.hardFloor);
  els.isoValue.value = String(s.isoValue);
  els.isoVal.textContent = s.isoValue.toFixed(2);
  // In threshold mode the scalar (and thus the iso level) lives in [0,1].
  const thrMode = s.mode === 'threshold';
  els.isoValue.min = thrMode ? '0' : '0';
  els.isoValue.max = thrMode ? '1' : '30';
  els.isoValue.step = thrMode ? '0.01' : '0.1';
  els.sliceAxis.value = s.sliceAxis;
  els.slicePosition.value = String(s.slicePosition);
  els.opacityMode.value = s.opacityMode;

  for (const b of els.modeSeg.querySelectorAll('button')) {
    b.classList.toggle('on', b.dataset.mode === s.mode);
  }
  for (const b of els.sideSeg.querySelectorAll('button')) {
    b.classList.toggle('on', b.dataset.side === s.side);
  }
  els.quantileControls.classList.toggle('hide', s.mode !== 'quantile');
  els.thresholdControls.classList.toggle('hide', s.mode !== 'threshold');
  els.showVolume.checked = s.showVolume;
  els.showIso.checked = s.showIso;
  els.showUndetermined.checked = s.showUndetermined;
  els.showSlice.checked = s.showSlice;
  $('tglVolume').classList.toggle('on', s.showVolume);
  $('tglIso').classList.toggle('on', s.showIso);
  $('tglUndet').classList.toggle('on', s.showUndetermined);
  $('tglSlice').classList.toggle('on', s.showSlice);

  statusMembers.textContent = `${p.nMembers} members`;
  statusGrid.textContent = `${p.nx}×${p.ny}×${p.nz} grid`;
}

function updateView(state: AppState): void {
  const s = state.settings;
  renderOpts.showVolume = s.showVolume;
  renderOpts.showIso = s.showIso;
  renderOpts.showUndetermined = s.showUndetermined;
  renderOpts.showSlice = s.showSlice;
  renderOpts.slice = { enabled: s.sliceEnabled, axis: s.sliceAxis, position: s.slicePosition };
  view.setOptions(renderOpts);
  if (!state.derived) return;
  view.setVolume(state.derived.volume);
  view.setIso(state.derived.isoPayload);

  const r = state.derived.field.scalarRange;
  const del = state.derived.deletion;
  const delText = del?.applied
    ? ` · band x∈[${del.x0},${del.x1}) removed from ${del.member === -1 ? 'ALL' : 'member ' + (del.member + 1)}`
    : '';
  labelEl.textContent = `${state.derived.field.scalarLabel} · ${state.params.scenario} · ${state.ensemble.source}${delText}`;
  labelEl.style.maxWidth = '70%';
  labelEl.style.overflow = 'hidden';
  labelEl.style.textOverflow = 'ellipsis';
  labelEl.style.whiteSpace = 'nowrap';
  els.legendMin.textContent = fmt(r.min);
  els.legendMax.textContent = fmt(r.max);
  els.legendBar.style.background = infernoGradientCss(16);
  els.legendCaption.innerHTML =
    `<b>Colour</b> = ${escapeHtml(state.derived.field.scalarLabel)}.<br/>` +
    `<b>Opacity</b> = ${escapeHtml(describeOpacity(s.opacityMode, Math.max(r.max - r.min, 1e-6)))}`;
  els.opacityCaption.textContent = describeOpacity(s.opacityMode, Math.max(r.max - r.min, 1e-6));

  drawSlice(state);
  drawHistogram(state);
}

function renderAll(state: AppState): void {
  lastState = state;
  syncControls(state);
  updateView(state);
  renderSummary(state);
  renderIntegrity(state);
  renderProbe(state);
  renderError(state);
  renderImportWarnings(state);
  statusKernel.textContent = state.error ? `kernel error: ${state.error.stage}` : 'kernel OK';
  statusKernel.className = 'pill ' + (state.error ? 'err' : 'ok');
}

function renderError(state: AppState): void {
  if (!state.error) {
    els.errorHost.innerHTML = '';
    return;
  }
  els.errorHost.innerHTML = `
    <div class="banner err">
      <div class="stage">${escapeHtml(state.error.stage)} failed</div>
      <div>${escapeHtml(state.error.message)}</div>
    </div>`;
}

function renderImportWarnings(state: AppState): void {
  if (!state.importWarnings || state.importWarnings.length === 0) {
    els.importNote.textContent = '';
    return;
  }
  const lines = state.importWarnings.map((w) => `<div>• ${escapeHtml(w)}</div>`).join('');
  els.importNote.innerHTML = `<div class="banner warn" style="margin:0;padding:6px 8px"><b>Imported with notes</b>${lines}</div>`;
}

function renderSummary(state: AppState): void {
  const d = state.derived;
  if (!d) {
    els.summaryStats.innerHTML = '';
    return;
  }
  const f = d.field;
  const total = d.undetermined.total;
  const pct = (n: number) => `${((n / total) * 100).toFixed(1)}%`;
  const fracLabel = f.request.mode === 'threshold' ? 'fraction range' : 'Q range';
  const cells: Array<{ k: string; v: string; cls?: string }> = [
    { k: 'support', v: `${minMax(f.support)}`, cls: 'ok' },
    { k: 'coverage', v: `${(minMaxF(f.coverage))}`, cls: 'ok' },
    { k: 'no evidence', v: `${d.undetermined.noSupport} (${pct(d.undetermined.noSupport)})`, cls: d.undetermined.noSupport > 0 ? 'bad' : '' },
    { k: 'low coverage', v: `${d.undetermined.lowCoverage} (${pct(d.undetermined.lowCoverage)})`, cls: d.undetermined.lowCoverage > 0 ? 'warn' : '' },
    { k: fracLabel, v: `${fmt(f.scalarRange.min)} – ${fmt(f.scalarRange.max)}` },
    { k: 'triangles', v: `${d.iso.evidencedTriangles} + ${d.iso.undeterminedTriangles} undet.` },
  ];
  els.summaryStats.innerHTML = cells
    .map((c) => `<div class="stat ${c.cls ?? ''}"><div class="k">${escapeHtml(c.k)}</div><div class="v">${escapeHtml(c.v)}</div></div>`)
    .join('');
}

function renderIntegrity(state: AppState): void {
  const d = state.derived;
  if (!d) {
    els.integrityHost.innerHTML = '';
    return;
  }
  const isoComps = d.isoMeshComponents;
  const gridComps = d.gridComponents;
  const dropped = d.iso.droppedNoEvidenceCells;
  const rows: string[] = [];
  rows.push(row2('iso mesh components', String(isoComps.count)));
  rows.push(row2('valid-region components', String(gridComps.count)));
  rows.push(row2('cells dropped (no evidence)', String(dropped)));
  rows.push(row2('triangles evidenced', String(d.iso.evidencedTriangles)));
  rows.push(row2('triangles undetermined', String(d.iso.undeterminedTriangles)));

  let verdict = '';
  if (d.deletion?.applied) {
    if (gridComps.count >= 2) {
      verdict = `<div class="banner ok" style="background:#14261a;border:1px solid #2f4a2a;color:#b6e39a">Deletion severed the valid region into ${gridComps.count} components. No surface bridges the gap (${dropped} cells dropped).</div>`;
    } else {
      verdict = `<div class="banner warn">Deletion applied but the valid region is still one component — check the band spans the full cross-section.</div>`;
    }
  } else if (dropped > 0) {
    verdict = `<div class="banner warn">${dropped} cells dropped for lack of evidence even without a targeted deletion.</div>`;
  } else {
    verdict = `<div class="banner info">No no-evidence cells; the surface is fully evidenced. Components: ${isoComps.count}.</div>`;
  }
  els.integrityHost.innerHTML = `<div class="legend" style="padding:8px">${rows.join('')}</div>${verdict}`;
}

function renderProbe(state: AppState): void {
  const p = state.selected;
  if (!p) {
    els.probeHost.innerHTML = `<p class="tiny">Click inside the volume, or choose a voxel below.</p>`;
    return;
  }
  if (!p.inGrid) {
    els.probeHost.innerHTML = `<div class="banner warn">Outside the grid.</div>`;
    return;
  }
  const missingClass = (missingCount: number) => (missingCount > 0 ? 'bad' : 'ok');
  const statRows: string[] = [];
  statRows.push(`<div class="kv"><span class="k">index</span><span class="v">(${p.ijk.join(', ')})</span></div>`);
  statRows.push(`<div class="kv"><span class="k">support</span><span class="v">${p.support} / ${p.nMembers}</span></div>`);
  statRows.push(`<div class="kv"><span class="k">coverage</span><span class="v">${(p.coverage * 100).toFixed(1)}%</span></div>`);
  statRows.push(`<div class="kv"><span class="k">effective n</span><span class="v">${p.effectiveN.toFixed(2)}</span></div>`);
  statRows.push(`<div class="kv"><span class="k">mean</span><span class="v">${fmt(p.mean)}</span></div>`);
  statRows.push(`<div class="kv"><span class="k">std (sample)</span><span class="v">${fmt(p.std)}</span></div>`);
  statRows.push(`<div class="kv"><span class="k">min / max</span><span class="v">${fmt(p.min)} / ${fmt(p.max)}</span></div>`);
  statRows.push(`<div class="kv"><span class="k">missing</span><span class="v">${p.missingCount} of ${p.members.length}</span></div>`);

  const memberRows = p.members
    .map(
      (m) => `<tr class="${m.missing ? 'missing' : ''}">
        <td>${escapeHtml(m.id)}</td>
        <td class="num">${m.missing ? 'missing' : fmt(m.value)}</td>
        <td class="num">${m.weight}</td>
      </tr>`,
    )
    .join('');

  els.probeHost.innerHTML = `
    <div class="legend" style="padding:8px;margin-bottom:8px">
      <div class="stat ${missingClass(p.missingCount)}" style="margin-bottom:6px">
        <div class="k">voxel (${p.ijk.join(',')})</div>
        <div class="v">${p.support}/${p.nMembers} members</div>
      </div>
      ${statRows.join('')}
    </div>
    <div class="legend" style="padding:8px;margin-bottom:8px">
      <div class="k" style="font-size:9.5px;color:var(--text-faint);text-transform:uppercase;letter-spacing:0.06em;margin-bottom:4px">local distribution of member values</div>
      ${renderPointDist(stripMissing(p.members.map((m) => m.value)))}
    </div>
    <div class="member-scroll">
      <table class="members">
        <thead><tr><th>member</th><th style="text-align:right">value</th><th style="text-align:right">w</th></tr></thead>
        <tbody>${memberRows}</tbody>
      </table>
    </div>`;
}

function stripMissing(values: number[]): number[] {
  return values.filter((v) => Number.isFinite(v));
}

/** A tiny inline SVG histogram + summary stats for the selected voxel's members. */
function renderPointDist(values: number[]): string {
  if (values.length === 0) return `<div class="tiny">No members with data at this voxel.</div>`;
  const n = values.length;
  const mean = values.reduce((a, b) => a + b, 0) / n;
  const sorted = [...values].sort((a, b) => a - b);
  const median = n % 2 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
  const sd = n >= 2 ? Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1)) : 0;
  const lo = sorted[0];
  const hi = sorted[n - 1];
  const span = Math.max(hi - lo, 1e-9);
  const W = 288, H = 52, bins = 20;
  const counts = new Array<number>(bins).fill(0);
  for (const v of values) {
    let b = Math.floor(((v - lo) / span) * bins);
    if (b < 0) b = 0;
    if (b >= bins) b = bins - 1;
    counts[b]++;
  }
  const maxC = Math.max(1, ...counts);
  const barW = W / bins;
  let bars = '';
  for (let i = 0; i < bins; i++) {
    const bh = (counts[i] / maxC) * (H - 6);
    bars += `<rect x="${(i * barW).toFixed(1)}" y="${(H - bh).toFixed(1)}" width="${(barW - 1).toFixed(1)}" height="${bh.toFixed(1)}" fill="#7aa2f7" opacity="0.75"/>`;
  }
  // Median line.
  const medX = ((median - lo) / span) * (W - 2) + 1;
  return `
    <svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" style="display:block">
      ${bars}
      <line x1="${medX.toFixed(1)}" y1="0" x2="${medX.toFixed(1)}" y2="${H}" stroke="#e0af68" stroke-width="1"/>
    </svg>
    <div class="kv"><span class="k">median (amber line)</span><span class="v">${fmt(median)}</span></div>
    <div class="kv"><span class="k">mean / sd</span><span class="v">${fmt(mean)} / ${fmt(sd)}</span></div>
    <div class="kv"><span class="k">min / max</span><span class="v">${fmt(lo)} / ${fmt(hi)}</span></div>
    <div class="kv"><span class="k">n with data</span><span class="v">${n}</span></div>`;
}

function row2(k: string, v: string): string {
  return `<div class="kv"><span class="k">${escapeHtml(k)}</span><span class="v">${escapeHtml(v)}</span></div>`;
}

// ---------- Histogram ----------
const histCanvas = document.createElement('canvas');
histCanvas.className = 'hist';
histCanvas.width = 300;
histCanvas.height = 56;

function drawHistogram(state: AppState): void {
  const d = state.derived;
  if (!d) return;
  // Insert histogram under the summary if not present.
  const host = els.summaryStats;
  if (!histCanvas.isConnected) {
    host.after(histCanvas);
  }
  const ctx = histCanvas.getContext('2d')!;
  const w = histCanvas.width, h = histCanvas.height;
  ctx.clearRect(0, 0, w, h);
  const bins = d.scalarHistogram.bins;
  const maxBin = Math.max(1, ...bins);
  const bw = w / bins.length;
  for (let i = 0; i < bins.length; i++) {
    const bh = (bins[i] / maxBin) * (h - 8);
    const t = bins.length > 1 ? i / (bins.length - 1) : 0;
    ctx.fillStyle = infernoCss(t, 0.85);
    ctx.fillRect(i * bw, h - bh, Math.max(1, bw - 1), bh);
  }
  ctx.strokeStyle = '#232c3d';
  ctx.beginPath();
  ctx.moveTo(0, h - 0.5);
  ctx.lineTo(w, h - 0.5);
  ctx.stroke();
}

// ---------- 2D slice ----------
const sliceCanvas = document.getElementById('sliceCanvas') as HTMLCanvasElement;
function drawSlice(state: AppState): void {
  const d = state.derived;
  if (!d) return;
  const { nx, ny, nz } = state.params;
  const s = state.settings;
  let w = nx, h = ny;
  if (s.sliceAxis === 'x') { w = nz; h = ny; }
  else if (s.sliceAxis === 'y') { w = nx; h = nz; }
  const axisLen = s.sliceAxis === 'x' ? nx : s.sliceAxis === 'y' ? ny : nz;
  const pos = Math.min(1, Math.max(0, s.slicePosition));
  const layer = Math.round(pos * (axisLen - 1));
  const axisIndex = s.sliceAxis === 'x' ? 0 : s.sliceAxis === 'y' ? 1 : 2;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cssW = sliceCanvas.clientWidth || 400;
  const cssH = sliceCanvas.clientHeight || 180;
  sliceCanvas.width = Math.floor(cssW * dpr);
  sliceCanvas.height = Math.floor(cssH * dpr);
  const ctx = sliceCanvas.getContext('2d')!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const pad = 14;
  const cell = Math.max(1, Math.floor(Math.min((cssW - pad * 2) / w, (cssH - pad * 2) / h)));
  const offX = (cssW - cell * w) / 2;
  const offY = (cssH - cell * h) / 2;

  const field = d.field;
  const range = field.scalarRange;
  const span = Math.max(range.max - range.min, 1e-9);

  for (let yy = 0; yy < h; yy++) {
    for (let xx = 0; xx < w; xx++) {
      let i: number, j: number, k: number;
      if (s.sliceAxis === 'z') { i = xx; j = yy; k = layer; }
      else if (s.sliceAxis === 'y') { i = xx; j = layer; k = yy; }
      else { i = layer; j = yy; k = xx; }
      const vox = i + nx * (j + ny * k);
      const val = field.scalar[vox];
      let fill = '#11151d';
      if (!Number.isFinite(val)) {
        fill = '#161a22'; // nodata: near-background, never a colour
      } else if (field.intervalUndetermined[vox] === 1) {
        // Low coverage: hatched amber fill over the value colour.
        fill = '#e0af68';
      } else {
        fill = infernoCss((val - range.min) / span, 1);
      }
      ctx.fillStyle = fill;
      ctx.fillRect(offX + xx * cell, offY + (h - 1 - yy) * cell, cell, cell);
      if (field.intervalUndetermined[vox] === 1 && Number.isFinite(val)) {
        ctx.strokeStyle = 'rgba(20,24,32,0.7)';
        ctx.beginPath();
        ctx.moveTo(offX + xx * cell, offY + (h - 1 - yy) * cell + cell);
        ctx.lineTo(offX + xx * cell + cell, offY + (h - 1 - yy) * cell);
        ctx.stroke();
      }
    }
  }
  ctx.strokeStyle = '#232c3d';
  ctx.strokeRect(offX - 0.5, offY - 0.5, cell * w + 1, cell * h + 1);

  // Mark selected voxel.
  const sel = state.selected;
  if (sel && sel.inGrid && sel.ijk[axisIndex] === layer) {
    const [i, j, k] = sel.ijk;
    let sx = i, sy = j;
    if (s.sliceAxis === 'x') { sx = k; sy = j; }
    else if (s.sliceAxis === 'y') { sx = i; sy = k; }
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(offX + sx * cell - 1, offY + (h - 1 - sy) * cell - 1, cell + 2, cell + 2);
    ctx.lineWidth = 1;
  }

  document.getElementById('sliceLegend')!.innerHTML = `
    <div class="item"><span class="z" style="background:${infernoCss(0.85)}"></span><span>value ∈ [${fmt(range.min)}, ${fmt(range.max)}] via inferno</span></div>
    <div class="item"><span class="z" style="background:#e0af68"></span><span>low coverage / undetermined interval</span></div>
    <div class="item"><span class="z" style="background:#161a22;border:1px solid #232c3d"></span><span>no evidence (support 0)</span></div>
    <div class="item"><span class="z" style="background:transparent;border:1.5px solid #fff"></span><span>selected voxel</span></div>
    <div class="tiny" style="margin-top:4px">slice ${s.sliceAxis} = ${layer} of ${axisLen - 1} · ${w}×${h} cells</div>`;

  // Push the same slice into the 3D plane so the viewport shows real data,
  // not a blank slab. Rows are bottom-up to match PlaneGeometry UVs.
  const rgba = new Uint8Array(w * h * 4);
  for (let yy = 0; yy < h; yy++) {
    for (let xx = 0; xx < w; xx++) {
      let i: number, j: number, k: number;
      if (s.sliceAxis === 'z') { i = xx; j = yy; k = layer; }
      else if (s.sliceAxis === 'y') { i = xx; j = layer; k = yy; }
      else { i = layer; j = yy; k = xx; }
      const vox = i + nx * (j + ny * k);
      const val = field.scalar[vox];
      const row = h - 1 - yy; // flip so +y is up in world space
      const o = (row * w + xx) * 4;
      if (!Number.isFinite(val)) {
        rgba[o] = 22; rgba[o + 1] = 26; rgba[o + 2] = 34; rgba[o + 3] = 230;
      } else {
        const c = rgbAt((val - range.min) / span);
        rgba[o] = c[0]; rgba[o + 1] = c[1]; rgba[o + 2] = c[2];
        rgba[o + 3] = field.intervalUndetermined[vox] === 1 ? 210 : 245;
      }
    }
  }
  view.setSliceTexture(rgba, w, h);
}

// ---------- formatting ----------
function fmt(x: number): string {
  if (!Number.isFinite(x)) return '—';
  const a = Math.abs(x);
  if (a === 0) return '0';
  if (a >= 1000) return x.toFixed(0);
  if (a >= 10) return x.toFixed(2);
  if (a >= 0.1) return x.toFixed(3);
  return x.toExponential(2);
}
function minMax(a: Uint16Array): string {
  let lo = Infinity, hi = -Infinity;
  for (const v of a) { if (v < lo) lo = v; if (v > hi) hi = v; }
  return `${lo}–${hi}`;
}
function minMaxF(a: Float32Array): string {
  let lo = Infinity, hi = -Infinity;
  for (const v of a) { if (!Number.isFinite(v)) continue; if (v < lo) lo = v; if (v > hi) hi = v; }
  return `${(lo * 100).toFixed(0)}–${(hi * 100).toFixed(0)}%`;
}
function escapeHtml(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]!);
}
function rgbAt(t: number): [number, number, number] {
  const [r, g, b] = inferno(t);
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

// ---------- Event wiring ----------
els.rebuild.addEventListener('click', () => {
  // Pass the raw parsed values; the kernel validates and reports errors. (Do not
  // silently clamp here, or an out-of-range entry would be masked as valid.)
  kernel.setScenario({
    scenario: els.scenario.value as ScenarioId,
    nx: parseIntOr(els.nx.value, DEFAULT_PARAMS.nx),
    ny: parseIntOr(els.ny.value, DEFAULT_PARAMS.ny),
    nz: parseIntOr(els.nz.value, DEFAULT_PARAMS.nz),
    nMembers: parseIntOr(els.nMembers.value, DEFAULT_PARAMS.nMembers),
    seed: parseIntOr(els.seed.value, DEFAULT_PARAMS.seed),
    spread: parseFloatOr(els.spread.value, DEFAULT_PARAMS.spread),
  });
});

function parseIntOr(v: string, dflt: number): number {
  const n = Math.round(Number(v));
  return Number.isFinite(n) ? n : dflt;
}
function parseFloatOr(v: string, dflt: number): number {
  const n = Number(v);
  return Number.isFinite(n) ? n : dflt;
}

els.downloadSample.addEventListener('click', () => {
  const sample = makeSampleEnsembleJSON();
  const blob = new Blob([JSON.stringify(sample, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'ensemble-example.json';
  a.click();
  URL.revokeObjectURL(url);
});

els.importFile.addEventListener('change', async () => {
  const file = els.importFile.files?.[0];
  if (!file) return;
  try {
    const text = await file.text();
    kernel.loadEnsemble(text);
  } catch (err) {
    els.importNote.innerHTML = `<span style="color:#f7a6b4">Import failed:</span> ${escapeHtml(err instanceof Error ? err.message : String(err))}`;
  }
  els.importFile.value = '';
});

/** Build a tiny, explicit example file demonstrating nulls and weights. */
function makeSampleEnsembleJSON(): unknown {
  const nx = 3, ny = 2, nz = 2;
  const nv = nx * ny * nz;
  const members = [];
  for (let m = 0; m < 4; m++) {
    const values: Array<number | null> = [];
    for (let v = 0; v < nv; v++) {
      // One member missing a slice, to demonstrate explicit nulls.
      if (m === 2 && Math.floor(v / nx) % ny === 0) values.push(null);
      else values.push(Math.round((10 + v * 0.5 + m) * 100) / 100);
    }
    members.push({ id: `m${m + 1}`, label: `member ${m + 1}`, weight: m === 0 ? 2 : 1, values });
  }
  return {
    shape: { nx, ny, nz, spacing: { x: 1, y: 1, z: 1 } },
    members,
    source: 'example hand-authored ensemble',
  };
}

els.modeSeg.addEventListener('click', (e) => {
  const t = (e.target as HTMLElement).closest('button');
  if (!t?.dataset.mode) return;
  const mode = t.dataset.mode as 'quantile' | 'threshold';
  // The isosurface marches on the displayed scalar, whose meaning and range
  // depend on the mode: a member-value contour vs a fraction contour in [0,1].
  // Reset the iso level to a sensible default for the new mode.
  const d = lastState?.derived;
  const nextIso = mode === 'threshold' ? 0.5 : d ? (d.field.scalarRange.min + d.field.scalarRange.max) / 2 : 15;
  kernel.setSettings({ mode, isoValue: round2(nextIso) });
});
els.sideSeg.addEventListener('click', (e) => {
  const t = (e.target as HTMLElement).closest('button');
  if (!t?.dataset.side) return;
  kernel.setSettings({ side: t.dataset.side as 'above' | 'below' });
});

const liveInputs: Array<[HTMLInputElement, (v: string) => void]> = [
  [els.quantile, (v) => kernel.setSettings({ quantile: Number(v) })],
  [els.threshold, (v) => kernel.setSettings({ threshold: Number(v) })],
  [els.qLo, (v) => kernel.setSettings({ lowerQuantile: Number(v) })],
  [els.qHi, (v) => kernel.setSettings({ upperQuantile: Number(v) })],
  [els.minCoverage, (v) => kernel.setSettings({ minCoverage: Number(v) })],
  [els.minSupport, (v) => kernel.setSettings({ minSupport: Number(v) })],
  [els.hardFloor, (v) => kernel.setSettings({ hardFloor: Number(v) })],
  [els.isoValue, (v) => kernel.setSettings({ isoValue: Number(v) })],
  [els.slicePosition, (v) => kernel.setSettings({ slicePosition: Number(v) })],
];
for (const [el, fn] of liveInputs) {
  el.addEventListener('input', () => fn(el.type === 'checkbox' ? String((el as HTMLInputElement).checked) : el.value));
}

els.opacityMode.addEventListener('change', () => kernel.setSettings({ opacityMode: els.opacityMode.value as OpacityMode }));
els.sliceAxis.addEventListener('change', () => kernel.setSettings({ sliceAxis: els.sliceAxis.value as 'x' | 'y' | 'z' }));
for (const [id, key] of [
  ['showIso', 'showIso'],
  ['showUndetermined', 'showUndetermined'],
  ['showSlice', 'showSlice'],
] as const) {
  const el = $(id) as HTMLInputElement;
  el.addEventListener('change', () => kernel.setSettings({ [key]: el.checked } as Partial<ViewSettings>));
}
els.showVolume.addEventListener('change', () => kernel.setSettings({ showVolume: els.showVolume.checked }));

els.applyDeletion.addEventListener('click', () => {
  const nx = lastState?.params.nx ?? 24;
  kernel.setDeletion({
    member: clampInt(els.delMember.value, 1, lastState?.params.nMembers ?? 40, 1) - 1,
    x0: clampInt(els.delX0.value, 0, nx - 1, 0),
    x1: clampInt(els.delX1.value, 1, nx, nx),
    applied: true,
  });
  updateDeletionNote();
});
els.clearDeletion.addEventListener('click', () => {
  kernel.setDeletion(null);
  updateDeletionNote();
});

els.applyDeletionAll.addEventListener('click', () => {
  const nx = lastState?.params.nx ?? 24;
  kernel.setDeletionAllMembers({
    x0: clampInt(els.delX0.value, 0, nx - 1, 0),
    x1: clampInt(els.delX1.value, 1, nx, nx),
    applied: true,
  });
  updateDeletionNote();
});

els.outBandMode.addEventListener('change', () => {
  els.outBandRow.style.display = els.outBandMode.value === 'band' ? 'grid' : 'none';
});

els.applyOutlier.addEventListener('click', () => {
  const nx = lastState?.params.nx ?? 24;
  const member = clampInt(els.outMember.value, 1, lastState?.params.nMembers ?? 40, 1) - 1;
  const offset = clampFloat(els.outOffset.value, -50, 50, 30);
  const band =
    els.outBandMode.value === 'band'
      ? {
          x0: clampInt(els.outX0.value, 0, nx - 1, 0),
          x1: clampInt(els.outX1.value, 1, nx, nx),
        }
      : null;
  kernel.setOutlier({ member, offset, band });
  updateOutlierNote();
});
els.clearOutlier.addEventListener('click', () => {
  kernel.setOutlier(null);
  updateOutlierNote();
});

els.setWeight.addEventListener('click', () => {
  const member = clampInt(els.wMember.value, 1, lastState?.params.nMembers ?? 40, 1) - 1;
  const weight = numberOr(els.wValue.value, 1);
  kernel.setMemberWeight(member, weight);
  updateWeightsNote();
});
els.resetWeights.addEventListener('click', () => {
  kernel.resetWeights();
  updateWeightsNote();
});

function updateOutlierNote(): void {
  const o = lastState?.derived?.outlier;
  if (o) {
    const where = o.band ? `x∈[${o.band.x0},${o.band.x1})` : 'all x';
    els.outlierNote.innerHTML = `<span style="color:#f7a6b4">Active:</span> member ${o.member + 1} shifted by ${o.offset > 0 ? '+' : ''}${o.offset} (${where}), still present.`;
  } else {
    els.outlierNote.textContent = 'No outlier active.';
  }
}

function updateWeightsNote(): void {
  const ws = lastState?.ensemble.members ?? [];
  const nonUnit = ws.filter((m) => m.weight !== 1).length;
  if (nonUnit === 0) {
    els.weightsNote.textContent = 'All weights = 1.';
  } else {
    const ranges = ws.map((m) => m.weight);
    els.weightsNote.innerHTML = `<span style="color:#e0af68">Active:</span> ${nonUnit} member(s) reweighted; weight range ${Math.min(...ranges).toFixed(2)}–${Math.max(...ranges).toFixed(2)}.`;
  }
}

function numberOr(v: string, dflt: number): number {
  const n = Number(v);
  return Number.isFinite(n) ? n : dflt;
}
function round2(x: number): number {
  return Math.round(x * 100) / 100;
}

function updateDeletionNote(): void {
  const d = lastState?.derived?.deletion;
  if (d?.applied && d.member === -1) {
    els.deletionNote.innerHTML = `<span style="color:#f7a6b4">Active:</span> ALL members, x ∈ [${d.x0}, ${d.x1}) — no evidence in the band.`;
  } else if (d?.applied) {
    els.deletionNote.innerHTML = `<span style="color:#f7a6b4">Active:</span> member ${d.member + 1}, x ∈ [${d.x0}, ${d.x1}).`;
  } else {
    els.deletionNote.textContent = 'No deletion active.';
  }
}

els.pickBtn.addEventListener('click', () => {
  kernel.selectIndex(
    clampInt(els.pickI.value, 0, lastState?.params.nx ?? 24, 0),
    clampInt(els.pickJ.value, 0, lastState?.params.ny ?? 24, 0),
    clampInt(els.pickK.value, 0, lastState?.params.nz ?? 24, 0),
  );
});

// Click-to-inspect on the viewport.
let pointerDown: { x: number; y: number } | null = null;
viewportEl.addEventListener('pointerdown', (e) => {
  pointerDown = { x: e.clientX, y: e.clientY };
});
viewportEl.addEventListener('pointerup', (e) => {
  if (!pointerDown) return;
  const moved = Math.hypot(e.clientX - pointerDown.x, e.clientY - pointerDown.y);
  pointerDown = null;
  if (moved > 4) return; // treat as orbit, not a click
  const hit = view.pickVoxel(e.clientX, e.clientY);
  if (!hit) return;
  const [ix, iy, iz] = voxelCentre(lastState!.ensemble.shape, hit.voxel);
  kernel.selectAtPoint({ x: ix, y: iy, z: iz });
});

function clampInt(v: string, lo: number, hi: number, dflt: number): number {
  const n = Math.round(Number(v));
  if (!Number.isFinite(n)) return dflt;
  return Math.min(hi, Math.max(lo, n));
}
function clampFloat(v: string, lo: number, hi: number, dflt: number): number {
  const n = Number(v);
  if (!Number.isFinite(n)) return dflt;
  return Math.min(hi, Math.max(lo, n));
}

// ---------- Boot ----------
kernel.subscribe((state) => {
  renderAll(state);
  updateDeletionNote();
  updateOutlierNote();
  updateWeightsNote();
});

// Ensure the viewport sizes on first layout and on side-panel scroll.
const ro = new ResizeObserver(() => {
  view.resize();
  if (lastState) drawSlice(lastState);
});
ro.observe(viewportEl);

window.addEventListener('beforeunload', () => view.dispose());
