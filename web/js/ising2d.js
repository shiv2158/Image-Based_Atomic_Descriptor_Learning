// Interactive Extended 2D Ising / J1-J2 / Anisotropic / Kawasaki Engine + Live STM & Descriptor Maps
import { setupHiDPI } from './hidpi.js';

// Precompute exact 12-motif D4-reduced nearest-neighbor physics codebook LUT (matches Notebook 1)
function buildPhysicsNNLUT() {
  const transforms4 = (v) => {
    const rots = [];
    for (let i = 0; i < 4; i++) {
      rots.push(`${v[i]}${v[(i + 1) % 4]}${v[(i + 2) % 4]}${v[(i + 3) % 4]}`);
    }
    const r = [v[0], v[3], v[2], v[1]];
    for (let i = 0; i < 4; i++) {
      rots.push(`${r[i]}${r[(i + 1) % 4]}${r[(i + 2) % 4]}${r[(i + 3) % 4]}`);
    }
    return rots;
  };
  const reps = [];
  for (const c of [0, 1]) {
    const s = new Set();
    for (let m = 0; m < 16; m++) {
      const nbs = [(m >> 3) & 1, (m >> 2) & 1, (m >> 1) & 1, m & 1];
      const canon = transforms4(nbs).sort()[0];
      s.add(`${c}:${canon}`);
    }
    reps.push(...Array.from(s).sort());
  }
  const map = new Map(reps.map((k, i) => [k, i]));
  const lut = new Int8Array(32);
  for (let c = 0; c <= 1; c++) {
    for (let m = 0; m < 16; m++) {
      const nbs = [(m >> 3) & 1, (m >> 2) & 1, (m >> 1) & 1, m & 1];
      const canon = transforms4(nbs).sort()[0];
      lut[(c << 4) | m] = map.get(`${c}:${canon}`);
    }
  }
  return lut;
}

const NN_LUT = buildPhysicsNNLUT();

// 12-color perceptually distinct palette for local descriptor motifs
export const MOTIF_PALETTE = [
  '#1e3a8a', '#2563eb', '#0284c7', '#06b6d4', '#14b8a6', '#10b981',
  '#f59e0b', '#f97316', '#ef4444', '#ec4899', '#a855f7', '#6366f1',
];

function gaussianRand() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

export class IsingMicroscopyLab {
  constructor(canvasSpin, canvasSTM, canvasDesc, onChange) {
    this.canvasSpin = canvasSpin;
    this.canvasSTM = canvasSTM;
    this.canvasDesc = canvasDesc;
    this.onChange = onChange;

    this.L = 24;
    this.dynamics = 'glauber'; // 'glauber' | 'kawasaki'
    this.T = 1.55;
    this.Jx = 1.0;
    this.Jy = 1.0;
    this.J2 = -0.60;
    this.h = 0.0;
    this.xSe = 0.45;
    this.w0 = 0.55;

    // STM imaging parameters
    this.stmBlur = 1.25;
    this.stmNoise = 0.12;
    this.stmDrift = 0.12;
    this.descMode = 'adaptive'; // 'adaptive' | 'physics_nn'

    this.spins = new Int8Array(this.L * this.L);
    this.stmPixels = null;
    this.stmSize = 0;
    this.historyNN = [];
    this.historyNNN = [];
    this.maxHistory = 140;

    this._dragging = false;
    this._lastCell = -1;
    this.loadRegime('j1j2');
    this._bindPointer();
  }

  setSize(L) {
    this.L = L;
    this.spins = new Int8Array(L * L);
    this.randomize();
  }

  loadRegime(name) {
    if (name === 'fesete') {
      this.dynamics = 'kawasaki';
      this.xSe = 0.45;
      this.w0 = 0.55;
      this.Jx = 1.0;
      this.Jy = 1.0;
      this.J2 = 0.0;
      this.T = 1.8;
      this.h = 0.0;
    } else if (name === 'ising2d') {
      this.dynamics = 'glauber';
      this.T = 2.27;
      this.Jx = 1.0;
      this.Jy = 1.0;
      this.J2 = 0.0;
      this.h = 0.0;
    } else if (name === 'j1j2') {
      this.dynamics = 'glauber';
      this.T = 1.35;
      this.Jx = 1.0;
      this.Jy = 1.0;
      this.J2 = -0.65;
      this.h = 0.0;
    } else if (name === 'anisotropic') {
      this.dynamics = 'glauber';
      this.T = 1.40;
      this.Jx = 1.0;
      this.Jy = 0.15;
      this.J2 = 0.0;
      this.h = 0.0;
    }
    this.randomize();
    this.stepSweeps(25);
  }

  randomize() {
    const { L, spins, dynamics, xSe } = this;
    const N = L * L;
    if (dynamics === 'kawasaki') {
      const nUp = Math.round(xSe * N);
      for (let i = 0; i < N; i++) spins[i] = i < nUp ? 1 : -1;
      for (let i = N - 1; i > 0; i--) {
        const j = (Math.random() * (i + 1)) | 0;
        const tmp = spins[i];
        spins[i] = spins[j];
        spins[j] = tmp;
      }
    } else {
      for (let i = 0; i < N; i++) spins[i] = Math.random() < 0.5 ? 1 : -1;
    }
    this.historyNN = [];
    this.historyNNN = [];
    this._recordAndRender();
  }

  _siteEnergyKawasaki(r, c) {
    const { L, spins, w0, J2 } = this;
    const s = spins[r * L + c];
    const up = spins[((r - 1 + L) % L) * L + c];
    const dn = spins[((r + 1) % L) * L + c];
    const lf = spins[r * L + ((c - 1 + L) % L)];
    const rt = spins[r * L + ((c + 1) % L)];
    let unlike = (s !== up ? 1 : 0) + (s !== dn ? 1 : 0) + (s !== lf ? 1 : 0) + (s !== rt ? 1 : 0);
    let e = w0 * unlike;
    if (Math.abs(J2) > 1e-6) {
      const ul = spins[((r - 1 + L) % L) * L + ((c - 1 + L) % L)];
      const ur = spins[((r - 1 + L) % L) * L + ((c + 1) % L)];
      const dl = spins[((r + 1) % L) * L + ((c - 1 + L) % L)];
      const dr = spins[((r + 1) % L) * L + ((c + 1) % L)];
      const diagUnlike = (s !== ul ? 1 : 0) + (s !== ur ? 1 : 0) + (s !== dl ? 1 : 0) + (s !== dr ? 1 : 0);
      e += (-J2) * diagUnlike;
    }
    return e;
  }

  stepSweeps(nSweeps = 1) {
    const { L, spins, dynamics, T, Jx, Jy, J2, h } = this;
    const N = L * L;
    const invT = 1.0 / Math.max(T, 0.05);

    if (dynamics === 'kawasaki') {
      for (let sw = 0; sw < nSweeps; sw++) {
        for (let k = 0; k < N; k++) {
          const r1 = (Math.random() * L) | 0;
          const c1 = (Math.random() * L) | 0;
          const r2 = (Math.random() * L) | 0;
          const c2 = (Math.random() * L) | 0;
          const i1 = r1 * L + c1;
          const i2 = r2 * L + c2;
          if (spins[i1] === spins[i2]) continue;
          const before = this._siteEnergyKawasaki(r1, c1) + this._siteEnergyKawasaki(r2, c2);
          const tmp = spins[i1];
          spins[i1] = spins[i2];
          spins[i2] = tmp;
          const after = this._siteEnergyKawasaki(r1, c1) + this._siteEnergyKawasaki(r2, c2);
          const dE = after - before;
          if (dE > 0 && Math.random() >= Math.exp(-dE)) {
            spins[i2] = spins[i1];
            spins[i1] = tmp;
          }
        }
      }
    } else {
      for (let sw = 0; sw < nSweeps; sw++) {
        for (let k = 0; k < N; k++) {
          const r = (Math.random() * L) | 0;
          const c = (Math.random() * L) | 0;
          const idx = r * L + c;
          const rm = (r - 1 + L) % L;
          const rp = (r + 1) % L;
          const cm = (c - 1 + L) % L;
          const cp = (c + 1) % L;

          let field =
            Jx * (spins[r * L + cm] + spins[r * L + cp]) +
            Jy * (spins[rm * L + c] + spins[rp * L + c]) +
            h;
          if (Math.abs(J2) > 1e-6) {
            field +=
              J2 * (spins[rm * L + cm] + spins[rm * L + cp] + spins[rp * L + cm] + spins[rp * L + cp]);
          }
          const dE = 2.0 * spins[idx] * field;
          if (dE <= 0 || Math.random() < Math.exp(-dE * invT)) {
            spins[idx] = -spins[idx];
          }
        }
      }
    }
    this._recordAndRender();
  }

  _computeDiagnostics() {
    const { L, spins, dynamics, Jx, Jy, J2, h, stmNoise } = this;
    const N = L * L;
    let sumX = 0, sumY = 0, sumD = 0, sumM = 0;
    const physIdx = new Int8Array(N);
    const adaptIdx = new Int8Array(N);
    const physHist = new Float64Array(12);
    const adaptHist = new Float64Array(12);

    // Simulate noisy local atomic contrast for adaptive descriptor (mimics denoised STM observation)
    const obs = new Float32Array(N);
    const effNoise = stmNoise * 0.65; // after Noise2Self denoising (~35% residual noise floor)
    for (let i = 0; i < N; i++) {
      obs[i] = spins[i] + gaussianRand() * effNoise;
    }

    for (let r = 0; r < L; r++) {
      const rm = (r - 1 + L) % L;
      const rp = (r + 1) % L;
      for (let c = 0; c < L; c++) {
        const cm = (c - 1 + L) % L;
        const cp = (c + 1) % L;
        const idx = r * L + c;
        const s = spins[idx];
        sumM += s;
        sumX += s * spins[r * L + cp];
        sumY += s * spins[rp * L + c];
        sumD += 0.5 * s * (spins[rp * L + cp] + spins[rp * L + cm]);

        // 1. Exact 12-motif NN physics codebook
        const b = s > 0 ? 1 : 0;
        const bn = spins[rm * L + c] > 0 ? 1 : 0;
        const be = spins[r * L + cp] > 0 ? 1 : 0;
        const bs = spins[rp * L + c] > 0 ? 1 : 0;
        const bw = spins[r * L + cm] > 0 ? 1 : 0;
        const pCode = NN_LUT[(b << 4) | (bn << 3) | (be << 2) | (bs << 1) | bw];
        physIdx[idx] = pCode;
        physHist[pCode] += 1 / N;

        // 2. Live multi-scale symmetry-adaptive descriptor (sees NN + NNN diagonal + directional anisotropy!)
        const oc = obs[idx];
        const cx = 0.5 * oc * (obs[r * L + cm] + obs[r * L + cp]);
        const cy = 0.5 * oc * (obs[rm * L + c] + obs[rp * L + c]);
        const cd = 0.25 * oc * (obs[rm * L + cm] + obs[rm * L + cp] + obs[rp * L + cm] + obs[rp * L + cp]);
        const nnMean = 0.5 * (cx + cy);
        const aniso = cx - cy;

        // Quantize (center sign, NN alignment, NNN diagonal alignment, directional anisotropy) -> 12 rich motifs
        let aCode = 0;
        if (Math.abs(aniso) > 0.75) {
          // Strong horizontal vs vertical chain motif (distinguished when D4 -> D2!)
          aCode = aniso > 0 ? (oc > 0 ? 8 : 9) : (oc > 0 ? 10 : 11);
        } else if (cd < -0.35 && Math.abs(nnMean) < 0.55) {
          // Frustrated / collinear stripe motif (J2 < 0!) — completely missed by NN physics codebook!
          aCode = oc > 0 ? 6 : 7;
        } else if (nnMean > 0.45) {
          // Ferromagnetic interior domain
          aCode = oc > 0 ? 0 : 1;
        } else if (nnMean < -0.45) {
          // Antiferromagnetic checkerboard motif
          aCode = oc > 0 ? 2 : 3;
        } else {
          // Domain wall / interface / mixed motif
          aCode = oc > 0 ? 4 : 5;
        }
        adaptIdx[idx] = aCode;
        adaptHist[aCode] += 1 / N;
      }
    }

    const corrX = sumX / N;
    const corrY = sumY / N;
    const corrNN = 0.5 * (corrX + corrY);
    const corrNNN = sumD / N;
    const mag = sumM / N;
    const anisoDelta = Math.abs(corrX - corrY);

    // Live symmetry inference readout mirroring src/symmetry.py
    let discoveredSym = 'Square (4-way + Color Swap)';
    const isAniso = anisoDelta > 0.16;
    const breaksZ2 = dynamics === 'kawasaki' ? Math.abs(mag) > 0.05 : (Math.abs(h) > 0.04 || Math.abs(mag) > 0.25);
    if (isAniso) {
      discoveredSym = breaksZ2 ? 'Stretched (2-way)' : 'Stretched (2-way + Swap)';
    } else {
      discoveredSym = breaksZ2 ? 'Square (4-way)' : 'Square (4-way + Swap)';
    }

    // Statistical distance from random 50/50 baseline for physics NN codebook
    const randNN = [0.03125, 0.125, 0.125, 0.0625, 0.125, 0.03125, 0.03125, 0.125, 0.125, 0.0625, 0.125, 0.03125];
    let bc = 0;
    for (let i = 0; i < 12; i++) bc += Math.sqrt(physHist[i] * randNN[i]);
    const statDistRand = Math.acos(Math.min(1, Math.max(0, bc)));

    return {
      descMode: this.descMode,
      dynamics: this.dynamics,
      mag,
      seFrac: 0.5 * (mag + 1),
      corrX,
      corrY,
      corrNN,
      corrNNN,
      anisoDelta,
      discoveredSym,
      statDistRand,
      physIdx,
      adaptIdx,
      physHist: Array.from(physHist),
      adaptHist: Array.from(adaptHist),
      historyNN: this.historyNN,
      historyNNN: this.historyNNN,
    };
  }

  _recordAndRender() {
    const diag = this._computeDiagnostics();
    this.historyNN.push(diag.corrNN);
    this.historyNNN.push(diag.corrNNN);
    if (this.historyNN.length > this.maxHistory) {
      this.historyNN.shift();
      this.historyNNN.shift();
    }
    this.renderAll(diag);
    if (this.onChange) this.onChange(diag);
  }

  renderAll(diag = null) {
    const d = diag || this._computeDiagnostics();
    this._renderSpins();
    this._renderSTM();
    this._renderDescriptorMap(d);
  }

  _renderSpins() {
    const { L, spins } = this;
    const { ctx, w, h } = setupHiDPI(this.canvasSpin);
    const cell = w / L;
    ctx.fillStyle = '#090f1d';
    ctx.fillRect(0, 0, w, h);

    for (let r = 0; r < L; r++) {
      for (let c = 0; c < L; c++) {
        const s = spins[r * L + c];
        const pad = Math.max(0.5, cell * 0.05);
        ctx.fillStyle = s > 0 ? '#d97706' : '#0284c7';
        ctx.fillRect(c * cell + pad, r * cell + pad, cell - 2 * pad, cell - 2 * pad);
      }
    }
  }

  _renderSTM() {
    const { L, spins, stmBlur, stmNoise, stmDrift } = this;
    const { ctx, w, h } = setupHiDPI(this.canvasSTM);
    const pitch = 6;
    const S = L * pitch;
    const img = new Float32Array(S * S);

    // Stamp blurred Gaussian atoms onto S x S offscreen grid (exact synthetic STM!)
    const sig = Math.max(0.6, stmBlur * (pitch / 8.0));
    const rad = Math.ceil(3.0 * sig);
    const inv2s2 = 1.0 / (2.0 * sig * sig);
    const off = (pitch - 1) * 0.5;

    for (let r = 0; r < L; r++) {
      const yc = r * pitch + off;
      const yMin = Math.max(0, Math.floor(yc - rad));
      const yMax = Math.min(S - 1, Math.ceil(yc + rad));
      for (let c = 0; c < L; c++) {
        const amp = (spins[r * L + c] > 0 ? 1.25 : 0.68) * (1.0 + 0.03 * gaussianRand());
        const xc = c * pitch + off;
        const xMin = Math.max(0, Math.floor(xc - rad));
        const xMax = Math.min(S - 1, Math.ceil(xc + rad));
        for (let y = yMin; y <= yMax; y++) {
          const dy2 = (y - yc) * (y - yc);
          const rowOff = y * S;
          for (let x = xMin; x <= xMax; x++) {
            const dx = x - xc;
            img[rowOff + x] += amp * Math.exp(-(dx * dx + dy2) * inv2s2);
          }
        }
      }
    }

    // Add slow background drift + sensor noise, then normalize [0, 1]
    let vmin = Infinity, vmax = -Infinity;
    for (let y = 0; y < S; y++) {
      const driftY = 0.7 * Math.cos((2 * Math.PI * y / S) * 0.8);
      const rowOff = y * S;
      for (let x = 0; x < S; x++) {
        const drift = stmDrift * (Math.sin((2 * Math.PI * x / S) * 1.1) + driftY);
        const val = img[rowOff + x] + drift + stmNoise * gaussianRand();
        img[rowOff + x] = val;
        if (val < vmin) vmin = val;
        if (val > vmax) vmax = val;
      }
    }

    // Render using STM afmhot-inspired warm grayscale onto offscreen ImageData
    const offCanvas = document.createElement('canvas');
    offCanvas.width = S;
    offCanvas.height = S;
    const octx = offCanvas.getContext('2d');
    const idata = octx.createImageData(S, S);
    const data = idata.data;
    const span = vmax > vmin ? vmax - vmin : 1.0;

    for (let i = 0; i < S * S; i++) {
      const t = Math.max(0, Math.min(1, (img[i] - vmin) / span));
      // Warm STM afmhot ramp
      const rC = Math.min(255, Math.floor(255 * Math.min(1, t * 2.0)));
      const gC = Math.min(255, Math.floor(255 * Math.max(0, Math.min(1, (t - 0.25) * 2.0))));
      const bC = Math.min(255, Math.floor(255 * Math.max(0, (t - 0.55) * 2.2)));
      const p = i * 4;
      data[p] = rC;
      data[p + 1] = gC;
      data[p + 2] = bC;
      data[p + 3] = 255;
    }
    octx.putImageData(idata, 0, 0);

    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(offCanvas, 0, 0, w, h);
  }

  _renderDescriptorMap(diag) {
    const { L, descMode } = this;
    const { ctx, w, h } = setupHiDPI(this.canvasDesc);
    const cell = w / L;
    const idxArr = descMode === 'physics_nn' ? diag.physIdx : diag.adaptIdx;

    ctx.fillStyle = '#090f1d';
    ctx.fillRect(0, 0, w, h);
    for (let r = 0; r < L; r++) {
      for (let c = 0; c < L; c++) {
        const code = idxArr[r * L + c];
        ctx.fillStyle = MOTIF_PALETTE[code % MOTIF_PALETTE.length];
        ctx.fillRect(c * cell + 0.5, r * cell + 0.5, cell - 1, cell - 1);
      }
    }
  }

  _bindPointer() {
    const flipAt = (ev) => {
      const rect = this.canvasSpin.getBoundingClientRect();
      const c = Math.max(0, Math.min(this.L - 1, Math.floor(((ev.clientX - rect.left) / rect.width) * this.L)));
      const r = Math.max(0, Math.min(this.L - 1, Math.floor(((ev.clientY - rect.top) / rect.height) * this.L)));
      const idx = r * this.L + c;
      if (idx === this._lastCell) return;
      this._lastCell = idx;
      this.spins[idx] = -this.spins[idx];
      this._recordAndRender();
    };
    this.canvasSpin.addEventListener('pointerdown', (ev) => {
      this._dragging = true;
      this._lastCell = -1;
      this.canvasSpin.setPointerCapture(ev.pointerId);
      flipAt(ev);
    });
    this.canvasSpin.addEventListener('pointermove', (ev) => {
      if (this._dragging) flipAt(ev);
    });
    const end = () => {
      this._dragging = false;
      this._lastCell = -1;
    };
    this.canvasSpin.addEventListener('pointerup', end);
    this.canvasSpin.addEventListener('pointercancel', end);
  }
}
