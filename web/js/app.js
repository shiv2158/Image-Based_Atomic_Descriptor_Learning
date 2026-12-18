// Microscopy Hackathon 2026 — Problem 2.6 Interactive Descriptor Lab
import { setupHiDPI } from './hidpi.js';
import { IsingMicroscopyLab, MOTIF_PALETTE } from './ising2d.js';

const EVENT_COLORS = ['#e2e8f0', '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'];
const SERIES_COLORS = {
  physics_oracle: '#94a3b8',
  physics_nn: '#94a3b8',
  kmeans_nb1: '#f97316',
  wavelet: '#14b8a6',
  hardcoded_d4: '#a855f7',
  rvae: '#ec4899',
  ours_sym_vq: '#38bdf8',
};
const PRETTY_METHOD = {
  physics_nn: '4-Neighbor Baseline',
  physics_oracle: '4-Neighbor Baseline',
  kmeans_nb1: 'Pixel Clustering (K-Means)',
  wavelet: 'Wavelet Filter Bank (Non-AI)',
  hardcoded_d4: 'Hardcoded-Square Model',
  rvae: 'Angle-Predicting Model (rVAE)',
  vicreg_subblock: 'Contrastive Baseline (VICReg)',
  ours_sym_vq: 'Symmetry-Adaptive Model (Ours)',
  reference: 'Ground-Truth Reference (Oracle)',
  physics_rules: 'Physics Rules Baseline',
  kmeans_nb2: 'Patch Clustering (K-Means)',
  autoencoder_nb2: 'Conv Autoencoder Baseline',
  ours_st: 'Self-Supervised Movie Model (Ours)',
};

const PRETTY_SYM_TITLE = {
  fesete_kawasaki: 'Oil & Water Alloy (45/55)',
  ising_2d_sym: 'Square Grid (Color-Balanced)',
  j1_j2_frustrated: 'Zebra Stripes (Diagonal Push)',
  anisotropic: 'Stretched Lines (Directional)',
  triangular_c6: 'Honeycomb / Triangular Grid',
  rotated_25deg: 'Tilted 25° Camera Scan',
};

const PRETTY_SYM_GROUP = {
  'D4': 'Square (4-way)',
  'D4 x Z2': 'Square (4-way + Swap)',
  'D2 x Z2': 'Stretched (2-way + Swap)',
  'D6 x Z2': 'Hexagonal (6-way + Swap)',
  'D6': 'Hexagonal (6-way)',
  'D4 (fixed)': 'Hardcoded Square',
};

function fmtSym(s) {
  return PRETTY_SYM_GROUP[s] || s;
}

const PCA_COLORS = ['#38bdf8', '#10b981', '#f59e0b', '#f43f5e', '#a855f7'];

function renderMath(root = document.body) {
  if (typeof window.renderMathInElement === 'function') {
    window.renderMathInElement(root, {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '$', right: '$', display: false },
      ],
      throwOnError: false,
    });
  }
}

// ---------------------------------------------------------------------------
// Generic HiDPI Canvas Plotters (Responsive Multi-Row Legends, Crisp Axes)
// ---------------------------------------------------------------------------

function layoutWrappedLegend(ctx, items, xStart, maxX, yStart = 12, rowHeight = 14) {
  ctx.font = '600 10px Inter, system-ui, sans-serif';
  let x = xStart;
  let y = yStart;
  const placed = [];
  for (const item of items) {
    if (!item.label) continue;
    const itemW = 16 + ctx.measureText(item.label).width + 12;
    if (x > xStart && x + itemW > maxX) {
      x = xStart;
      y += rowHeight;
    }
    placed.push({ ...item, lx: x, ly: y });
    x += itemW;
  }
  const legendBottom = placed.length > 0 ? y + 10 : 12;
  return { placed, legendBottom };
}

function plotLines(
  canvas,
  seriesList,
  { xLabel = '', vLine = null, hLine = null, xFmt = (v) => v.toFixed(2), yFmt = (v) => v.toFixed(2) } = {}
) {
  const { ctx, w, h } = setupHiDPI(canvas);
  ctx.fillStyle = '#090f1d';
  ctx.fillRect(0, 0, w, h);

  const legendInfo = layoutWrappedLegend(ctx, seriesList, 48, w - 12, 13, 14);
  const pad = { l: 48, r: 16, t: Math.max(24, legendInfo.legendBottom + 4), b: 34 };

  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
  for (const s of seriesList) {
    for (let i = 0; i < s.x.length; i++) {
      if (s.x[i] < xMin) xMin = s.x[i];
      if (s.x[i] > xMax) xMax = s.x[i];
      if (s.y[i] < yMin) yMin = s.y[i];
      if (s.y[i] > yMax) yMax = s.y[i];
    }
  }
  if (hLine !== null) {
    yMin = Math.min(yMin, hLine.y);
    yMax = Math.max(yMax, hLine.y);
  }
  if (!isFinite(xMin) || !isFinite(yMin)) return;
  yMin = Math.min(0, yMin);
  const ySpan = (yMax - yMin) || 1;
  yMax += ySpan * 0.12;

  const mx = (v) => pad.l + ((v - xMin) / (xMax - xMin || 1)) * (w - pad.l - pad.r);
  const my = (v) => h - pad.b - ((v - yMin) / (yMax - yMin || 1)) * (h - pad.t - pad.b);

  // Subtle horizontal gridlines
  ctx.strokeStyle = 'rgba(148,163,184,0.12)';
  ctx.lineWidth = 1;
  for (let i = 1; i <= 3; i++) {
    const yv = yMin + (i / 3) * (yMax - yMin);
    ctx.beginPath();
    ctx.moveTo(pad.l, my(yv));
    ctx.lineTo(w - pad.r, my(yv));
    ctx.stroke();
  }

  // Axes
  ctx.strokeStyle = 'rgba(148,163,184,0.3)';
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, h - pad.b);
  ctx.lineTo(w - pad.r, h - pad.b);
  ctx.stroke();

  // Ticks
  ctx.fillStyle = '#94a3b8';
  ctx.font = '10px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'alphabetic';
  for (let i = 0; i <= 4; i++) {
    const xv = xMin + (i / 4) * (xMax - xMin);
    ctx.fillText(xFmt(xv), mx(xv), h - pad.b + 13);
  }
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= 3; i++) {
    const yv = yMin + (i / 3) * (yMax - yMin);
    ctx.fillText(yFmt(yv), pad.l - 6, my(yv));
  }
  ctx.fillStyle = '#cbd5e1';
  ctx.font = '600 10.5px Inter, system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'alphabetic';
  ctx.fillText(xLabel, (pad.l + w - pad.r) * 0.5, h - 6);

  // Vertical reference line (e.g. true w0)
  if (vLine !== null) {
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(248,250,252,0.85)';
    ctx.lineWidth = 1.3;
    const vx = mx(vLine.x);
    ctx.beginPath();
    ctx.moveTo(vx, pad.t);
    ctx.lineTo(vx, h - pad.b);
    ctx.stroke();
    if (vLine.label) {
      ctx.setLineDash([]);
      ctx.font = '600 9.5px Inter, sans-serif';
      const tw = ctx.measureText(vLine.label).width;
      const bx = Math.min(w - pad.r - tw - 8, vx + 4);
      ctx.fillStyle = 'rgba(9,15,29,0.88)';
      ctx.fillRect(bx, pad.t + 2, tw + 6, 14);
      ctx.fillStyle = '#f8fafc';
      ctx.textAlign = 'left';
      ctx.fillText(vLine.label, bx + 3, pad.t + 12);
    }
    ctx.restore();
  }

  // Horizontal threshold line
  if (hLine !== null) {
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = '#f43f5e';
    ctx.lineWidth = 1.4;
    const hy = my(hLine.y);
    ctx.beginPath();
    ctx.moveTo(pad.l, hy);
    ctx.lineTo(w - pad.r, hy);
    ctx.stroke();
    ctx.setLineDash([]);
    const lbl = hLine.label || 'threshold';
    ctx.font = '600 9.5px Inter, sans-serif';
    const tw = ctx.measureText(lbl).width;
    const ly = Math.max(pad.t + 14, hy - 6);
    ctx.fillStyle = 'rgba(9,15,29,0.88)';
    ctx.fillRect(w - pad.r - tw - 8, ly - 10, tw + 6, 13);
    ctx.fillStyle = '#fb7185';
    ctx.textAlign = 'right';
    ctx.fillText(lbl, w - pad.r - 5, ly);
    ctx.restore();
  }

  // Series lines & markers
  for (const s of seriesList) {
    ctx.save();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 2;
    if (s.dash) ctx.setLineDash(s.dash);
    ctx.beginPath();
    for (let i = 0; i < s.x.length; i++) {
      const px = mx(s.x[i]);
      const py = my(s.y[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = s.color;
    for (let i = 0; i < s.x.length; i++) {
      ctx.beginPath();
      ctx.arc(mx(s.x[i]), my(s.y[i]), 2.6, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  // Draw wrapped legend cleanly at top
  ctx.font = '600 10px Inter, system-ui, sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  for (const item of legendInfo.placed) {
    ctx.fillStyle = item.color;
    ctx.fillRect(item.lx, item.ly - 1.5, 11, 3);
    ctx.fillStyle = '#e2e8f0';
    ctx.fillText(item.label, item.lx + 15, item.ly);
  }
}

function plotHistogram(canvas, hist, colors, title, labelStep = 1, labelFmt = (i) => String(i)) {
  const { ctx, w, h } = setupHiDPI(canvas);
  const pad = { l: 38, r: 10, t: 24, b: 24 };
  ctx.fillStyle = '#090f1d';
  ctx.fillRect(0, 0, w, h);

  const n = hist.length;
  const maxV = Math.max(0.25, ...hist) * 1.12;
  const innerW = w - pad.l - pad.r;
  const innerH = h - pad.t - pad.b;
  const bw = innerW / n;
  const gap = bw < 16 ? 1 : 3;

  ctx.fillStyle = '#cbd5e1';
  ctx.font = w < 380 ? '600 10px Inter, system-ui, sans-serif' : '600 11px Inter, system-ui, sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'alphabetic';
  ctx.fillText(title, pad.l, 15, w - pad.l - 8);

  ctx.strokeStyle = 'rgba(148,163,184,0.28)';
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, h - pad.b);
  ctx.lineTo(w - pad.r, h - pad.b);
  ctx.stroke();

  ctx.fillStyle = '#94a3b8';
  ctx.font = '9px ui-monospace, monospace';
  ctx.textAlign = 'right';
  ctx.fillText(`${Math.round(maxV * 100)}%`, pad.l - 4, pad.t + 6);
  ctx.fillText('0%', pad.l - 4, h - pad.b);

  for (let i = 0; i < n; i++) {
    const bh = (hist[i] / maxV) * innerH;
    const x = pad.l + i * bw + gap;
    const barW = Math.max(2, bw - gap * 2);
    const y = h - pad.b - bh;
    ctx.fillStyle = colors[i % colors.length];
    ctx.fillRect(x, y, barW, bh);
    if (i % labelStep === 0) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '9px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(labelFmt(i), x + barW * 0.5, h - 8);
    }
  }
}

function plotPCA(canvas, pca, paramNames) {
  const { ctx, w, h } = setupHiDPI(canvas);
  ctx.fillStyle = '#090f1d';
  ctx.fillRect(0, 0, w, h);

  const legendItems = paramNames.map((name, i) => ({ label: name, color: PCA_COLORS[i % PCA_COLORS.length] }));
  const legendInfo = layoutWrappedLegend(ctx, legendItems, 36, w - 12, 13, 14);
  const pad = { l: 36, r: 16, t: Math.max(26, legendInfo.legendBottom + 4), b: 26 };

  const xs = pca.x, ys = pca.y, ls = pca.label;
  let xMin = Math.min(...xs), xMax = Math.max(...xs);
  let yMin = Math.min(...ys), yMax = Math.max(...ys);
  const xPad = (xMax - xMin || 1) * 0.14;
  const yPad = (yMax - yMin || 1) * 0.14;
  xMin -= xPad; xMax += xPad; yMin -= yPad; yMax += yPad;

  const mx = (v) => pad.l + ((v - xMin) / (xMax - xMin || 1)) * (w - pad.l - pad.r);
  const my = (v) => h - pad.b - ((v - yMin) / (yMax - yMin || 1)) * (h - pad.t - pad.b);

  ctx.strokeStyle = 'rgba(148,163,184,0.25)';
  ctx.strokeRect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);

  ctx.fillStyle = '#94a3b8';
  ctx.font = '600 10px Inter, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('PC 1', (pad.l + w - pad.r) * 0.5, h - 7);

  for (let i = 0; i < xs.length; i++) {
    ctx.fillStyle = PCA_COLORS[ls[i] % PCA_COLORS.length];
    ctx.beginPath();
    ctx.arc(mx(xs[i]), my(ys[i]), 5.4, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#090f1d';
    ctx.lineWidth = 1.1;
    ctx.stroke();
  }

  ctx.font = '600 10px Inter, system-ui, sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  for (const item of legendInfo.placed) {
    ctx.fillStyle = item.color;
    ctx.beginPath();
    ctx.arc(item.lx + 4, item.ly, 3.8, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#e2e8f0';
    ctx.fillText(item.label, item.lx + 12, item.ly);
  }
}

function renderMatrixHeatmap(canvas, mat, mode = 'rdbu', vMin = -1.2, vMax = 1.2) {
  const { ctx, w, h } = setupHiDPI(canvas);
  const rows = mat.length;
  const cols = mat[0].length;
  const off = document.createElement('canvas');
  off.width = cols;
  off.height = rows;
  const octx = off.getContext('2d');
  const idata = octx.createImageData(cols, rows);
  const d = idata.data;

  for (let r = 0; r < rows; r++) {
    const row = mat[r];
    for (let c = 0; c < cols; c++) {
      const p = (r * cols + c) * 4;
      const v = row[c];
      if (mode === 'events') {
        const hex = EVENT_COLORS[Math.max(0, Math.min(5, v < 0 ? 0 : v))];
        d[p] = parseInt(hex.slice(1, 3), 16);
        d[p + 1] = parseInt(hex.slice(3, 5), 16);
        d[p + 2] = parseInt(hex.slice(5, 7), 16);
        d[p + 3] = 255;
      } else if (mode === 'greys') {
        const t = Math.max(0, Math.min(1, (v - vMin) / (vMax - vMin || 1)));
        const g = Math.round(255 * (1 - t));
        d[p] = g; d[p + 1] = g; d[p + 2] = g; d[p + 3] = 255;
      } else if (mode === 'gray_bright') {
        const t = Math.max(0, Math.min(1, (v - vMin) / (vMax - vMin || 1)));
        const g = Math.round(255 * t);
        d[p] = g; d[p + 1] = g; d[p + 2] = g; d[p + 3] = 255;
      } else {
        const t = Math.max(-1, Math.min(1, (2 * (v - vMin)) / (vMax - vMin || 1) - 1));
        if (t >= 0) {
          d[p] = 240;
          d[p + 1] = Math.round(240 * (1 - t * 0.78));
          d[p + 2] = Math.round(240 * (1 - t * 0.85));
        } else {
          const u = -t;
          d[p] = Math.round(240 * (1 - u * 0.85));
          d[p + 1] = Math.round(240 * (1 - u * 0.55));
          d[p + 2] = 240;
        }
        d[p + 3] = 255;
      }
    }
  }
  octx.putImageData(idata, 0, 0);
  ctx.imageSmoothingEnabled = mode !== 'events';
  ctx.drawImage(off, 0, 0, w, h);
}

// ---------------------------------------------------------------------------
// Native Popover Positioning Helper (Clamps Popover Cleanly Near Info Button)
// ---------------------------------------------------------------------------

function initInfoPopovers() {
  let lastTrigger = null;
  document.querySelectorAll('.info-btn[popovertarget]').forEach((btn) => {
    btn.addEventListener('click', () => {
      lastTrigger = btn;
    });
  });

  document.querySelectorAll('.info-popover[popover]').forEach((pop) => {
    pop.addEventListener('toggle', (ev) => {
      if (ev.newState !== 'open') return;
      renderMath(pop);
      const trigger = lastTrigger && lastTrigger.getAttribute('popovertarget') === pop.id
        ? lastTrigger
        : document.querySelector(`[popovertarget="${pop.id}"]`);
      if (!trigger) return;

      const tRect = trigger.getBoundingClientRect();
      // Reset inline coords first so browser measures natural width/height cleanly
      pop.style.left = '0px';
      pop.style.top = '0px';
      pop.style.right = 'auto';
      pop.style.bottom = 'auto';
      const pRect = pop.getBoundingClientRect();
      const pad = 12;
      let left = tRect.left + tRect.width * 0.5 - pRect.width * 0.5;
      left = Math.max(pad, Math.min(window.innerWidth - pRect.width - pad, left));
      let top = tRect.bottom + 8;
      if (top + pRect.height > window.innerHeight - pad) {
        top = tRect.top - pRect.height - 8;
      }
      top = Math.max(pad, Math.min(window.innerHeight - pRect.height - pad, top));
      pop.style.position = 'fixed';
      pop.style.left = `${Math.round(left)}px`;
      pop.style.top = `${Math.round(top)}px`;
    });
  });
}

// ---------------------------------------------------------------------------
// Tab 1: Live Sandbox Setup
// ---------------------------------------------------------------------------

function initLiveSandbox() {
  const cSpin = document.getElementById('canvas-spin');
  const cSTM = document.getElementById('canvas-stm');
  const cDesc = document.getElementById('canvas-desc');
  const cHist = document.getElementById('chart-live-hist');
  const cCorr = document.getElementById('chart-live-corr');

  const onDiag = (d) => {
    document.getElementById('m-sym').textContent = d.discoveredSym;
    document.getElementById('m-nn').textContent = d.corrNN.toFixed(2);
    document.getElementById('m-nnn').textContent = d.corrNNN.toFixed(2);
    document.getElementById('m-aniso').textContent = d.anisoDelta.toFixed(2);
    document.getElementById('m-sdist').textContent = d.statDistRand.toFixed(2);

    const isPhys = d.descMode === 'physics_nn';
    plotHistogram(
      cHist,
      isPhys ? d.physHist : d.adaptHist,
      MOTIF_PALETTE,
      isPhys ? 'Pattern Counts (4-Neighbor Baseline)' : 'Pattern Counts (Adaptive Pattern Map)'
    );
    const xs = d.historyNN.map((_, i) => i);
    plotLines(
      cCorr,
      [
        { x: xs, y: d.historyNN, color: '#38bdf8', label: 'Side/Up Neighbor Match' },
        { x: xs, y: d.historyNNN, color: '#f59e0b', label: 'Diagonal Match (J2)' },
      ],
      { xLabel: 'Simulation Steps', xFmt: (v) => String(Math.round(v)), yFmt: (v) => v.toFixed(1) }
    );
  };

  const lab = new IsingMicroscopyLab(cSpin, cSTM, cDesc, onDiag);

  const renderMotifLegend = (mode) => {
    const el = document.getElementById('motif-legend');
    if (!el) return;
    const isPhys = mode === 'physics_nn';
    const items = isPhys
      ? [
          { ids: [0, 6], label: '0 of 4 neighbors +1' },
          { ids: [1, 7], label: '1 of 4 neighbors +1' },
          { ids: [2, 8], label: '2 adjacent neighbors +1' },
          { ids: [3, 9], label: '2 opposite neighbors +1' },
          { ids: [4, 10], label: '3 of 4 neighbors +1' },
          { ids: [5, 11], label: '4 of 4 neighbors +1' },
        ]
      : [
          { ids: [0, 1], label: 'Uniform Cluster' },
          { ids: [2, 3], label: 'Checkerboard' },
          { ids: [4, 5], label: 'Domain Wall / Mixed' },
          { ids: [6, 7], label: 'Diagonal Stripe (J2)' },
          { ids: [8, 9], label: 'Horizontal Chain' },
          { ids: [10, 11], label: 'Vertical Chain' },
        ];
    const title = isPhys
      ? 'Pattern Color Key (4-Neighbor Baseline, IDs 0-11)'
      : 'Pattern Color Key (Adaptive Pattern Map, IDs 0-11)';
    const note = isPhys
      ? 'First swatch: center -1 (IDs 0-5); second swatch: center +1 (IDs 6-11).'
      : 'First swatch: center +1 (even IDs); second swatch: center -1 (odd IDs).';
    el.innerHTML = `
      <div class="motif-legend-head">
        <span>${title}</span>
        <span class="motif-legend-note">${note}</span>
      </div>
      <div class="motif-legend-grid">
        ${items
          .map(
            (it) => `
          <span class="motif-legend-item">
            <span class="motif-swatches">
              <i class="motif-swatch" style="background:${MOTIF_PALETTE[it.ids[0]]}"></i>
              <i class="motif-swatch" style="background:${MOTIF_PALETTE[it.ids[1]]}"></i>
            </span>
            <span class="motif-id">${it.ids[0]}/${it.ids[1]}</span>
            <span>${it.label}</span>
          </span>`
          )
          .join('')}
      </div>
    `;
  };
  renderMotifLegend(lab.descMode);

  const syncSliders = () => {
    const set = (id, vid, val) => {
      document.getElementById(id).value = val;
      document.getElementById(vid).textContent = Number(val).toFixed(2);
    };
    set('sl-T', 'val-T', lab.T);
    set('sl-Jx', 'val-Jx', lab.Jx);
    set('sl-Jy', 'val-Jy', lab.Jy);
    set('sl-J2', 'val-J2', lab.J2);
    set('sl-w0', 'val-w0', lab.w0);
    set('sl-noise', 'val-noise', lab.stmNoise);
    set('sl-blur', 'val-blur', lab.stmBlur);
    set('sl-drift', 'val-drift', lab.stmDrift);
    document.getElementById('badge-dynamics').textContent =
      lab.dynamics === 'kawasaki' ? 'Kawasaki Swap' : 'Free Flipping';
    document.getElementById('badge-stm').textContent = `noise = ${lab.stmNoise.toFixed(2)}`;
  };
  syncSliders();

  const bindRange = (id, vid, setter, reRenderOnly = false) => {
    document.getElementById(id).addEventListener('input', (e) => {
      const v = parseFloat(e.target.value);
      document.getElementById(vid).textContent = v.toFixed(2);
      setter(v);
      if (id === 'sl-noise') document.getElementById('badge-stm').textContent = `noise = ${v.toFixed(2)}`;
      if (reRenderOnly) lab.renderAll();
    });
  };
  bindRange('sl-T', 'val-T', (v) => { lab.T = v; });
  bindRange('sl-Jx', 'val-Jx', (v) => { lab.Jx = v; });
  bindRange('sl-Jy', 'val-Jy', (v) => { lab.Jy = v; });
  bindRange('sl-J2', 'val-J2', (v) => { lab.J2 = v; });
  bindRange('sl-w0', 'val-w0', (v) => { lab.w0 = v; });
  bindRange('sl-noise', 'val-noise', (v) => { lab.stmNoise = v; }, true);
  bindRange('sl-blur', 'val-blur', (v) => { lab.stmBlur = v; }, true);
  bindRange('sl-drift', 'val-drift', (v) => { lab.stmDrift = v; }, true);

  document.getElementById('sel-desc-mode').addEventListener('change', (e) => {
    lab.descMode = e.target.value;
    const cap = document.getElementById('desc-caption');
    cap.textContent =
      lab.descMode === 'physics_nn'
        ? '4-neighbor baseline ($D_4$): collapses diagonal stripes ($J_2$) and directional chains.'
        : 'Captures diagonal stripes ($J_2$) and directional chains ($J_x \\neq J_y$) missed by 4-neighbor baselines.';
    renderMath(cap);
    renderMotifLegend(lab.descMode);
    lab._recordAndRender();
  });

  document.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      lab.loadRegime(btn.dataset.preset);
      syncSliders();
    });
  });

  let running = true;
  const toggleBtn = document.getElementById('btn-live-toggle');
  toggleBtn.addEventListener('click', () => {
    running = !running;
    toggleBtn.textContent = running ? 'Pause' : 'Play';
  });
  document.getElementById('btn-live-step').addEventListener('click', () => lab.stepSweeps(5));
  document.getElementById('btn-live-reset').addEventListener('click', () => lab.randomize());

  let lastTs = 0;
  function tick(ts) {
    if (running && ts - lastTs > 150 && !document.getElementById('panel-live').hidden) {
      lastTs = ts;
      lab.stepSweeps(1);
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);

  return () => {
    if (!document.getElementById('panel-live').hidden) lab.renderAll();
  };
}

// ---------------------------------------------------------------------------
// Tab 2: Quantitative Benchmark Dashboard
// ---------------------------------------------------------------------------

async function initBenchmarks() {
  const statusEl = document.getElementById('bench-status');
  let DATA = null;
  try {
    const mod = await import('../data/hackathon_data.js');
    DATA = mod.HACKATHON_DATA;
  } catch (err) {
    statusEl.style.display = 'block';
    statusEl.textContent = 'Run python3 export_web_data.py after benchmarks finish to populate live charts.';
    return () => {};
  }

  const redrawCallbacks = [];

  // --- Track A.1: Continuous Symmetry Discovery ---
  if (DATA.spatial && DATA.spatial.symmetry_showcase) {
    const cases = DATA.spatial.symmetry_showcase;
    const selSym = document.getElementById('sel-sym-case');
    const tbody = document.querySelector('#tbl-sym tbody');
    selSym.innerHTML = '';
    tbody.innerHTML = '';
    cases.forEach((c, i) => {
      const title = PRETTY_SYM_TITLE[c.id] || c.title;
      const opt = document.createElement('option');
      opt.value = String(i);
      opt.textContent = `${title} -> ${fmtSym(c.name)}`;
      selSym.appendChild(opt);

      const tr = document.createElement('tr');
      if (c.name === c.expected) tr.className = 'row-ours';
      tr.innerHTML = `<td>${title}</td><td>${fmtSym(c.expected)}</td><td>${fmtSym(c.name)}</td><td>${c.mirror_axis_deg}&deg;</td><td>${c.group_size}</td>`;
      tbody.appendChild(tr);
    });

    const drawSym = () => {
      const c = cases[Number(selSym.value) || 0];
      const title = PRETTY_SYM_TITLE[c.id] || c.title;
      plotLines(
        document.getElementById('chart-sym-curve'),
        [{ x: c.angular_grid_deg, y: c.angular_discrepancies, color: '#38bdf8', label: `${title} — ${fmtSym(c.name)}` }],
        {
          xLabel: 'Rotation angle (degrees)',
          hLine: { y: c.null_threshold, label: 'random luck limit' },
          xFmt: (v) => `${Math.round(v)}°`,
          yFmt: (v) => v.toFixed(1),
        }
      );
    };
    selSym.addEventListener('change', drawSym);
    redrawCallbacks.push(drawSym);
  }

  // --- Track A.2: FeSeTe Parameter Recovery & Noise Robustness ---
  if (DATA.spatial && DATA.spatial.fesete_noise) {
    const fe = DATA.spatial.fesete_noise;
    const prettyName = {
      kmeans_nb1: 'Pixel Clustering',
      wavelet: 'Wavelet Filters',
      rvae: 'Angle Model (rVAE)',
      ours_sym_vq: 'Adaptive Model (Ours)',
    };
    const s2Series = [
      { x: fe.w_grid, y: fe.physics_oracle.s2_curve, color: SERIES_COLORS.physics_oracle, label: 'Noise-Free Oracle', dash: [5, 4] },
    ];
    const noiseSeries = [];
    for (const [k, v] of Object.entries(fe.methods)) {
      if (v.nominal) {
        s2Series.push({
          x: fe.w_grid,
          y: v.nominal.s2_curve,
          color: SERIES_COLORS[k] || '#fff',
          label: prettyName[k] || k,
          width: k === 'ours_sym_vq' ? 2.8 : 1.7,
        });
      }
      noiseSeries.push({
        x: v.noise_sweep.map((r) => r.noise),
        y: v.noise_sweep.map((r) => r.mae),
        color: SERIES_COLORS[k] || '#fff',
        label: prettyName[k] || k,
        width: k === 'ours_sym_vq' ? 2.8 : 1.7,
      });
    }

    const drawFesete = () => {
      plotLines(document.getElementById('chart-fesete-s2'), s2Series, {
        xLabel: 'Trial clumping strength (w0)',
        vLine: { x: fe.true_w0, label: `true = ${fe.true_w0}` },
        xFmt: (v) => v.toFixed(1),
        yFmt: (v) => v.toFixed(3),
      });
      plotLines(document.getElementById('chart-fesete-noise'), noiseSeries, {
        xLabel: 'Sensor Noise Level',
        xFmt: (v) => v.toFixed(2),
        yFmt: (v) => v.toFixed(2),
      });
    };
    redrawCallbacks.push(drawFesete);

    const oursNom = fe.methods.ours_sym_vq && fe.methods.ours_sym_vq.nominal;
    const grid = document.getElementById('motifs-grid');
    grid.innerHTML = '';
    if (oursNom && oursNom.motifs) {
      const motifTiles = [];
      oursNom.motifs.forEach((m, i) => {
        const tile = document.createElement('div');
        tile.className = 'motif-tile';
        const c = document.createElement('canvas');
        const lbl = document.createElement('span');
        lbl.textContent = `Motif ${i} (${(oursNom.target_hist[i] * 100).toFixed(1)}%)`;
        tile.appendChild(c);
        tile.appendChild(lbl);
        grid.appendChild(tile);
        let mn = Infinity, mx = -Infinity;
        m.forEach((row) => row.forEach((val) => { if (val < mn) mn = val; if (val > mx) mx = val; }));
        motifTiles.push({ c, m, mn, mx });
      });
      redrawCallbacks.push(() => {
        motifTiles.forEach(({ c, m, mn, mx }) => renderMatrixHeatmap(c, m, 'gray_bright', mn, mx));
      });
    }
  }

  // --- Track A.3: Multi-Regime Distinguishability ---
  if (DATA.spatial && DATA.spatial.multi_regime) {
    const selReg = document.getElementById('sel-regime');
    const renderRegime = () => {
      const reg = DATA.spatial.multi_regime[selReg.value];
      if (!reg) return;
      const tbody = document.querySelector('#tbl-multi tbody');
      tbody.innerHTML = '';
      for (const [mk, mv] of Object.entries(reg.methods)) {
        const tr = document.createElement('tr');
        if (mk === 'ours_sym_vq') tr.className = 'row-ours';
        const sym = mv.discovered_symmetry ? fmtSym(mv.discovered_symmetry.name) : (mk === 'physics_nn' ? 'Hardcoded Square' : '—');
        tr.innerHTML = `
          <td>${PRETTY_METHOD[mk] || mv.name}</td>
          <td>${sym}</td>
          <td>${mv.metrics_hist.clf_acc.toFixed(3)}</td>
          <td>${mv.metrics_hist.param_r2.toFixed(3)}</td>
          <td>${mv.metrics_embed.fisher_ratio.toFixed(2)}</td>
          <td>${mv.metrics_embed.param_r2.toFixed(3)}</td>
          <td>${mv.metrics_hist.s_snr.toFixed(2)}</td>
          <td>${mv.infer_ms}</td>
        `;
        tbody.appendChild(tr);
      }
      const ours = reg.methods.ours_sym_vq;
      if (ours && ours.pca_2d) {
        plotPCA(document.getElementById('chart-pca'), ours.pca_2d, reg.param_names);
      }
    };
    selReg.addEventListener('change', renderRegime);
    redrawCallbacks.push(renderRegime);

    // Selective Symmetry Invariance Error table (FeSeTe vs Anisotropic)
    const invTbody = document.querySelector('#tbl-invar tbody');
    if (invTbody && DATA.spatial.fesete_noise && DATA.spatial.multi_regime.anisotropic) {
      const feM = DATA.spatial.fesete_noise.methods;
      const anM = DATA.spatial.multi_regime.anisotropic.methods;
      const invRows = [
        ['Square Alloy: Pixel Clustering', feM.kmeans_nb1?.nominal?.invariance_error, false],
        ['Square Alloy: Adaptive Model (Ours)', feM.ours_sym_vq?.nominal?.invariance_error, true],
        ['Stretched Lines: Hardcoded Square', anM.hardcoded_d4?.invariance_error, false],
        ['Stretched Lines: Contrastive (VICReg)', anM.vicreg_subblock?.invariance_error, false],
        ['Stretched Lines: Adaptive Model (Ours)', anM.ours_sym_vq?.invariance_error, true],
      ];
      invTbody.innerHTML = '';
      for (const [label, err, hi] of invRows) {
        if (!err) continue;
        const tr = document.createElement('tr');
        if (hi) tr.className = 'row-ours';
        tr.innerHTML = `<td>${label}</td><td>${err.rot90.toFixed(3)}</td><td>${err.rot180.toFixed(3)}</td><td>${err.mirror_x.toFixed(3)}</td><td>${err.spin_flip_Z2.toFixed(3)}</td>`;
        invTbody.appendChild(tr);
      }
    }
  }

  // --- Track A Extensions: Coord-Free / Rotated, rVAE Pose, K-Capacity ---
  const ext = DATA.spatial && DATA.spatial.extensions;
  if (ext) {
    const cfTbody = document.querySelector('#tbl-coordfree tbody');
    if (cfTbody && ext.coord_free_and_rotated) {
      const prettyCase = {
        coord_free_0deg_noise012: 'Straight Camera (Normal Noise)',
        coord_free_0deg_noise025: 'Straight Camera (High Noise)',
        coord_free_25deg_rotated: 'Tilted 25° Camera',
      };
      cfTbody.innerHTML = '';
      for (const [ck, cv] of Object.entries(ext.coord_free_and_rotated)) {
        const tr = document.createElement('tr');
        tr.className = 'row-ours';
        tr.innerHTML = `
          <td>${prettyCase[ck] || ck} (${cv.n_peaks_detected} atoms)</td>
          <td>${fmtSym(cv.discovered_symmetry)} (${cv.mirror_axis_deg}°)</td>
          <td>${cv.methods.kmeans_nb1.abs_err.toFixed(2)}</td>
          <td>${cv.methods.wavelet.abs_err.toFixed(2)}</td>
          <td><strong>${cv.methods.ours_sym_vq.abs_err.toFixed(2)}</strong></td>
        `;
        cfTbody.appendChild(tr);
      }
    }

    const selPose = document.getElementById('sel-rvae-pose');
    if (selPose && ext.rvae_pose) {
      const pKeys = Object.keys(ext.rvae_pose);
      selPose.innerHTML = '';
      pKeys.forEach((k) => {
        const opt = document.createElement('option');
        opt.value = k;
        opt.textContent = ext.rvae_pose[k].title;
        selPose.appendChild(opt);
      });
      const drawPose = () => {
        const pd = ext.rvae_pose[selPose.value];
        if (!pd) return;
        plotHistogram(
          document.getElementById('chart-rvae-pose'),
          pd.density,
          Array(pd.density.length).fill('#ec4899'),
          `Predicted Angles (0°–360°) — ${pd.title}`,
          6,
          (i) => `${i * 15}°`
        );
      };
      selPose.addEventListener('change', drawPose);
      redrawCallbacks.push(drawPose);
    }

    const kTbody = document.querySelector('#tbl-kcap tbody');
    if (kTbody && ext.j1_j2_capacity_ablation) {
      kTbody.innerHTML = '';
      for (const kv of Object.values(ext.j1_j2_capacity_ablation)) {
        const tr = document.createElement('tr');
        if (kv.K === 32) tr.className = 'row-ours';
        tr.innerHTML = `
          <td>K = ${kv.K}</td>
          <td>${kv.metrics_hist.clf_acc.toFixed(3)}</td>
          <td>${kv.metrics_hist.param_r2.toFixed(3)}</td>
          <td>${kv.metrics_embed.param_r2.toFixed(3)}</td>
          <td>${kv.metrics_hist.s_snr.toFixed(2)}</td>
        `;
        kTbody.appendChild(tr);
      }
    }
  }

  // --- Track B: Spatio-Temporal Extension ---
  if (DATA.spatiotemporal) {
    const st = DATA.spatiotemporal;
    const hv4 = st.harder_v4;
    const hv4El = document.getElementById('hv4-inline');
    if (hv4 && hv4El) {
      hv4El.textContent = `${hv4.separation_ratio}×`;
    }
    const tbody = document.querySelector('#tbl-st tbody');
    tbody.innerHTML = '';
    for (const [k, row] of Object.entries(st.leaderboard)) {
      const tr = document.createElement('tr');
      if (k === 'ours_st') tr.className = 'row-ours';
      tr.innerHTML = `
        <td>${PRETTY_METHOD[k] || row.name}</td>
        <td>${row.D}</td>
        <td>${row.events.toFixed(3)}</td>
        <td>${row.alignment.toFixed(3)}</td>
        <td>${row.R2_h.toFixed(3)}</td>
        <td>${row.R2_da.toFixed(3)}</td>
        <td>${row.hidden.toFixed(3)}</td>
      `;
      tbody.appendChild(tr);
    }

    // Track B Harder Stress Tests #1-#3 table
    const hTbody = document.querySelector('#tbl-harder tbody');
    if (hTbody && st.harder_stress) {
      const prettyHarder = {
        v1_high_noise: '1. Double Sensor Noise (0.60)',
        v2_sparse_frames: '2. Sparse Frame Rate (80 steps)',
        v3_first_order_3well: '3. 3-State Film (Metastable Pause)',
      };
      hTbody.innerHTML = '';
      for (const [hk, hv] of Object.entries(st.harder_stress)) {
        const tr = document.createElement('tr');
        tr.className = 'row-ours';
        tr.innerHTML = `
          <td>${prettyHarder[hk] || hv.label}</td>
          <td>${hv.rules.events.toFixed(3)}</td>
          <td><strong>${hv.ours.events.toFixed(3)}</strong></td>
          <td>${hv.rules.alignment.toFixed(3)}</td>
          <td><strong>${hv.ours.alignment.toFixed(3)}</strong></td>
          <td>${hv.rules.hidden.toFixed(3)}</td>
          <td><strong>${hv.ours.hidden.toFixed(3)}</strong></td>
        `;
        hTbody.appendChild(tr);
      }
    }

    const slFrame = document.getElementById('sl-st-frame');
    slFrame.max = String(st.ui_frames.length - 1);
    const drawFrame = () => {
      const f = st.ui_frames[Number(slFrame.value) || 0];
      document.getElementById('st-frame-lbl').textContent = String(f.t);
      document.getElementById('st-field-lbl').textContent = f.E.toFixed(2);
      renderMatrixHeatmap(document.getElementById('st-measured'), f.measured, 'rdbu', -1.5, 1.5);
      renderMatrixHeatmap(document.getElementById('st-denoised'), f.denoised, 'rdbu', -1.2, 1.2);
      renderMatrixHeatmap(document.getElementById('st-ref'), f.ref_events, 'events');
      renderMatrixHeatmap(document.getElementById('st-ours'), f.ours_events, 'events');
    };
    slFrame.addEventListener('input', drawFrame);

    const drawDefects = () => {
      const df = st.ui_defects;
      renderMatrixHeatmap(document.getElementById('st-true-h'), df.true_h, 'rdbu', -0.6, 0.6);
      renderMatrixHeatmap(document.getElementById('st-pred-h'), df.pred_h_ours, 'rdbu', -0.6, 0.6);
      renderMatrixHeatmap(document.getElementById('st-true-da'), df.true_da, 'greys', 0.0, 1.0);
      renderMatrixHeatmap(document.getElementById('st-pred-da'), df.pred_da_ours, 'greys', 0.0, 1.0);
    };
    redrawCallbacks.push(drawFrame, drawDefects);
  }

  const redrawAll = () => {
    if (!document.getElementById('panel-bench').hidden) {
      redrawCallbacks.forEach((fn) => fn());
    }
  };
  requestAnimationFrame(redrawAll);
  return redrawAll;
}

// ---------------------------------------------------------------------------
// Tab Navigation, Resize Handling, Info Popovers, & KaTeX Bootstrap
// ---------------------------------------------------------------------------

document.addEventListener('DOMContentLoaded', () => {
  initInfoPopovers();

  const redrawLive = initLiveSandbox();
  let redrawBench = null;
  let benchLoaded = false;

  const tabs = document.querySelectorAll('[role="tab"]');
  tabs.forEach((t) => {
    t.addEventListener('click', async () => {
      tabs.forEach((other) => {
        const active = other === t;
        other.setAttribute('aria-selected', String(active));
        document.getElementById(other.getAttribute('aria-controls')).hidden = !active;
      });
      if (t.id === 'tab-bench') {
        if (!benchLoaded) {
          benchLoaded = true;
          redrawBench = await initBenchmarks();
        } else if (redrawBench) {
          requestAnimationFrame(redrawBench);
        }
      } else {
        requestAnimationFrame(redrawLive);
      }
    });
  });

  window.addEventListener('resize', () => {
    requestAnimationFrame(() => {
      redrawLive();
      if (redrawBench) redrawBench();
    });
  });

  // Render KaTeX immediately if ready, and also on window load in case deferred scripts just finished
  renderMath(document.body);
  window.addEventListener('load', () => renderMath(document.body));
});
