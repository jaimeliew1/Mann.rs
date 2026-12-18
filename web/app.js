const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });

let currentMode = 'unconstrained';
let currentField = null;
let loadedImage = null;
let currentGreyValues = null;
let currentGreySignature = '';
let playTimer = null;

// DOM elements
const statusPill = document.getElementById('statusPill');
const generateBtn = document.getElementById('generateBtn');
const newSeedBtn = document.getElementById('newSeedBtn');
const tabBtns = document.querySelectorAll('.tab-btn');
const imageCard = document.getElementById('imageCard');
const pointsCard = document.getElementById('pointsCard');

const paramL = document.getElementById('paramL');
const paramGamma = document.getElementById('paramGamma');
const paramAe = document.getElementById('paramAe');
const paramSeed = document.getElementById('paramSeed');
const paramSinc = document.getElementById('paramSinc');
const paramLx = document.getElementById('paramLx');
const paramLy = document.getElementById('paramLy');
const paramLz = document.getElementById('paramLz');
const paramNx = document.getElementById('paramNx');
const paramNy = document.getElementById('paramNy');
const paramNz = document.getElementById('paramNz');
const presetPreviewBtn = document.getElementById('presetPreviewBtn');
const presetFullBtn = document.getElementById('presetFullBtn');
const apX = document.getElementById('apX');
const apY = document.getElementById('apY');
const apZ = document.getElementById('apZ');

const dropzone = document.getElementById('dropzone');
const imageInput = document.getElementById('imageInput');
const imagePreviewCanvas = document.getElementById('imagePreviewCanvas');
const useMonaBtn = document.getElementById('useMonaBtn');
const imageMeta = document.getElementById('imageMeta');
const imagePlaneX = document.getElementById('imagePlaneX');
const imageIntensity = document.getElementById('imageIntensity');
const imageComponent = document.getElementById('imageComponent');

const pointsList = document.getElementById('pointsList');
const addPointBtn = document.getElementById('addPointBtn');
const presetPointsBtn = document.getElementById('presetPointsBtn');

const viewComponent = document.getElementById('viewComponent');
const viewPlane = document.getElementById('viewPlane');
const viewColormap = document.getElementById('viewColormap');
const sliceCanvas = document.getElementById('sliceCanvas');
const sliceSlider = document.getElementById('sliceSlider');
const sliceLabel = document.getElementById('sliceLabel');
const playBtn = document.getElementById('playBtn');
const hoverReadout = document.getElementById('hoverReadout');
const colorbarCanvas = document.getElementById('colorbarCanvas');
const cbMax = document.getElementById('cbMax');
const cbMin = document.getElementById('cbMin');
const stripGrid = document.getElementById('stripGrid');
const spectraCanvas = document.getElementById('spectraCanvas');
const specShowUU = document.getElementById('specShowUU');
const specShowVV = document.getElementById('specShowVV');
const specShowWW = document.getElementById('specShowWW');
const specShowUW = document.getElementById('specShowUW');
const statsBar = document.getElementById('statsBar');

const MONA_LISA_DEFAULTS = {
  L: 30,
  gamma: 3.9,
  ae: 0.05,
  seed: 1234,
  sincThreshold: 3.0,
  Lx: 1000,
  Ly: 1000,
  Lz: 1000,
  Nx: 128,
  Ny: 64,
  Nz: 64,
  apX: false,
  apY: true,
  apZ: true,
  planeX: 500,
  intensity: 5.0,
  component: 0,
};

let savedStandardParams = null;
let savedImageParams = { ...MONA_LISA_DEFAULTS };

function snapshotBoxParams() {
  return {
    L: Number(paramL.value),
    gamma: Number(paramGamma.value),
    ae: Number(paramAe.value),
    seed: Number(paramSeed.value),
    sincThreshold: Number(paramSinc.value),
    Lx: Number(paramLx.value),
    Ly: Number(paramLy.value),
    Lz: Number(paramLz.value),
    Nx: Number(paramNx.value),
    Ny: Number(paramNy.value),
    Nz: Number(paramNz.value),
    apX: apX.checked,
    apY: apY.checked,
    apZ: apZ.checked,
  };
}

function applyBoxParams(p) {
  paramL.value = String(p.L);
  paramGamma.value = String(p.gamma);
  paramAe.value = String(p.ae);
  paramSeed.value = String(p.seed);
  paramSinc.value = String(p.sincThreshold ?? 3.0);
  paramLx.value = String(p.Lx);
  paramLy.value = String(p.Ly);
  paramLz.value = String(p.Lz);
  paramNx.value = String(p.Nx);
  paramNy.value = String(p.Ny);
  paramNz.value = String(p.Nz);
  apX.checked = Boolean(p.apX);
  apY.checked = Boolean(p.apY);
  apZ.checked = Boolean(p.apZ);
}

function setStatus(text, state = '') {
  statusPill.textContent = text;
  statusPill.className = `status-pill ${state}`;
}

function setBusy(busy) {
  generateBtn.disabled = busy;
  newSeedBtn.disabled = busy;
}

// ---------- Colormaps ----------
function colormapRGB(name, t) {
  const c = Math.max(0, Math.min(1, t));
  if (name === 'gray') {
    const v = Math.round(c * 255);
    return [v, v, v];
  }
  if (name === 'viridis') {
    // 5-stop Viridis approximation
    const stops = [
      [68, 1, 84],
      [59, 82, 139],
      [33, 145, 140],
      [94, 201, 98],
      [253, 231, 37],
    ];
    const s = c * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(s));
    const f = s - i;
    return [
      Math.round(stops[i][0] + f * (stops[i + 1][0] - stops[i][0])),
      Math.round(stops[i][1] + f * (stops[i + 1][1] - stops[i][1])),
      Math.round(stops[i][2] + f * (stops[i + 1][2] - stops[i][2])),
    ];
  }
  // RdBu diverging (blue = negative, white = 0, red = positive)
  const stops = [
    [18, 67, 146],
    [103, 169, 207],
    [245, 245, 245],
    [239, 138, 98],
    [178, 24, 43],
  ];
  const s = c * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(s));
  const f = s - i;
  return [
    Math.round(stops[i][0] + f * (stops[i + 1][0] - stops[i][0])),
    Math.round(stops[i][1] + f * (stops[i + 1][1] - stops[i][1])),
    Math.round(stops[i][2] + f * (stops[i + 1][2] - stops[i][2])),
  ];
}

function drawColorbar(name) {
  const ctx = colorbarCanvas.getContext('2d');
  const h = colorbarCanvas.height;
  const w = colorbarCanvas.width;
  const img = ctx.createImageData(w, h);
  for (let row = 0; row < h; row++) {
    const t = 1 - row / (h - 1);
    const [r, g, b] = colormapRGB(name, t);
    for (let col = 0; col < w; col++) {
      const idx = (row * w + col) * 4;
      img.data[idx] = r;
      img.data[idx + 1] = g;
      img.data[idx + 2] = b;
      img.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

// ---------- Image handling ----------
function resampleLoadedImage() {
  const ny = Number(paramNy.value);
  const nz = Number(paramNz.value);
  if (!Number.isFinite(ny) || !Number.isFinite(nz) || ny < 2 || nz < 2) return;
  imagePreviewCanvas.width = ny;
  imagePreviewCanvas.height = nz;
  imageMeta.textContent = `${ny} × ${nz} = ${ny * nz} constraints`;

  if (!loadedImage) return;
  const ctx = imagePreviewCanvas.getContext('2d');
  ctx.clearRect(0, 0, ny, nz);
  ctx.drawImage(loadedImage, 0, 0, ny, nz);
  const data = ctx.getImageData(0, 0, ny, nz).data;
  const grey = new Float32Array(ny * nz);
  let checksum = 0;
  for (let i = 0; i < ny * nz; i++) {
    const r = data[i * 4];
    const g = data[i * 4 + 1];
    const b = data[i * 4 + 2];
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    grey[i] = lum;
    checksum = (checksum * 31 + Math.round(lum)) | 0;
    const v = Math.round(lum);
    data[i * 4] = v;
    data[i * 4 + 1] = v;
    data[i * 4 + 2] = v;
    data[i * 4 + 3] = 255;
  }
  ctx.putImageData(new ImageData(data, ny, nz), 0, 0);
  currentGreyValues = grey;
  currentGreySignature = `${ny}x${nz}:${checksum}`;
}

function loadImageFromSrc(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      loadedImage = img;
      resampleLoadedImage();
      resolve();
    };
    img.onerror = reject;
    img.src = src;
  });
}

function handleFile(file) {
  if (!file) return;
  const url = URL.createObjectURL(file);
  loadImageFromSrc(url).finally(() => URL.revokeObjectURL(url));
}

dropzone.addEventListener('click', () => imageInput.click());
imageInput.addEventListener('change', (e) => handleFile(e.target.files[0]));
dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropzone.classList.add('dragover');
});
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('dragover');
  handleFile(e.dataTransfer.files[0]);
});
useMonaBtn.addEventListener('click', () => loadImageFromSrc('./mona_lisa.webp'));
paramNy.addEventListener('change', resampleLoadedImage);
paramNz.addEventListener('change', resampleLoadedImage);
paramNy.addEventListener('input', resampleLoadedImage);
paramNz.addEventListener('input', resampleLoadedImage);

presetPreviewBtn.addEventListener('click', () => {
  paramLx.value = '1000';
  paramLy.value = '1000';
  paramLz.value = '1000';
  paramNx.value = '64';
  paramNy.value = '32';
  paramNz.value = '32';
  imagePlaneX.value = '500';
  resampleLoadedImage();
  loadShearPreset();
});

presetFullBtn.addEventListener('click', () => {
  paramLx.value = '6000';
  paramLy.value = '160';
  paramLz.value = '160';
  paramNx.value = '4096';
  paramNy.value = '32';
  paramNz.value = '32';
  imagePlaneX.value = '3000';
  resampleLoadedImage();
  loadShearPreset();
});

// ---------- Point constraints UI ----------
function addPointRow({ x = 500, y = 500, z = 500, comp = 'u', val = 5.0 } = {}) {
  const row = document.createElement('div');
  row.className = 'point-row';
  row.innerHTML = `
    <input type="number" step="10" value="${x}" class="pt-x" />
    <input type="number" step="10" value="${y}" class="pt-y" />
    <input type="number" step="10" value="${z}" class="pt-z" />
    <select class="pt-comp">
      <option value="u" ${comp === 'u' ? 'selected' : ''}>U</option>
      <option value="v" ${comp === 'v' ? 'selected' : ''}>V</option>
      <option value="w" ${comp === 'w' ? 'selected' : ''}>W</option>
    </select>
    <input type="number" step="0.5" value="${val}" class="pt-val" />
    <button type="button" title="Remove">×</button>
  `;
  row.querySelector('button').addEventListener('click', () => row.remove());
  pointsList.appendChild(row);
}

function loadShearPreset() {
  pointsList.innerHTML = '';
  const lx = Number(paramLx.value);
  const ly = Number(paramLy.value);
  const lz = Number(paramLz.value);
  const x = Math.round(lx * 0.5);
  const y = Math.round(ly * 0.5);
  const presets = [
    { x, y, z: Math.round(lz * 0.2), comp: 'u', val: -4.0 },
    { x, y, z: Math.round(lz * 0.4), comp: 'u', val: -1.5 },
    { x, y, z: Math.round(lz * 0.6), comp: 'u', val: 1.5 },
    { x, y, z: Math.round(lz * 0.8), comp: 'u', val: 4.0 },
  ];
  presets.forEach(addPointRow);
}

addPointBtn.addEventListener('click', () => addPointRow());
presetPointsBtn.addEventListener('click', loadShearPreset);
loadShearPreset();

function readPointsFlat() {
  const rows = pointsList.querySelectorAll('.point-row');
  const flat = [];
  for (const row of rows) {
    const x = Number(row.querySelector('.pt-x').value);
    const y = Number(row.querySelector('.pt-y').value);
    const z = Number(row.querySelector('.pt-z').value);
    const comp = row.querySelector('.pt-comp').value;
    const val = Number(row.querySelector('.pt-val').value);
    const dx = comp === 'u' ? 1 : 0;
    const dy = comp === 'v' ? 1 : 0;
    const dz = comp === 'w' ? 1 : 0;
    flat.push(x, y, z, dx, dy, dz, val);
  }
  return flat;
}

// ---------- Mode tabs ----------
tabBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    const prevMode = currentMode;
    const nextMode = btn.dataset.mode;
    if (nextMode === prevMode) return;

    if (prevMode === 'image') {
      savedImageParams = {
        ...snapshotBoxParams(),
        planeX: Number(imagePlaneX.value),
        intensity: Number(imageIntensity.value),
        component: Number(imageComponent.value),
      };
    } else if (nextMode === 'image') {
      savedStandardParams = snapshotBoxParams();
    }

    currentMode = nextMode;
    tabBtns.forEach((b) => b.classList.toggle('active', b === btn));
    imageCard.classList.toggle('hidden', currentMode !== 'image');
    pointsCard.classList.toggle('hidden', currentMode !== 'points');

    if (currentMode === 'image') {
      applyBoxParams(savedImageParams);
      imagePlaneX.value = String(savedImageParams.planeX);
      imageIntensity.value = String(savedImageParams.intensity);
      imageComponent.value = String(savedImageParams.component);
      viewColormap.value = 'gray';
      viewPlane.value = 'yz';
      resampleLoadedImage();
    } else if (prevMode === 'image') {
      if (savedStandardParams) {
        applyBoxParams(savedStandardParams);
      }
      viewColormap.value = 'rdbu';
    } else if (currentMode === 'unconstrained') {
      viewColormap.value = 'rdbu';
    }

    if (currentField) renderAll();
  });
});

// ---------- Rendering ----------
function getActiveArray(field) {
  const c = viewComponent.value;
  return c === 'u' ? field.u : c === 'v' ? field.v : field.w;
}

function fieldValue(arr, field, ix, iy, iz) {
  return arr[(ix * field.ny + iy) * field.nz + iz];
}

function computeSymmetricScale(arr) {
  let maxAbs = 1e-6;
  for (let i = 0; i < arr.length; i++) {
    const a = Math.abs(arr[i]);
    if (a > maxAbs) maxAbs = a;
  }
  return maxAbs;
}

function drawSliceToCanvas(canvas, field, arr, plane, index, maxAbs, cmap) {
  const { nx, ny, nz } = field;
  let width, height;
  if (plane === 'yz') {
    width = ny;
    height = nz;
  } else if (plane === 'xz') {
    width = nx;
    height = nz;
  } else {
    width = nx;
    height = ny;
  }
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(width, height);

  for (let row = 0; row < height; row++) {
    for (let col = 0; col < width; col++) {
      let val;
      if (plane === 'yz') {
        val = fieldValue(arr, field, index, col, nz - 1 - row);
      } else if (plane === 'xz') {
        val = fieldValue(arr, field, col, index, nz - 1 - row);
      } else {
        val = fieldValue(arr, field, col, ny - 1 - row, index);
      }
      const t = 0.5 + 0.5 * (val / maxAbs);
      const [r, g, b] = colormapRGB(cmap, t);
      const p = (row * width + col) * 4;
      img.data[p] = r;
      img.data[p + 1] = g;
      img.data[p + 2] = b;
      img.data[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

function updateSliderBounds() {
  if (!currentField) return;
  const plane = viewPlane.value;
  const maxIdx =
    plane === 'yz' ? currentField.nx - 1 :
    plane === 'xz' ? currentField.ny - 1 :
    currentField.nz - 1;
  sliceSlider.max = String(maxIdx);
  if (Number(sliceSlider.value) > maxIdx) {
    sliceSlider.value = String(Math.floor(maxIdx / 2));
  }
}

function renderMainSlice() {
  if (!currentField) return;
  const arr = getActiveArray(currentField);
  const maxAbs = currentField._scale[viewComponent.value];
  const plane = viewPlane.value;
  const idx = Number(sliceSlider.value);
  const cmap = viewColormap.value;

  const isWide = plane !== 'yz' && currentField.nx > Math.max(currentField.ny, currentField.nz) * 2;
  sliceCanvas.classList.toggle('wide', isWide);

  drawSliceToCanvas(sliceCanvas, currentField, arr, plane, idx, maxAbs, cmap);
  drawColorbar(cmap);
  cbMax.textContent = `+${maxAbs.toFixed(1)}`;
  cbMin.textContent = `-${maxAbs.toFixed(1)}`;

  let axisName, coord, maxIdx;
  if (plane === 'yz') {
    axisName = 'x';
    coord = (idx * currentField.lx) / currentField.nx;
    maxIdx = currentField.nx - 1;
  } else if (plane === 'xz') {
    axisName = 'y';
    coord = (idx * currentField.ly) / currentField.ny;
    maxIdx = currentField.ny - 1;
  } else {
    axisName = 'z';
    coord = (idx * currentField.lz) / currentField.nz;
    maxIdx = currentField.nz - 1;
  }
  sliceLabel.textContent = `${axisName} = ${coord.toFixed(0)} m (${idx}/${maxIdx})`;

  // Highlight matching thumbnail if viewing yz
  stripGrid.querySelectorAll('.strip-item').forEach((item) => {
    item.classList.toggle('selected', plane === 'yz' && Number(item.dataset.ix) === idx);
  });
}

function renderStrip() {
  stripGrid.innerHTML = '';
  if (!currentField) return;
  const arr = getActiveArray(currentField);
  const maxAbs = currentField._scale[viewComponent.value];
  const cmap = viewColormap.value;
  const nPlanes = 8;
  const step = Math.max(1, Math.floor(currentField.nx / nPlanes));

  for (let k = 0; k < nPlanes; k++) {
    const ix = Math.min(currentField.nx - 1, k * step);
    const xCoord = (ix * currentField.lx) / currentField.nx;
    const item = document.createElement('div');
    item.className = 'strip-item';
    item.dataset.ix = String(ix);

    const c = document.createElement('canvas');
    drawSliceToCanvas(c, currentField, arr, 'yz', ix, maxAbs, cmap);
    const label = document.createElement('span');
    label.textContent = `x = ${xCoord.toFixed(0)} m`;

    item.appendChild(c);
    item.appendChild(label);
    item.addEventListener('click', () => {
      viewPlane.value = 'yz';
      updateSliderBounds();
      sliceSlider.value = String(ix);
      renderMainSlice();
    });
    stripGrid.appendChild(item);
  }
}

function renderSpectra() {
  if (!currentField || !currentField.spectra) return;
  const spec = currentField.spectra;
  const dpr = window.devicePixelRatio || 1;
  const rect = spectraCanvas.getBoundingClientRect();
  const cssW = Math.max(320, Math.round(rect.width || 840));
  const cssH = Math.max(200, Math.round(rect.height || 260));
  spectraCanvas.width = Math.round(cssW * dpr);
  spectraCanvas.height = Math.round(cssH * dpr);

  const ctx = spectraCanvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const pad = { left: 60, right: 18, top: 14, bottom: 38 };
  const plotW = cssW - pad.left - pad.right;
  const plotH = cssH - pad.top - pad.bottom;

  const seriesDefs = [
    { key: 'uu', theoryKey: 'theoryUu', color: '#4f8cff', show: specShowUU.checked },
    { key: 'vv', theoryKey: 'theoryVv', color: '#f0a830', show: specShowVV.checked },
    { key: 'ww', theoryKey: 'theoryWw', color: '#3fb950', show: specShowWW.checked },
    { key: 'uw', theoryKey: 'theoryUw', color: '#e06c75', show: specShowUW.checked },
  ];

  const kBox = spec.k;
  const kTheory = spec.theoryK;
  if (kBox.length === 0 || kTheory.length === 0) return;

  const logMin = Math.log10(Math.min(kBox[0], kTheory[0]));
  const logMax = Math.log10(Math.max(kBox[kBox.length - 1], kTheory[kTheory.length - 1]));
  const xOf = (k) => pad.left + ((Math.log10(k) - logMin) / Math.max(1e-9, logMax - logMin)) * plotW;

  let yMin = 0;
  let yMax = 0;
  for (const s of seriesDefs) {
    if (!s.show) continue;
    const arrB = spec[s.key];
    for (let i = 0; i < kBox.length; i++) {
      const y = kBox[i] * arrB[i];
      if (Number.isFinite(y)) {
        if (y < yMin) yMin = y;
        if (y > yMax) yMax = y;
      }
    }
    const arrT = spec[s.theoryKey];
    for (let i = 0; i < kTheory.length; i++) {
      const y = kTheory[i] * arrT[i];
      if (Number.isFinite(y)) {
        if (y < yMin) yMin = y;
        if (y > yMax) yMax = y;
      }
    }
  }
  if (yMax <= yMin) {
    yMin = -1;
    yMax = 1;
  }
  const ySpan = yMax - yMin;
  yMin -= ySpan * 0.08;
  yMax += ySpan * 0.08;
  const yOf = (y) => pad.top + (1 - (y - yMin) / (yMax - yMin)) * plotH;

  // Gridlines & ticks
  ctx.strokeStyle = '#222b3a';
  ctx.lineWidth = 1;
  ctx.font = '11px Inter, system-ui, sans-serif';
  ctx.fillStyle = '#93a1b7';

  // Log-x decade grid
  const decMin = Math.floor(logMin);
  const decMax = Math.ceil(logMax);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let d = decMin; d <= decMax; d++) {
    const kDec = Math.pow(10, d);
    const x = xOf(kDec);
    if (x >= pad.left - 1 && x <= pad.left + plotW + 1) {
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, pad.top + plotH);
      ctx.stroke();
      ctx.fillText(`10^${d}`, x, pad.top + plotH + 6);
    }
    for (let m = 2; m <= 9; m++) {
      const xm = xOf(m * kDec);
      if (xm > pad.left && xm < pad.left + plotW) {
        ctx.strokeStyle = '#181f2b';
        ctx.beginPath();
        ctx.moveTo(xm, pad.top);
        ctx.lineTo(xm, pad.top + plotH);
        ctx.stroke();
        ctx.strokeStyle = '#222b3a';
      }
    }
  }

  // Linear-y grid
  const nYTicks = 5;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= nYTicks; i++) {
    const yVal = yMin + (i / nYTicks) * (yMax - yMin);
    const yPx = yOf(yVal);
    ctx.beginPath();
    ctx.moveTo(pad.left, yPx);
    ctx.lineTo(pad.left + plotW, yPx);
    ctx.stroke();
    ctx.fillText(yVal.toFixed(2), pad.left - 6, yPx);
  }

  // Zero line if in range
  if (yMin < 0 && yMax > 0) {
    const y0 = yOf(0);
    ctx.strokeStyle = '#3a465c';
    ctx.beginPath();
    ctx.moveTo(pad.left, y0);
    ctx.lineTo(pad.left + plotW, y0);
    ctx.stroke();
  }

  // Plot frame
  ctx.strokeStyle = '#334056';
  ctx.strokeRect(pad.left, pad.top, plotW, plotH);

  // Clip to plot area for curves
  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.left, pad.top, plotW, plotH);
  ctx.clip();

  // Draw box spectra (solid)
  ctx.lineWidth = 1.4;
  ctx.setLineDash([]);
  for (const s of seriesDefs) {
    if (!s.show) continue;
    const arrB = spec[s.key];
    ctx.strokeStyle = s.color;
    ctx.globalAlpha = 0.88;
    ctx.beginPath();
    for (let i = 0; i < kBox.length; i++) {
      const x = xOf(kBox[i]);
      const y = yOf(kBox[i] * arrB[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  // Draw theoretical Mann spectra (dashed)
  ctx.lineWidth = 2.0;
  ctx.setLineDash([6, 4]);
  ctx.globalAlpha = 1.0;
  for (const s of seriesDefs) {
    if (!s.show) continue;
    const arrT = spec[s.theoryKey];
    ctx.strokeStyle = s.color;
    ctx.beginPath();
    for (let i = 0; i < kTheory.length; i++) {
      const x = xOf(kTheory[i]);
      const y = yOf(kTheory[i] * arrT[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  ctx.restore();

  // Axis labels
  ctx.fillStyle = '#93a1b7';
  ctx.font = '11px Inter, system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'bottom';
  ctx.fillText('Wave number k₁ [rad/m]', pad.left + plotW / 2, cssH - 4);

  ctx.save();
  ctx.translate(14, pad.top + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.fillText('k₁ · S(k₁) [m²/s²]', 0, 0);
  ctx.restore();
}

function renderAll() {
  updateSliderBounds();
  renderStrip();
  renderMainSlice();
  renderSpectra();
}

sliceSlider.addEventListener('input', renderMainSlice);
viewComponent.addEventListener('change', renderAll);
viewPlane.addEventListener('change', renderAll);
viewColormap.addEventListener('change', renderAll);
specShowUU.addEventListener('change', renderSpectra);
specShowVV.addEventListener('change', renderSpectra);
specShowWW.addEventListener('change', renderSpectra);
specShowUW.addEventListener('change', renderSpectra);
window.addEventListener('resize', renderSpectra);

playBtn.addEventListener('click', () => {
  if (playTimer) {
    clearInterval(playTimer);
    playTimer = null;
    playBtn.textContent = '▶ Play';
    return;
  }
  playBtn.textContent = '⏸ Pause';
  playTimer = setInterval(() => {
    if (!currentField) return;
    const maxIdx = Number(sliceSlider.max);
    const next = (Number(sliceSlider.value) + 1) % (maxIdx + 1);
    sliceSlider.value = String(next);
    renderMainSlice();
  }, 90);
});

sliceCanvas.addEventListener('mousemove', (e) => {
  if (!currentField) return;
  const rect = sliceCanvas.getBoundingClientRect();
  const col = Math.max(0, Math.min(sliceCanvas.width - 1, Math.floor(((e.clientX - rect.left) / rect.width) * sliceCanvas.width)));
  const row = Math.max(0, Math.min(sliceCanvas.height - 1, Math.floor(((e.clientY - rect.top) / rect.height) * sliceCanvas.height)));
  const plane = viewPlane.value;
  const idx = Number(sliceSlider.value);
  let ix, iy, iz;
  if (plane === 'yz') {
    ix = idx; iy = col; iz = currentField.nz - 1 - row;
  } else if (plane === 'xz') {
    ix = col; iy = idx; iz = currentField.nz - 1 - row;
  } else {
    ix = col; iy = currentField.ny - 1 - row; iz = idx;
  }
  const x = (ix * currentField.lx) / currentField.nx;
  const y = (iy * currentField.ly) / currentField.ny;
  const z = (iz * currentField.lz) / currentField.nz;
  const u = fieldValue(currentField.u, currentField, ix, iy, iz);
  const v = fieldValue(currentField.v, currentField, ix, iy, iz);
  const w = fieldValue(currentField.w, currentField, ix, iy, iz);
  hoverReadout.textContent = `(${x.toFixed(0)}, ${y.toFixed(0)}, ${z.toFixed(0)}) m  →  U = ${u.toFixed(2)}, V = ${v.toFixed(2)}, W = ${w.toFixed(2)} m/s`;
});

// ---------- Running WASM ----------
function runGeneration() {
  const config = {
    L: Number(paramL.value),
    gamma: Number(paramGamma.value),
    Lx: Number(paramLx.value),
    Ly: Number(paramLy.value),
    Lz: Number(paramLz.value),
    Nx: Number(paramNx.value),
    Ny: Number(paramNy.value),
    Nz: Number(paramNz.value),
    apX: apX.checked,
    apY: apY.checked,
    apZ: apZ.checked,
    sincThreshold: Number(paramSinc.value),
    compressionTarget: 0.0,
    refinementIterations: 2,
  };
  const ae = Number(paramAe.value);
  const seed = Number(paramSeed.value) >>> 0;

  let pointsFlat = null;
  let image = null;
  let extraKey = '';

  if (currentMode === 'points') {
    pointsFlat = readPointsFlat();
    if (pointsFlat.length === 0) {
      setStatus('Add at least one constraint point', 'error');
      return;
    }
    extraKey = pointsFlat.join(',');
  } else if (currentMode === 'image') {
    if (!currentGreyValues) {
      setStatus('Load an image first', 'error');
      return;
    }
    image = {
      planeX: Number(imagePlaneX.value),
      intensity: Number(imageIntensity.value),
      component: Number(imageComponent.value),
      greyValues: currentGreyValues,
    };
    extraKey = `${image.planeX}:${image.intensity}:${image.component}:${currentGreySignature}`;
  }

  const buildKey = JSON.stringify({ mode: currentMode, config, extraKey });
  setBusy(true);
  setStatus('Working…', 'busy');
  worker.postMessage({
    type: 'run',
    mode: currentMode,
    config,
    ae,
    seed,
    buildKey,
    pointsFlat,
    image,
  });
}

generateBtn.addEventListener('click', runGeneration);
newSeedBtn.addEventListener('click', () => {
  paramSeed.value = String(Math.floor(Math.random() * 1000000));
  runGeneration();
});

worker.onmessage = (event) => {
  const msg = event.data;
  if (msg.type === 'status') {
    setStatus(msg.text, 'busy');
  } else if (msg.type === 'error') {
    setBusy(false);
    setStatus(`Error: ${msg.message}`, 'error');
  } else if (msg.type === 'result') {
    setBusy(false);
    currentField = msg;
    currentField._scale = {
      u: computeSymmetricScale(msg.u),
      v: computeSymmetricScale(msg.v),
      w: computeSymmetricScale(msg.w),
    };

    // Jump slider to constrained image plane on first image run
    if (currentMode === 'image' && viewPlane.value === 'yz') {
      const targetIx = Math.max(
        0,
        Math.min(msg.nx - 1, Math.round((Number(imagePlaneX.value) / msg.lx) * msg.nx))
      );
      sliceSlider.value = String(targetIx);
    }

    renderAll();

    const buildLabel = msg.reused
      ? `${msg.buildMs.toFixed(0)} ms (cached)`
      : `${msg.buildMs.toFixed(0)} ms`;
    const factLabel = msg.constraintCount > 0 ? `${msg.factorizationMs.toFixed(0)} ms` : '—';
    const errLabel = msg.constraintCount > 0 ? `${msg.maxConstraintError.toExponential(2)} m/s` : '—';
    statsBar.innerHTML = `
      <span>Build: <strong>${buildLabel}</strong></span>
      <span>Cholesky: <strong>${factLabel}</strong></span>
      <span>Generate: <strong>${msg.generateMs.toFixed(0)} ms</strong></span>
      <span>Constraints: <strong>${msg.constraintCount}</strong></span>
      <span>Max error: <strong>${errLabel}</strong></span>
    `;
    setStatus('Ready', 'ready');
  }
};

// Initial boot: preload Mona Lisa sample and generate default unconstrained box
loadImageFromSrc('./mona_lisa.webp')
  .catch(() => {})
  .finally(() => runGeneration());
