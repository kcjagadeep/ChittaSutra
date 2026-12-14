import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');
const OUTPUT_PATH = path.join(ROOT_DIR, 'data', 'cortex_1000_visual_signal.csv');

const NUM_ROWS = 1000;
const INPUT_DIM = 32;
const GRID_SIZE = 24;
const TARGET_DIM = GRID_SIZE * GRID_SIZE; // 576
const TOTAL_COLS = INPUT_DIM + TARGET_DIM; // 608
const SEED = 20261215;

/**
 * Deterministic Mulberry32 PRNG returning floats in [0, 1).
 * @param {number} seed
 * @returns {() => number}
 */
function createPrng(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Clamps a numeric value to [min, max].
 * @param {number} value
 * @param {number} min
 * @param {number} max
 * @returns {number}
 */
function clamp(value, min, max) {
  return value < min ? min : value > max ? max : value;
}

/**
 * Formats a finite number cleanly without "-0.00000".
 * @param {number} value
 * @returns {string}
 */
function formatNum(value) {
  const clean = Math.abs(value) < 1e-6 ? 0 : value;
  return clean.toFixed(5);
}

/**
 * Generates one parameterized sample across 4 distinct 24x24 visual families:
 *   0: Off-center Gaussian spot
 *   1: Tilted stripe wave
 *   2: Ring / annulus
 *   3: Two-tone rotated quadrant / checker motif
 *
 * @param {number} family - Regime index in {0, 1, 2, 3}
 * @param {() => number} rng - Seeded PRNG
 * @returns {{ features: Float32Array, pixels: Float32Array }}
 */
function generateSample(family, rng) {
  const cxNorm = rng() * 1.3 - 0.65; // [-0.65, 0.65]
  const cyNorm = rng() * 1.3 - 0.65; // [-0.65, 0.65]
  const theta = rng() * Math.PI * 2;
  const phase = rng() * Math.PI * 2;
  const scaleNorm = rng(); // [0, 1)
  const secondaryNorm = rng(); // [0, 1)

  const jitter = () => (rng() - 0.5) * 0.01;

  // Encode parameters cleanly into 32 input features
  const features = new Float32Array(INPUT_DIM);

  // [0..3]: Regime one-hot indicators
  for (let k = 0; k < 4; k++) {
    features[k] = family === k ? 1.0 : 0.0;
  }

  // [4..7]: Core normalized coordinates & scale/secondary parameters
  const scaleSigned = scaleNorm * 2 - 1;
  const secondarySigned = secondaryNorm * 2 - 1;
  features[4] = cxNorm + jitter();
  features[5] = cyNorm + jitter();
  features[6] = scaleSigned + jitter();
  features[7] = secondarySigned + jitter();

  // [8..13]: Sin/cos orientation and phase encodings
  features[8] = Math.cos(theta) + jitter();
  features[9] = Math.sin(theta) + jitter();
  features[10] = Math.cos(2 * theta) + jitter();
  features[11] = Math.sin(2 * theta) + jitter();
  features[12] = Math.cos(phase) + jitter();
  features[13] = Math.sin(phase) + jitter();

  // [14..17]: Spatial Fourier coordinate encodings
  features[14] = Math.sin(Math.PI * cxNorm) + jitter();
  features[15] = Math.cos(Math.PI * cxNorm) + jitter();
  features[16] = Math.sin(Math.PI * cyNorm) + jitter();
  features[17] = Math.cos(Math.PI * cyNorm) + jitter();

  // [18..21]: Nonlinear interaction features
  features[18] = cxNorm * cyNorm + jitter();
  features[19] = cxNorm * cxNorm - 0.25 + jitter();
  features[20] = cyNorm * cyNorm - 0.25 + jitter();
  features[21] = scaleSigned * Math.cos(theta) + jitter();

  // [22..25]: Regime-gated scale projections
  for (let k = 0; k < 4; k++) {
    features[22 + k] = (family === k ? scaleSigned : 0.0) + jitter();
  }

  // [26..29]: Harmonic encodings of scale & secondary parameters
  features[26] = Math.sin(Math.PI * 2 * scaleNorm) + jitter();
  features[27] = Math.cos(Math.PI * 2 * scaleNorm) + jitter();
  features[28] = Math.sin(Math.PI * 2 * secondaryNorm) + jitter();
  features[29] = Math.cos(Math.PI * 2 * secondaryNorm) + jitter();

  // [30..31]: Small deterministic jitter channels
  features[30] = (rng() - 0.5) * 0.05;
  features[31] = (rng() - 0.5) * 0.05;

  // Render matching 24x24 grayscale pattern in [0.0, 1.0]
  const pixels = new Float32Array(TARGET_DIM);
  const gridCenter = (GRID_SIZE - 1) / 2; // 11.5
  const cosT = Math.cos(theta);
  const sinT = Math.sin(theta);

  if (family === 0) {
    // Family 0: Off-center Gaussian spot
    const cx = gridCenter + cxNorm * 7.5;
    const cy = gridCenter + cyNorm * 7.5;
    const sigma = 2.0 + scaleNorm * 2.4;
    const amp = 0.8 + secondaryNorm * 0.2;
    const denom = 2 * sigma * sigma;

    for (let y = 0; y < GRID_SIZE; y++) {
      for (let x = 0; x < GRID_SIZE; x++) {
        const dx = x - cx;
        const dy = y - cy;
        const val = amp * Math.exp(-(dx * dx + dy * dy) / denom);
        pixels[y * GRID_SIZE + x] = clamp(val, 0.0, 1.0);
      }
    }
  } else if (family === 1) {
    // Family 1: Tilted stripe wave
    const cx = gridCenter + cxNorm * 3.0;
    const cy = gridCenter + cyNorm * 3.0;
    const freq = 0.48 + scaleNorm * 0.62;
    const sharpness = 1.4 + secondaryNorm * 1.2;

    for (let y = 0; y < GRID_SIZE; y++) {
      for (let x = 0; x < GRID_SIZE; x++) {
        const dx = x - cx;
        const dy = y - cy;
        const proj = dx * cosT + dy * sinT;
        const wave = Math.cos(proj * freq + phase);
        const val = 0.5 + 0.48 * Math.tanh(sharpness * wave);
        pixels[y * GRID_SIZE + x] = clamp(val, 0.0, 1.0);
      }
    }
  } else if (family === 2) {
    // Family 2: Ring / annulus
    const cx = gridCenter + cxNorm * 4.5;
    const cy = gridCenter + cyNorm * 4.5;
    const radius = 3.2 + scaleNorm * 5.2;
    const thickness = 1.05 + secondaryNorm * 0.75;
    const denom = 2 * thickness * thickness;

    for (let y = 0; y < GRID_SIZE; y++) {
      for (let x = 0; x < GRID_SIZE; x++) {
        const dx = x - cx;
        const dy = y - cy;
        const dist = Math.hypot(dx, dy);
        const val = Math.exp(-Math.pow(dist - radius, 2) / denom);
        pixels[y * GRID_SIZE + x] = clamp(val, 0.0, 1.0);
      }
    }
  } else {
    // Family 3: Two-tone rotated quadrant / checker motif
    const cx = gridCenter + cxNorm * 4.0;
    const cy = gridCenter + cyNorm * 4.0;
    const cellFreq = 0.22 + scaleNorm * 0.48;
    const contrast = 0.42 + secondaryNorm * 0.06;

    for (let y = 0; y < GRID_SIZE; y++) {
      for (let x = 0; x < GRID_SIZE; x++) {
        const dx = x - cx;
        const dy = y - cy;
        const rx = dx * cosT + dy * sinT;
        const ry = -dx * sinT + dy * cosT;
        const pattern = Math.sin(rx * cellFreq) * Math.sin(ry * cellFreq);
        const val = 0.5 + contrast * Math.tanh(4.5 * pattern);
        pixels[y * GRID_SIZE + x] = clamp(val, 0.0, 1.0);
      }
    }
  }

  return { features, pixels };
}

/**
 * In-place deterministic Fisher-Yates shuffle.
 * @template T
 * @param {T[]} items
 * @param {() => number} rng
 * @returns {T[]}
 */
function shuffleDeterministic(items, rng) {
  for (let i = items.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = items[i];
    items[i] = items[j];
    items[j] = tmp;
  }
  return items;
}

function main() {
  const rng = createPrng(SEED);
  const rows = [];

  for (let i = 0; i < NUM_ROWS; i++) {
    const family = i % 4; // 250 samples per visual family
    const { features, pixels } = generateSample(family, rng);
    const cols = new Array(TOTAL_COLS);

    for (let c = 0; c < INPUT_DIM; c++) {
      cols[c] = formatNum(features[c]);
    }
    for (let p = 0; p < TARGET_DIM; p++) {
      cols[INPUT_DIM + p] = formatNum(pixels[p]);
    }
    rows.push(cols.join(','));
  }

  shuffleDeterministic(rows, rng);

  fs.mkdirSync(path.dirname(OUTPUT_PATH), { recursive: true });
  // Join without a trailing newline so split(/\r?\n/) yields exactly 1,000 rows with zero blank lines.
  fs.writeFileSync(OUTPUT_PATH, rows.join('\n'), 'utf8');

  const stats = fs.statSync(OUTPUT_PATH);
  console.log(`Generated ${rows.length} rows (${TOTAL_COLS} cols/row) -> ${OUTPUT_PATH} (${stats.size} bytes)`);
}

main();
