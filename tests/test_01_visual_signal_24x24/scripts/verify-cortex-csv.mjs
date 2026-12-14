import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');
const CSV_PATH = path.join(ROOT_DIR, 'data', 'cortex_1000_visual_signal.csv');

const EXPECTED_ROWS = 1000;
const INPUT_DIM = 32;
const TARGET_DIM = 576;
const EXPECTED_COLS = INPUT_DIM + TARGET_DIM; // 608

function main() {
  assert.ok(fs.existsSync(CSV_PATH), `CSV file not found at ${CSV_PATH}`);

  const stat = fs.statSync(CSV_PATH);
  const raw = fs.readFileSync(CSV_PATH, 'utf8');

  assert.ok(!raw.endsWith('\n') && !raw.endsWith('\r'), 'CSV must not end with a trailing blank line');

  const lines = raw.split(/\r?\n/);
  assert.equal(
    lines.length,
    EXPECTED_ROWS,
    `Expected exact line count ${EXPECTED_ROWS}, got ${lines.length}`
  );

  let inputMin = Infinity;
  let inputMax = -Infinity;
  let inputSum = 0;

  let targetMin = Infinity;
  let targetMax = -Infinity;
  let targetSum = 0;
  let targetSqSum = 0;

  // Track per-pixel mean/variance across all 1,000 rows
  const pixelSums = new Float64Array(TARGET_DIM);
  const pixelSqSums = new Float64Array(TARGET_DIM);

  // Track regime balance in first 800 (train) vs last 200 (val)
  const earlyRegimes = [0, 0, 0, 0];
  const lateRegimes = [0, 0, 0, 0];
  const seenRows = new Set();

  let sampleRow0 = null;

  for (let r = 0; r < lines.length; r++) {
    const line = lines[r];
    assert.ok(line.length > 0, `Row ${r} is blank`);

    const tokens = line.split(',');
    assert.equal(
      tokens.length,
      EXPECTED_COLS,
      `Row ${r} expected ${EXPECTED_COLS} columns, got ${tokens.length}`
    );

    const nums = new Float64Array(EXPECTED_COLS);
    for (let c = 0; c < EXPECTED_COLS; c++) {
      const token = tokens[c];
      assert.ok(token.length > 0, `Row ${r} col ${c} is empty`);
      const val = Number(token);
      assert.ok(Number.isFinite(val), `Row ${r} col ${c} is not a finite number: "${token}"`);
      nums[c] = val;
    }

    // Check regime indicator in cols [0..3]
    let regimeIdx = -1;
    let regimeCount = 0;
    for (let k = 0; k < 4; k++) {
      if (nums[k] === 1) {
        regimeIdx = k;
        regimeCount++;
      } else {
        assert.equal(nums[k], 0, `Row ${r} regime col ${k} expected 0 or 1, got ${nums[k]}`);
      }
    }
    assert.equal(regimeCount, 1, `Row ${r} must have exactly one active regime indicator`);
    if (r < 800) {
      earlyRegimes[regimeIdx]++;
    } else {
      lateRegimes[regimeIdx]++;
    }

    for (let c = 0; c < INPUT_DIM; c++) {
      const v = nums[c];
      if (v < inputMin) inputMin = v;
      if (v > inputMax) inputMax = v;
      inputSum += v;
    }

    let rowTargetMin = Infinity;
    let rowTargetMax = -Infinity;
    let rowTargetSum = 0;
    for (let p = 0; p < TARGET_DIM; p++) {
      const v = nums[INPUT_DIM + p];
      assert.ok(
        v >= 0 && v <= 1,
        `Row ${r} target pixel ${p} out of [0, 1] bounds: ${v}`
      );
      if (v < targetMin) targetMin = v;
      if (v > targetMax) targetMax = v;
      if (v < rowTargetMin) rowTargetMin = v;
      if (v > rowTargetMax) rowTargetMax = v;
      rowTargetSum += v;
      targetSum += v;
      targetSqSum += v * v;
      pixelSums[p] += v;
      pixelSqSums[p] += v * v;
    }

    if (r === 0) {
      sampleRow0 = {
        regime: regimeIdx,
        first4Inputs: Array.from(nums.slice(0, 4)),
        next4Inputs: Array.from(nums.slice(4, 8)),
        targetMin: rowTargetMin,
        targetMax: rowTargetMax,
        targetMean: rowTargetSum / TARGET_DIM,
      };
    }

    seenRows.add(line);
  }

  assert.equal(seenRows.size, EXPECTED_ROWS, 'Expected all 1,000 rows to be unique');

  const totalTargets = EXPECTED_ROWS * TARGET_DIM;
  const targetMean = targetSum / totalTargets;
  const targetVariance = targetSqSum / totalTargets - targetMean * targetMean;
  assert.ok(targetVariance > 0, `Expected non-zero global target variance, got ${targetVariance}`);

  let minPixelVar = Infinity;
  let maxPixelVar = -Infinity;
  for (let p = 0; p < TARGET_DIM; p++) {
    const mean = pixelSums[p] / EXPECTED_ROWS;
    const variance = pixelSqSums[p] / EXPECTED_ROWS - mean * mean;
    if (variance < minPixelVar) minPixelVar = variance;
    if (variance > maxPixelVar) maxPixelVar = variance;
  }
  assert.ok(minPixelVar > 0, `Expected every pixel position to have non-zero variance, got min=${minPixelVar}`);

  const inputMean = inputSum / (EXPECTED_ROWS * INPUT_DIM);

  console.log('=== Cortex CSV Verification Passed ===');
  console.log(`File: ${CSV_PATH}`);
  console.log(`Size: ${stat.size} bytes (${(stat.size / (1024 * 1024)).toFixed(2)} MB)`);
  console.log(`Rows: ${lines.length} | Columns/row: ${EXPECTED_COLS} (${INPUT_DIM} inputs + ${TARGET_DIM} targets)`);
  console.log(`Unique rows: ${seenRows.size}/${EXPECTED_ROWS}`);
  console.log(`Input stats: min=${inputMin.toFixed(5)}, max=${inputMax.toFixed(5)}, mean=${inputMean.toFixed(5)}`);
  console.log(
    `Target stats: min=${targetMin.toFixed(5)}, max=${targetMax.toFixed(5)}, mean=${targetMean.toFixed(5)}, globalVar=${targetVariance.toFixed(5)}`
  );
  console.log(
    `Per-pixel variance across rows: min=${minPixelVar.toFixed(5)}, max=${maxPixelVar.toFixed(5)}`
  );
  console.log(`Regime counts [0..799] (train): ${JSON.stringify(earlyRegimes)}`);
  console.log(`Regime counts [800..999] (val):  ${JSON.stringify(lateRegimes)}`);
  console.log(`Sample row[0]: ${JSON.stringify(sampleRow0)}`);
}

main();
