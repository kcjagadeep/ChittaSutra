import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  AdamWOptimizer,
  AutogradTape,
  CortexModel,
  loadCortexVisualCsv,
  mseLossTensor
} from '../../../src/cortex-engine.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');

const CSV_PATH = path.join(ROOT_DIR, 'data', 'cortex_1000_visual_signal.csv');
const OUTPUT_DIR = path.join(ROOT_DIR, 'outputs');
const CHECKPOINT_PATH = path.join(OUTPUT_DIR, 'cortex_model_checkpoint.json');
const METRICS_PATH = path.join(OUTPUT_DIR, 'training_metrics.json');
const PREDS_PATH = path.join(OUTPUT_DIR, 'val_predictions_sample.json');

const INPUT_DIM = 32;
const OUTPUT_DIM = 576;
const HIDDEN_DIM = 64;
const NUM_EXPERTS = 4;
const TOP_K = 2;
const BATCH_SIZE = 16;
const TOTAL_STEPS = 1200; // 24 epochs over 800 train samples
const LR = 0.012;
const WEIGHT_DECAY = 0.005;
const SPARSE_GRAD = true;
const TRAIN_SEED = 424242;

const REGIME_NAMES = [
  'Gaussian Spot',
  'Tilted Stripe Wave',
  'Ring / Annulus',
  'Quadrant / Checker'
];

/**
 * Deterministic Mulberry32 PRNG.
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
 * In-place Fisher-Yates shuffle using a seeded PRNG.
 * @template T
 * @param {T[]} arr
 * @param {() => number} rng
 */
function shuffleInPlace(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
}

/**
 * Evaluates validation MSE overall and per visual family without mutating memory.
 * @param {CortexModel} model
 * @param {Array<{ input: Float32Array, target: Float32Array, regime: number }>} samples
 * @param {number} topK
 */
function evaluateModel(model, samples, topK) {
  const n = samples.length;
  const xBuf = new Float32Array(n * INPUT_DIM);
  const yBuf = new Float32Array(n * OUTPUT_DIM);
  for (let i = 0; i < n; i++) {
    xBuf.set(samples[i].input, i * INPUT_DIM);
    yBuf.set(samples[i].target, i * OUTPUT_DIM);
  }

  const tape = new AutogradTape();
  const { pred } = model.forwardBatch(tape, xBuf, n, topK, false);
  const lossTensor = mseLossTensor(tape, pred, yBuf, n * OUTPUT_DIM);

  const regimeSqSum = [0, 0, 0, 0];
  const regimeCount = [0, 0, 0, 0];
  for (let i = 0; i < n; i++) {
    const r = samples[i].regime;
    regimeCount[r] += 1;
    const base = i * OUTPUT_DIM;
    let sq = 0;
    for (let p = 0; p < OUTPUT_DIM; p++) {
      const diff = pred.data[base + p] - yBuf[base + p];
      sq += diff * diff;
    }
    regimeSqSum[r] += sq / OUTPUT_DIM;
  }

  const perRegimeMse = {};
  for (let r = 0; r < 4; r++) {
    perRegimeMse[REGIME_NAMES[r]] =
      regimeCount[r] > 0 ? Number((regimeSqSum[r] / regimeCount[r]).toFixed(6)) : null;
  }

  return {
    mse: lossTensor.data[0],
    predData: pred.data,
    perRegimeMse
  };
}

function main() {
  const samples = loadCortexVisualCsv(CSV_PATH, INPUT_DIM, OUTPUT_DIM);
  assert.equal(samples.length, 1000, `Expected 1000 samples, got ${samples.length}`);

  const trainSamples = samples.slice(0, 800);
  const valSamples = samples.slice(800);

  const rng = createPrng(TRAIN_SEED);
  const model = new CortexModel(INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM, NUM_EXPERTS, rng);
  const optimizer = new AdamWOptimizer(model.allParams(), LR, 0.9, 0.999, WEIGHT_DECAY);
  const tape = new AutogradTape();

  const totalParams = model.allParams().reduce((sum, p) => sum + p.data.length, 0);
  const initialEval = evaluateModel(model, valSamples, TOP_K);

  console.log(`Loaded ${samples.length} rows (${trainSamples.length} train / ${valSamples.length} val)`);
  console.log(
    `CortexModel: in=${INPUT_DIM}, hidden=${HIDDEN_DIM}, out=${OUTPUT_DIM}, experts=${NUM_EXPERTS}, topK=${TOP_K}, params=${totalParams}`
  );
  console.log(`Initial val MSE: ${initialEval.mse.toFixed(6)}`);

  const trainOrder = trainSamples.slice();
  shuffleInPlace(trainOrder, rng);
  let cursor = 0;

  const xBuf = new Float32Array(BATCH_SIZE * INPUT_DIM);
  const yBuf = new Float32Array(BATCH_SIZE * OUTPUT_DIM);

  const history = [];
  let bestValMse = initialEval.mse;
  let bestStep = 0;
  let bestCheckpoint = model.toCheckpoint();

  const trainStartMs = performance.now();

  for (let step = 1; step <= TOTAL_STEPS; step++) {
    for (let b = 0; b < BATCH_SIZE; b++) {
      if (cursor >= trainOrder.length) {
        shuffleInPlace(trainOrder, rng);
        cursor = 0;
      }
      const sample = trainOrder[cursor++];
      xBuf.set(sample.input, b * INPUT_DIM);
      yBuf.set(sample.target, b * OUTPUT_DIM);
    }

    tape.clear();
    optimizer.zeroGrad();
    const { pred, activeParams } = model.forwardBatch(tape, xBuf, BATCH_SIZE, TOP_K, true);
    const lossTensor = mseLossTensor(tape, pred, yBuf, BATCH_SIZE * OUTPUT_DIM);
    tape.backward();
    optimizer.step(SPARSE_GRAD ? activeParams : null);

    const trainMse = lossTensor.data[0];

    if (step === 1 || step % 100 === 0 || step === TOTAL_STEPS) {
      const valEval = evaluateModel(model, valSamples, TOP_K);
      if (valEval.mse < bestValMse) {
        bestValMse = valEval.mse;
        bestStep = step;
        bestCheckpoint = model.toCheckpoint();
      }
      history.push({
        step,
        epoch: Number(((step * BATCH_SIZE) / trainSamples.length).toFixed(2)),
        trainMse: Number(trainMse.toFixed(6)),
        valMse: Number(valEval.mse.toFixed(6))
      });
      console.log(
        `Step ${String(step).padStart(4)}/${TOTAL_STEPS} | trainMSE=${trainMse.toFixed(5)} | valMSE=${valEval.mse.toFixed(5)}`
      );
    }
  }

  const elapsedMs = performance.now() - trainStartMs;
  const stepsPerSec = (TOTAL_STEPS / elapsedMs) * 1000;
  const samplesPerSec = ((TOTAL_STEPS * BATCH_SIZE) / elapsedMs) * 1000;

  // Save best validation checkpoint and reload to verify exact reproducibility
  fs.mkdirSync(OUTPUT_DIR, { recursive: true });
  const checkpointPayload = {
    ...bestCheckpoint,
    training: {
      dataset: 'data/cortex_1000_visual_signal.csv',
      trainSamples: trainSamples.length,
      valSamples: valSamples.length,
      batchSize: BATCH_SIZE,
      topK: TOP_K,
      lr: LR,
      weightDecay: WEIGHT_DECAY,
      sparseGrad: SPARSE_GRAD,
      totalSteps: TOTAL_STEPS,
      bestStep,
      bestValMse: Number(bestValMse.toFixed(6)),
      trainedAt: new Date().toISOString()
    }
  };
  fs.writeFileSync(CHECKPOINT_PATH, JSON.stringify(checkpointPayload), 'utf8');

  const reloaded = CortexModel.fromCheckpoint(JSON.parse(fs.readFileSync(CHECKPOINT_PATH, 'utf8')));
  const verifiedEval = evaluateModel(reloaded, valSamples, TOP_K);
  assert.ok(
    Math.abs(verifiedEval.mse - bestValMse) < 1e-6,
    `Reloaded checkpoint MSE mismatch: ${verifiedEval.mse} vs ${bestValMse}`
  );

  // Build sample predictions from one sample per regime in validation set
  const samplePredictions = [];
  const pickedRegimes = new Set();
  for (let i = 0; i < valSamples.length && pickedRegimes.size < 4; i++) {
    const s = valSamples[i];
    if (pickedRegimes.has(s.regime)) continue;
    pickedRegimes.add(s.regime);
    const base = i * OUTPUT_DIM;
    const predicted = new Array(OUTPUT_DIM);
    const target = new Array(OUTPUT_DIM);
    let sq = 0;
    for (let p = 0; p < OUTPUT_DIM; p++) {
      const predVal = Math.max(0, Math.min(1, verifiedEval.predData[base + p]));
      const targVal = s.target[p];
      predicted[p] = Number(predVal.toFixed(5));
      target[p] = Number(targVal.toFixed(5));
      const diff = verifiedEval.predData[base + p] - targVal;
      sq += diff * diff;
    }
    samplePredictions.push({
      valIndex: i,
      csvRowIndex: 800 + i,
      regime: s.regime,
      regimeName: REGIME_NAMES[s.regime],
      sampleMse: Number((sq / OUTPUT_DIM).toFixed(6)),
      target24x24: target,
      predicted24x24: predicted
    });
  }
  fs.writeFileSync(PREDS_PATH, JSON.stringify({ samples: samplePredictions }, null, 2), 'utf8');

  const metricsPayload = {
    dataset: 'data/cortex_1000_visual_signal.csv',
    totalParams,
    config: {
      hiddenDim: HIDDEN_DIM,
      numExperts: NUM_EXPERTS,
      topK: TOP_K,
      batchSize: BATCH_SIZE,
      totalSteps: TOTAL_STEPS,
      epochs: (TOTAL_STEPS * BATCH_SIZE) / trainSamples.length,
      lr: LR,
      weightDecay: WEIGHT_DECAY,
      sparseGrad: SPARSE_GRAD
    },
    timing: {
      elapsedMs: Number(elapsedMs.toFixed(2)),
      stepsPerSec: Number(stepsPerSec.toFixed(2)),
      samplesPerSec: Number(samplesPerSec.toFixed(1))
    },
    initialValMse: Number(initialEval.mse.toFixed(6)),
    bestStep,
    bestValMse: Number(bestValMse.toFixed(6)),
    verifiedReloadValMse: Number(verifiedEval.mse.toFixed(6)),
    perRegimeValMse: verifiedEval.perRegimeMse,
    expertFireCounts: model.fireCounts,
    history
  };
  fs.writeFileSync(METRICS_PATH, JSON.stringify(metricsPayload, null, 2), 'utf8');

  console.log('\n=== Training & Checkpoint Verification Complete ===');
  console.log(`Elapsed: ${elapsedMs.toFixed(1)} ms (${stepsPerSec.toFixed(1)} steps/sec, ${samplesPerSec.toFixed(0)} samples/sec)`);
  console.log(`Best Val MSE: ${bestValMse.toFixed(6)} at step ${bestStep} (down from ${initialEval.mse.toFixed(6)})`);
  console.log(`Per-regime Val MSE: ${JSON.stringify(verifiedEval.perRegimeMse)}`);
  console.log(`Expert fire counts: ${JSON.stringify(model.fireCounts)}`);
  console.log(`Saved checkpoint: ${CHECKPOINT_PATH}`);
  console.log(`Saved metrics:    ${METRICS_PATH}`);
  console.log(`Saved samples:    ${PREDS_PATH}`);
}

main();
