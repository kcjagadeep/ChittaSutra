import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  CortexDataset,
  CpuTrainer,
  FastCortexModel,
  createPrng,
  loadBinaryDataset,
  loadCsvDataset,
  mseLossInto,
  saveBinaryDataset,
  softmaxCrossEntropyInto
} from '../src/index.js';

/**
 * Verifies analytical gradients of FastCortexModel against central finite differences.
 */
function runGradientCheck() {
  const rng = createPrng(777);
  const batchSize = 3;
  const inputDim = 6;
  const hiddenDim = 5;
  const outputDim = 4;

  for (const mode of ['regression', 'classification']) {
    const model = new FastCortexModel(
      {
        inputDim,
        hiddenDim,
        outputDim,
        numExperts: 4,
        topK: 2,
        useMemory: false,
        learnableRouter: true
      },
      rng
    );

    const x = new Float32Array(batchSize * inputDim);
    for (let i = 0; i < x.length; i++) x[i] = rng() * 2 - 1;

    const y =
      mode === 'classification'
        ? Uint8Array.from({ length: batchSize }, (_, i) => i % outputDim)
        : Float32Array.from({ length: batchSize * outputDim }, () => rng());

    const evalLoss = () => {
      const { pred } = model.forward(x, batchSize, false);
      if (mode === 'classification') {
        return softmaxCrossEntropyInto(pred, y, batchSize, outputDim, null).loss;
      }
      return mseLossInto(pred, y, batchSize * outputDim, null);
    };

    const { pred, predGrad, selected, activeSet } = model.forward(x, batchSize, false);
    if (mode === 'classification') {
      softmaxCrossEntropyInto(pred, y, batchSize, outputDim, predGrad);
    } else {
      mseLossInto(pred, y, batchSize * outputDim, predGrad);
    }
    model.zeroGrad(null);
    model.backward(batchSize, selected);

    const eps = 2e-3;
    let checked = 0;
    let maxRelErr = 0;

    for (const param of activeSet) {
      const len = param.data.length;
      const sampleCount = Math.min(len, 6);
      for (let s = 0; s < sampleCount; s++) {
        const idx = Math.floor((s / sampleCount) * len);
        const orig = param.data[idx];
        const analytical = param.grad[idx];

        param.data[idx] = orig + eps;
        const lossPlus = evalLoss();
        param.data[idx] = orig - eps;
        const lossMinus = evalLoss();
        param.data[idx] = orig;

        const numerical = (lossPlus - lossMinus) / (2 * eps);
        const denom = Math.max(1e-4, Math.abs(analytical) + Math.abs(numerical));
        const relErr = Math.abs(analytical - numerical) / denom;
        if (Math.abs(analytical) > 1e-3 || Math.abs(numerical) > 1e-3) {
          if (relErr > maxRelErr) maxRelErr = relErr;
          assert.ok(
            relErr < 0.03,
            `${mode} grad mismatch at idx ${idx}: analytical=${analytical}, numerical=${numerical}, relErr=${relErr}`
          );
          checked++;
        }
      }
    }
    console.log(
      `[PASS] Gradient check (${mode}): checked ${checked} active params, maxRelErr=${maxRelErr.toExponential(2)}`
    );
  }
}

/**
 * Verifies compact binary `.ogcd` dataset round-trip.
 */
function runBinaryRoundTripCheck() {
  const tmpFile = path.join(os.tmpdir(), `ogcd_check_${Date.now()}.ogcd`);
  const inputs = Uint8Array.from({ length: 16 * 784 }, (_, i) => i % 256);
  const targets = Uint8Array.from({ length: 16 }, (_, i) => i % 10);
  const ds = new CortexDataset({
    inputs,
    targets,
    count: 16,
    inputDim: 784,
    targetDim: 1,
    task: 'classification'
  });
  saveBinaryDataset(tmpFile, ds);
  const reloaded = loadBinaryDataset(tmpFile);
  fs.unlinkSync(tmpFile);

  assert.equal(reloaded.count, 16);
  assert.equal(reloaded.inputDim, 784);
  assert.equal(reloaded.targetDim, 1);
  assert.equal(reloaded.task, 'classification');
  assert.deepEqual(reloaded.inputs, inputs);
  assert.deepEqual(reloaded.targets, targets);
  console.log('[PASS] Binary .ogcd dataset save/load round-trip verified');
}

/**
 * Verifies convergence on Test 01 visual signal dataset using CpuTrainer.
 */
function runTest01RegressionSanity() {
  const csvPath = path.resolve('tests/test_01_visual_signal_24x24/data/cortex_1000_visual_signal.csv');
  if (!fs.existsSync(csvPath)) {
    console.log('[SKIP] Test 01 CSV not found, skipping regression sanity');
    return;
  }

  const full = loadCsvDataset(csvPath, 32, 576, 'regression');
  const { train, val } = full.split(0.8, null);

  const rng = createPrng(2026);
  const model = new FastCortexModel(
    {
      inputDim: 32,
      hiddenDim: 128,
      outputDim: 576,
      numExperts: 4,
      topK: 2,
      useMemory: true,
      learnableRouter: true
    },
    rng
  );

  const trainer = new CpuTrainer({
    model,
    trainData: train,
    valData: val,
    batchSize: 16,
    epochs: 12,
    lr: 0.004,
    minLr: 0.0003,
    warmupSteps: 30,
    weightDecay: 0.001
  });

  const { summary } = trainer.fit();
  assert.ok(
    summary.bestValLoss < summary.initialValLoss * 0.15,
    `Expected val loss to drop sharply: init=${summary.initialValLoss}, best=${summary.bestValLoss}`
  );
  console.log(
    `[PASS] Test 01 regression sanity: valMSE ${summary.initialValLoss} -> ${summary.bestValLoss} in ${summary.elapsedMs} ms (${summary.avgStepsPerSec} steps/sec)`
  );
}

/**
 * Benchmarks 1 full MNIST-scale epoch (60,000 train + 10,000 val, 784 -> 10) on CPU.
 */
function runMnistScaleBenchmark() {
  const rng = createPrng(999);
  const trainCount = 60000;
  const valCount = 10000;
  const inputDim = 784;
  const outputDim = 10;

  const trainInputs = new Uint8Array(trainCount * inputDim);
  const trainTargets = new Uint8Array(trainCount);
  for (let i = 0; i < trainCount; i++) {
    const label = i % 10;
    trainTargets[i] = label;
    // Plant simple class signal so classification accuracy rises even in 1 epoch
    const base = i * inputDim;
    trainInputs[base + label * 70] = 240;
    trainInputs[base + label * 70 + 1] = 220;
    trainInputs[base + ((i * 13) % inputDim)] = 80;
  }

  const valInputs = new Uint8Array(valCount * inputDim);
  const valTargets = new Uint8Array(valCount);
  for (let i = 0; i < valCount; i++) {
    const label = i % 10;
    valTargets[i] = label;
    const base = i * inputDim;
    valInputs[base + label * 70] = 240;
    valInputs[base + label * 70 + 1] = 220;
  }

  const trainData = new CortexDataset({
    inputs: trainInputs,
    targets: trainTargets,
    count: trainCount,
    inputDim,
    targetDim: 1,
    task: 'classification'
  });
  const valData = new CortexDataset({
    inputs: valInputs,
    targets: valTargets,
    count: valCount,
    inputDim,
    targetDim: 1,
    task: 'classification'
  });

  const model = new FastCortexModel(
    {
      inputDim,
      hiddenDim: 128,
      outputDim,
      numExperts: 4,
      topK: 2,
      useMemory: false,
      learnableRouter: true
    },
    rng
  );

  const trainer = new CpuTrainer({
    model,
    trainData,
    valData,
    batchSize: 64,
    epochs: 1,
    lr: 0.003,
    warmupSteps: 20
  });

  const { summary } = trainer.fit();
  const secPerEpoch = summary.elapsedMs / 1000;
  const est10EpochsMin = (secPerEpoch * 10) / 60;

  console.log(
    `[PASS] MNIST-scale CPU benchmark (60k train / 10k val, 784->128->10, topK=2, batch=64, params=${summary.totalParams}):`
  );
  console.log(
    `       1 epoch = ${secPerEpoch.toFixed(2)}s (${summary.avgStepsPerSec} steps/sec, ${summary.avgSamplesPerSec} samples/sec), valAcc=${(summary.bestValAcc * 100).toFixed(1)}%`
  );
  console.log(`       Projected 10-epoch MNIST CPU runtime: ~${est10EpochsMin.toFixed(2)} minutes`);
}

/**
 * Verifies that pausing and resuming training gives bit-identical results to an uninterrupted run.
 */
function runResumeCheck() {
  const make = () => {
    const rng = createPrng(4242);
    const count = 512;
    const inputs = new Float32Array(count * 16);
    const targets = new Uint8Array(count);
    for (let i = 0; i < count; i++) {
      targets[i] = i % 4;
      for (let j = 0; j < 16; j++) inputs[i * 16 + j] = rng() + (j % 4 === targets[i] ? 1 : 0);
    }
    const data = new CortexDataset({ inputs, targets, count, inputDim: 16, targetDim: 1, task: 'classification' });
    const model = new FastCortexModel(
      { inputDim: 16, hiddenDim: 12, outputDim: 4, numExperts: 4, topK: 2, useMemory: true },
      createPrng(99)
    );
    const trainer = new CpuTrainer({ model, trainData: data, valData: data, batchSize: 32, epochs: 4, warmupSteps: 5 });
    return { model, trainer };
  };

  const full = make();
  full.trainer.fit();

  const statePath = path.join(os.tmpdir(), `chittasutra-resume-${process.pid}.json`);
  const a = make();
  // maxSeconds = 0 → pause after the first epoch of each session
  let res = a.trainer.fit({ statePath, maxSeconds: 1e-9 });
  let sessions = 1;
  while (res.paused) {
    const b = make();
    res = b.trainer.fit({ statePath, maxSeconds: 1e-9 });
    a.model = b.model;
    sessions++;
  }
  fs.rmSync(statePath, { force: true });

  const pa = full.model.allParams();
  const pb = a.model.allParams();
  for (let i = 0; i < pa.length; i++) {
    for (let j = 0; j < pa[i].data.length; j++) {
      assert.equal(pb[i].data[j], pa[i].data[j], 'resumed weights differ from uninterrupted run');
    }
  }
  assert.equal(sessions, 4);
  console.log(`[PASS] Pause/resume training: 4 sessions of 1 epoch == 1 uninterrupted run (bit-identical weights)`);
}

runGradientCheck();
runBinaryRoundTripCheck();
runResumeCheck();
runTest01RegressionSanity();
runMnistScaleBenchmark();
