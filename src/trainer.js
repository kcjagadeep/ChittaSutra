import fs from 'node:fs';
import path from 'node:path';
import { createPrng } from './dataset-loader.js';
import { FastAdamW } from './fast-cortex.js';
import { clipGradNorm, mseLossInto, softmaxCrossEntropyInto } from './fast-ops.js';

/**
 * Reusable CPU training orchestrator for FastCortexModel with warmup + cosine LR,
 * gradient clipping, sparse expert updates, and real-time throughput/accuracy telemetry.
 */
export class CpuTrainer {
  /**
   * @param {object} opts
   * @param {import('./fast-cortex.js').FastCortexModel} opts.model
   * @param {import('./dataset-loader.js').CortexDataset} opts.trainData
   * @param {import('./dataset-loader.js').CortexDataset} opts.valData
   * @param {number} [opts.batchSize=64]
   * @param {number} [opts.epochs=10]
   * @param {number} [opts.lr=0.003]
   * @param {number} [opts.minLr=0.0002]
   * @param {number} [opts.warmupSteps=50]
   * @param {number} [opts.weightDecay=0.001]
   * @param {number} [opts.maxGradNorm=2.0]
   * @param {boolean} [opts.sparseGrad=true]
   * @param {number} [opts.evalChunkSize=256]
   * @param {number} [opts.seed=20261215]
   * @param {(info: object) => void} [opts.onEpochEnd]
   */
  constructor(opts) {
    this.model = opts.model;
    this.trainData = opts.trainData;
    this.valData = opts.valData;
    this.batchSize = opts.batchSize ?? 64;
    this.epochs = opts.epochs ?? 10;
    this.lr = opts.lr ?? 0.003;
    this.minLr = opts.minLr ?? 0.0002;
    this.warmupSteps = opts.warmupSteps ?? 50;
    this.weightDecay = opts.weightDecay ?? 0.001;
    this.maxGradNorm = opts.maxGradNorm ?? 2.0;
    this.sparseGrad = opts.sparseGrad ?? true;
    this.evalChunkSize = opts.evalChunkSize ?? 256;
    this.seed = opts.seed ?? 20261215;
    this.onEpochEnd = opts.onEpochEnd ?? null;

    this.optimizer = new FastAdamW(this.model.allParams(), {
      lr: this.lr,
      weightDecay: this.weightDecay
    });
  }

  /**
   * Cosine annealing learning rate with linear warmup.
   * @param {number} step
   * @param {number} totalSteps
   * @returns {number}
   */
  getLr(step, totalSteps) {
    if (this.warmupSteps > 0 && step <= this.warmupSteps) {
      return this.lr * (step / this.warmupSteps);
    }
    const decaySteps = Math.max(1, totalSteps - this.warmupSteps);
    const progress = Math.min(1, Math.max(0, (step - this.warmupSteps) / decaySteps));
    const cosine = 0.5 * (1 + Math.cos(Math.PI * progress));
    return this.minLr + (this.lr - this.minLr) * cosine;
  }

  /**
   * Evaluates loss (and accuracy if classification) over a dataset in chunks.
   * @param {import('./dataset-loader.js').CortexDataset} dataset
   * @returns {{ loss: number, accuracy: number | null }}
   */
  evaluate(dataset) {
    const chunkMax = Math.min(this.evalChunkSize, dataset.count);
    const xBuf = new Float32Array(chunkMax * dataset.inputDim);
    const yBuf = new Float32Array(chunkMax * dataset.targetDim);
    const indices = new Int32Array(chunkMax);

    let totalLoss = 0;
    let totalCorrect = 0;
    const isCls = dataset.task === 'classification';

    for (let start = 0; start < dataset.count; start += chunkMax) {
      const b = Math.min(chunkMax, dataset.count - start);
      for (let i = 0; i < b; i++) indices[i] = start + i;
      dataset.fillBatch(indices, 0, b, xBuf, yBuf);

      const { pred } = this.model.forward(xBuf, b, false);
      if (isCls) {
        const res = softmaxCrossEntropyInto(pred, yBuf, b, this.model.outputDim, null);
        totalLoss += res.loss * b;
        totalCorrect += res.accuracy * b;
      } else {
        const mse = mseLossInto(pred, yBuf, b * this.model.outputDim, null);
        totalLoss += mse * b;
      }
    }

    return {
      loss: totalLoss / Math.max(1, dataset.count),
      accuracy: isCls ? totalCorrect / Math.max(1, dataset.count) : null
    };
  }

  /**
   * Runs multi-epoch CPU training and returns metrics + best checkpoint.
   *
   * Resumable: pass `statePath` (and optionally `maxSeconds`). When the time budget
   * would be exceeded, training stops at the next epoch boundary, saves the full
   * state (weights, AdamW moments, progress, history, best checkpoint) and returns
   * `{ paused: true }`. Calling `fit()` again with the same `statePath` continues
   * exactly where it stopped, with identical results to an uninterrupted run.
   *
   * @param {{ checkpointPath?: string, metricsPath?: string, statePath?: string, maxSeconds?: number }} [savePaths]
   * @returns {{ summary: object | null, bestCheckpoint: object, paused: boolean, epochsDone: number }}
   */
  fit(savePaths = {}) {
    const sessionStart = performance.now();
    const trainCount = this.trainData.count;
    const stepsPerEpoch = Math.max(1, Math.floor(trainCount / this.batchSize));
    const totalSteps = stepsPerEpoch * this.epochs;
    const rng = createPrng(this.seed);

    const indices = new Int32Array(trainCount);
    for (let i = 0; i < trainCount; i++) indices[i] = i;

    const xBuf = new Float32Array(this.batchSize * this.trainData.inputDim);
    const yBuf = new Float32Array(this.batchSize * this.trainData.targetDim);
    const isCls = this.trainData.task === 'classification';

    let startEpoch = 1;
    let globalStep = 0;
    let totalSamples = 0;
    let trainMs = 0;
    let history = [];
    let initialVal;
    let bestValLoss;
    let bestValAcc;
    let bestEpoch = 0;
    let bestCheckpoint;

    const resumed = savePaths.statePath && fs.existsSync(savePaths.statePath);
    if (resumed) {
      const st = JSON.parse(fs.readFileSync(savePaths.statePath, 'utf8'));
      if (st.format !== 'chittasutra-trainer-state-v1') throw new Error('Unknown trainer state format');
      if (st.epochs !== this.epochs || st.batchSize !== this.batchSize || st.seed !== this.seed || st.trainCount !== trainCount) {
        throw new Error('Trainer state does not match this configuration; delete it to start over');
      }
      const params = this.model.allParams();
      params.forEach((p, i) => p.data.set(decodeF32(st.params[i])));
      this.optimizer.t = st.optimizer.t;
      st.optimizer.m.forEach((m, i) => this.optimizer.m[i].set(decodeF32(m)));
      st.optimizer.v.forEach((v, i) => this.optimizer.v[i].set(decodeF32(v)));
      if (st.fireCounts) this.model.fireCounts = st.fireCounts.slice();
      if (st.memory && this.model.workingMemory) {
        this.model.workingMemory.set(decodeF32(st.memory.working));
        this.model.episodic.data.set(decodeF32(st.memory.episodic));
        this.model.episodic.cursor = st.memory.cursor;
        this.model.episodic.count = st.memory.count;
      }
      startEpoch = st.epochsDone + 1;
      globalStep = st.globalStep;
      totalSamples = st.totalSamples;
      trainMs = st.trainMs;
      history = st.history;
      initialVal = st.initialVal;
      bestValLoss = st.bestValLoss;
      bestValAcc = st.bestValAcc;
      bestEpoch = st.bestEpoch;
      bestCheckpoint = st.bestCheckpoint;
      // Replay the shuffles of completed epochs so the data order is identical
      for (let e = 1; e < startEpoch; e++) shuffleInPlace(indices, rng);
    } else {
      initialVal = this.evaluate(this.valData);
      bestValLoss = initialVal.loss;
      bestValAcc = initialVal.accuracy;
      bestCheckpoint = this.model.toCheckpoint();
    }

    const saveState = (epochsDone) => {
      const params = this.model.allParams();
      const state = {
        format: 'chittasutra-trainer-state-v1',
        epochs: this.epochs,
        batchSize: this.batchSize,
        seed: this.seed,
        trainCount,
        epochsDone,
        globalStep,
        totalSamples,
        trainMs,
        history,
        initialVal,
        bestValLoss,
        bestValAcc,
        bestEpoch,
        bestCheckpoint,
        fireCounts: this.model.fireCounts.slice(),
        memory: this.model.workingMemory
          ? {
              working: encodeF32(this.model.workingMemory),
              episodic: encodeF32(this.model.episodic.data),
              cursor: this.model.episodic.cursor,
              count: this.model.episodic.count
            }
          : null,
        params: params.map((p) => encodeF32(p.data)),
        optimizer: {
          t: this.optimizer.t,
          m: this.optimizer.m.map(encodeF32),
          v: this.optimizer.v.map(encodeF32)
        }
      };
      fs.mkdirSync(path.dirname(savePaths.statePath), { recursive: true });
      const tmp = `${savePaths.statePath}.tmp`;
      fs.writeFileSync(tmp, JSON.stringify(state));
      fs.renameSync(tmp, savePaths.statePath);
    };

    let lastEpochMs = 0;
    for (let epoch = startEpoch; epoch <= this.epochs; epoch++) {
      // Stop before an epoch that would overrun the session's time budget
      if (savePaths.statePath && savePaths.maxSeconds && epoch > startEpoch) {
        const usedMs = performance.now() - sessionStart;
        if (usedMs + lastEpochMs * 1.15 > savePaths.maxSeconds * 1000) {
          saveState(epoch - 1);
          return { summary: null, bestCheckpoint, paused: true, epochsDone: epoch - 1 };
        }
      }

      shuffleInPlace(indices, rng);
      const epStart = performance.now();
      let epLossSum = 0;
      let epAccSum = 0;

      for (let s = 0; s < stepsPerEpoch; s++) {
        globalStep += 1;
        const offset = s * this.batchSize;
        this.trainData.fillBatch(indices, offset, this.batchSize, xBuf, yBuf);

        const { pred, predGrad, selected, activeSet } = this.model.forward(
          xBuf,
          this.batchSize,
          true
        );

        let batchLoss = 0;
        if (isCls) {
          const res = softmaxCrossEntropyInto(
            pred,
            yBuf,
            this.batchSize,
            this.model.outputDim,
            predGrad
          );
          batchLoss = res.loss;
          epAccSum += res.accuracy;
        } else {
          batchLoss = mseLossInto(pred, yBuf, this.batchSize * this.model.outputDim, predGrad);
        }

        this.model.zeroGrad(this.sparseGrad ? activeSet : null);
        this.model.backward(this.batchSize, selected);

        if (this.maxGradNorm > 0) {
          clipGradNorm(this.sparseGrad ? Array.from(activeSet) : this.model.allParams(), this.maxGradNorm);
        }

        const currentLr = this.getLr(globalStep, totalSteps);
        this.optimizer.step(this.sparseGrad ? activeSet : null, currentLr);

        epLossSum += batchLoss;
        totalSamples += this.batchSize;
      }

      const epMs = performance.now() - epStart;
      const valRes = this.evaluate(this.valData);
      lastEpochMs = performance.now() - epStart;
      trainMs += lastEpochMs;
      const trainLoss = epLossSum / stepsPerEpoch;
      const trainAcc = isCls ? epAccSum / stepsPerEpoch : null;

      const improved = isCls
        ? valRes.accuracy > (bestValAcc ?? -1) ||
          (valRes.accuracy === bestValAcc && valRes.loss < bestValLoss)
        : valRes.loss < bestValLoss;

      if (improved) {
        bestValLoss = valRes.loss;
        bestValAcc = valRes.accuracy;
        bestEpoch = epoch;
        bestCheckpoint = this.model.toCheckpoint();
      }

      const record = {
        epoch,
        step: globalStep,
        lr: Number(this.getLr(globalStep, totalSteps).toFixed(6)),
        trainLoss: Number(trainLoss.toFixed(6)),
        trainAcc: trainAcc !== null ? Number(trainAcc.toFixed(5)) : null,
        valLoss: Number(valRes.loss.toFixed(6)),
        valAcc: valRes.accuracy !== null ? Number(valRes.accuracy.toFixed(5)) : null,
        epochMs: Number(epMs.toFixed(1)),
        stepsPerSec: Number(((stepsPerEpoch / epMs) * 1000).toFixed(1)),
        samplesPerSec: Number((((stepsPerEpoch * this.batchSize) / epMs) * 1000).toFixed(0))
      };
      history.push(record);
      if (this.onEpochEnd) this.onEpochEnd(record);
    }

    const summary = {
      totalParams: this.model.allParams().reduce((acc, p) => acc + p.data.length, 0),
      task: this.trainData.task,
      trainSamples: trainCount,
      valSamples: this.valData.count,
      epochs: this.epochs,
      batchSize: this.batchSize,
      totalSteps: globalStep,
      elapsedMs: Number(trainMs.toFixed(1)),
      avgStepsPerSec: Number(((globalStep / trainMs) * 1000).toFixed(1)),
      avgSamplesPerSec: Number(((totalSamples / trainMs) * 1000).toFixed(0)),
      initialValLoss: Number(initialVal.loss.toFixed(6)),
      initialValAcc: initialVal.accuracy !== null ? Number(initialVal.accuracy.toFixed(5)) : null,
      bestEpoch,
      bestValLoss: Number(bestValLoss.toFixed(6)),
      bestValAcc: bestValAcc !== null ? Number(bestValAcc.toFixed(5)) : null,
      expertFireCounts: this.model.fireCounts.slice(),
      resumed: Boolean(resumed),
      history
    };

    if (savePaths.checkpointPath) {
      fs.mkdirSync(path.dirname(savePaths.checkpointPath), { recursive: true });
      fs.writeFileSync(
        savePaths.checkpointPath,
        JSON.stringify({ ...bestCheckpoint, training: summary }),
        'utf8'
      );
    }
    if (savePaths.metricsPath) {
      fs.mkdirSync(path.dirname(savePaths.metricsPath), { recursive: true });
      fs.writeFileSync(savePaths.metricsPath, JSON.stringify(summary, null, 2), 'utf8');
    }
    if (savePaths.statePath) saveState(this.epochs);

    return { summary, bestCheckpoint, paused: false, epochsDone: this.epochs };
  }
}

function shuffleInPlace(indices, rng) {
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = indices[i];
    indices[i] = indices[j];
    indices[j] = tmp;
  }
}

function encodeF32(arr) {
  return Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString('base64');
}

function decodeF32(b64) {
  const buf = Buffer.from(b64, 'base64');
  const out = new Float32Array(buf.byteLength / 4);
  new Uint8Array(out.buffer).set(buf);
  return out;
}
