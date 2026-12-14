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
   * Runs full multi-epoch CPU training and returns metrics + best checkpoint.
   * @param {{ checkpointPath?: string, metricsPath?: string }} [savePaths]
   */
  fit(savePaths = {}) {
    const trainCount = this.trainData.count;
    const stepsPerEpoch = Math.max(1, Math.floor(trainCount / this.batchSize));
    const totalSteps = stepsPerEpoch * this.epochs;
    const rng = createPrng(this.seed);

    const indices = new Int32Array(trainCount);
    for (let i = 0; i < trainCount; i++) indices[i] = i;

    const xBuf = new Float32Array(this.batchSize * this.trainData.inputDim);
    const yBuf = new Float32Array(this.batchSize * this.trainData.targetDim);
    const isCls = this.trainData.task === 'classification';

    const initialVal = this.evaluate(this.valData);
    let bestValLoss = initialVal.loss;
    let bestValAcc = initialVal.accuracy;
    let bestEpoch = 0;
    let bestCheckpoint = this.model.toCheckpoint();

    const history = [];
    let globalStep = 0;
    let totalSamples = 0;
    const tStart = performance.now();

    for (let epoch = 1; epoch <= this.epochs; epoch++) {
      // Seeded shuffle each epoch
      for (let i = trainCount - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = indices[i];
        indices[i] = indices[j];
        indices[j] = tmp;
      }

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

    const totalMs = performance.now() - tStart;
    const summary = {
      totalParams: this.model.allParams().reduce((acc, p) => acc + p.data.length, 0),
      task: this.trainData.task,
      trainSamples: trainCount,
      valSamples: this.valData.count,
      epochs: this.epochs,
      batchSize: this.batchSize,
      totalSteps: globalStep,
      elapsedMs: Number(totalMs.toFixed(1)),
      avgStepsPerSec: Number(((globalStep / totalMs) * 1000).toFixed(1)),
      avgSamplesPerSec: Number(((totalSamples / totalMs) * 1000).toFixed(0)),
      initialValLoss: Number(initialVal.loss.toFixed(6)),
      initialValAcc: initialVal.accuracy !== null ? Number(initialVal.accuracy.toFixed(5)) : null,
      bestEpoch,
      bestValLoss: Number(bestValLoss.toFixed(6)),
      bestValAcc: bestValAcc !== null ? Number(bestValAcc.toFixed(5)) : null,
      expertFireCounts: this.model.fireCounts.slice(),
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

    return { summary, bestCheckpoint };
  }
}
