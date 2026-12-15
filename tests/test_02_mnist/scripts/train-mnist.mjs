#!/usr/bin/env node
/**
 * Test 02 — train a ChittaSutra model on real MNIST, on CPU, in pure JavaScript.
 *
 *   npm run test02:prepare          # once: Parquet → .ogcd
 *   npm run test02:train            # default config
 *   node tests/test_02_mnist/scripts/train-mnist.mjs --hidden 256 --experts 8 --epochs 15 --name h256-e8
 *
 * Long runs can be split into sessions: `--max-seconds 600` pauses at the next
 * epoch boundary after ~10 minutes; run the same command again to resume
 * (results are bit-identical to one uninterrupted run). `--fresh` starts over.
 *
 * Protocol (kept honest on purpose):
 *   - 60,000 training images are split into 55,000 train + 5,000 validation.
 *   - The best epoch is chosen on validation accuracy only.
 *   - The 10,000-image test set is used exactly once, at the end, one image at a
 *     time (batch size 1), the same way the browser demo will run the model.
 *
 * Outputs (tests/test_02_mnist/outputs/<name>/):
 *   checkpoint.json   best model weights + training summary
 *   metrics.json      per-epoch history
 *   report.json       test accuracy, confusion matrix, per-class scores, hardware, timings
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { fileURLToPath } from 'node:url';
import {
  CpuTrainer,
  FastCortexModel,
  createPrng,
  loadBinaryDataset,
  convertImageParquetToOgcd
} from '../../../src/index.js';
import { classificationReport, splitDataset } from '../../../src/metrics.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const testDir = path.resolve(here, '..');

const { values: a } = parseArgs({
  options: {
    hidden: { type: 'string', default: '256' },
    experts: { type: 'string', default: '4' },
    topk: { type: 'string', default: '2' },
    epochs: { type: 'string', default: '15' },
    batch: { type: 'string', default: '64' },
    lr: { type: 'string', default: '0.003' },
    'min-lr': { type: 'string', default: '0.0001' },
    'weight-decay': { type: 'string', default: '0.0005' },
    val: { type: 'string', default: '5000' },
    seed: { type: 'string', default: '2026' },
    name: { type: 'string' },
    'cpu-label': { type: 'string' },
    'max-seconds': { type: 'string' },
    fresh: { type: 'boolean', default: false }
  }
});

const cfg = {
  hiddenDim: +a.hidden,
  numExperts: +a.experts,
  topK: +a.topk,
  epochs: +a.epochs,
  batchSize: +a.batch,
  lr: +a.lr,
  minLr: +a['min-lr'],
  weightDecay: +a['weight-decay'],
  valCount: +a.val,
  seed: +a.seed
};
const runName = a.name ?? `h${cfg.hiddenDim}-e${cfg.numExperts}-k${cfg.topK}`;
const outDir = path.join(testDir, 'outputs', runName);

// ---------------------------------------------------------------- data
const trainOgcd = path.join(testDir, 'data/mnist_train.ogcd');
const testOgcd = path.join(testDir, 'data/mnist_test.ogcd');
for (const [ogcd, split] of [[trainOgcd, 'train'], [testOgcd, 'test']]) {
  if (fs.existsSync(ogcd)) continue;
  const parquet = path.join(testDir, `data/raw/${split}-00000-of-00001.parquet`);
  if (!fs.existsSync(parquet)) {
    console.error(`Missing ${parquet}. Download ylecun/mnist from Hugging Face into tests/test_02_mnist/data/raw/.`);
    process.exit(1);
  }
  console.log(`Preparing ${split} split from Parquet...`);
  convertImageParquetToOgcd({ inputs: [parquet], output: ogcd });
}

const full = loadBinaryDataset(trainOgcd);
const test = loadBinaryDataset(testOgcd);
const [train, val] = splitDataset(full, full.count - cfg.valCount);

// ---------------------------------------------------------------- model
const model = new FastCortexModel(
  {
    inputDim: full.inputDim,
    hiddenDim: cfg.hiddenDim,
    outputDim: 10,
    numExperts: cfg.numExperts,
    topK: cfg.topK,
    useMemory: false,
    learnableRouter: true
  },
  createPrng(cfg.seed)
);
const totalParams = model.allParams().reduce((s, p) => s + p.data.length, 0);

function detectCpu() {
  if (a['cpu-label']) return a['cpu-label'];
  const model = os.cpus()[0]?.model?.trim();
  if (model && model !== 'unknown') return model;
  try {
    // Linux on Apple hardware (e.g. a VM on a Mac) reports implementer 0x61 = Apple
    if (/CPU implementer\s*:\s*0x61/.test(fs.readFileSync('/proc/cpuinfo', 'utf8'))) return 'Apple Silicon';
  } catch {}
  return 'unknown CPU';
}

const hardware = {
  cpu: detectCpu(),
  logicalCores: os.cpus().length,
  threadsUsed: 1,
  platform: `${os.platform()} ${os.release()}`,
  arch: os.arch(),
  memoryGB: Number((os.totalmem() / 1e9).toFixed(1)),
  node: process.version,
  gpu: 'none'
};

console.log(`ChittaSutra · Test 02 · MNIST · run "${runName}"`);
console.log(`  model: 784 → ${cfg.hiddenDim} → Top-${cfg.topK} of ${cfg.numExperts} experts → 10 · ${totalParams.toLocaleString()} params`);
console.log(`  data:  ${train.count.toLocaleString()} train · ${val.count.toLocaleString()} val · ${test.count.toLocaleString()} test`);
console.log(`  cpu:   ${hardware.cpu} · ${hardware.arch} · ${hardware.node} · 1 thread · no GPU\n`);

// ---------------------------------------------------------------- train
const trainer = new CpuTrainer({
  model,
  trainData: train,
  valData: val,
  batchSize: cfg.batchSize,
  epochs: cfg.epochs,
  lr: cfg.lr,
  minLr: cfg.minLr,
  weightDecay: cfg.weightDecay,
  warmupSteps: 100,
  seed: cfg.seed,
  onEpochEnd(r) {
    console.log(
      `  epoch ${String(r.epoch).padStart(2)}  train acc ${(r.trainAcc * 100).toFixed(2)}%  ` +
        `val acc ${(r.valAcc * 100).toFixed(2)}%  val loss ${r.valLoss.toFixed(4)}  ` +
        `${(r.epochMs / 1000).toFixed(1)}s  ${r.samplesPerSec.toLocaleString()} samples/s`
    );
  }
});

fs.mkdirSync(outDir, { recursive: true });
const statePath = path.join(outDir, 'trainer-state.json');
if (a.fresh) fs.rmSync(statePath, { force: true });
if (fs.existsSync(statePath)) {
  const done = JSON.parse(fs.readFileSync(statePath, 'utf8')).epochsDone;
  console.log(`  resuming after epoch ${done} of ${cfg.epochs} (use --fresh to start over)\n`);
}
const { summary, bestCheckpoint, paused, epochsDone } = trainer.fit({
  checkpointPath: path.join(outDir, 'checkpoint.json'),
  metricsPath: path.join(outDir, 'metrics.json'),
  statePath,
  maxSeconds: a['max-seconds'] ? +a['max-seconds'] : undefined
});
if (paused) {
  console.log(`\n[PAUSED] after epoch ${epochsDone} of ${cfg.epochs}. Run the same command again to continue.`);
  process.exit(0);
}

// ---------------------------------------------------------------- test (once, per sample)
const best = FastCortexModel.fromCheckpoint(bestCheckpoint);
const rep = classificationReport(best, test, { batchSize: 1 });

const report = {
  run: runName,
  dataset: 'ylecun/mnist (Hugging Face)',
  protocol: 'best epoch chosen on 5k validation split; test set evaluated once, one image at a time',
  config: cfg,
  totalParams,
  activeParamsPerSample:
    full.inputDim * cfg.numExperts + full.inputDim * cfg.hiddenDim + cfg.hiddenDim +
    cfg.topK * (cfg.hiddenDim * cfg.hiddenDim + cfg.hiddenDim) + cfg.hiddenDim * 10 + 10,
  checkpointBytes: fs.statSync(path.join(outDir, 'checkpoint.json')).size,
  hardware,
  training: {
    epochs: cfg.epochs,
    bestEpoch: summary.bestEpoch,
    bestValAcc: summary.bestValAcc,
    wallClockSeconds: Number((summary.elapsedMs / 1000).toFixed(1)),
    avgSamplesPerSec: summary.avgSamplesPerSec
  },
  test: {
    images: rep.count,
    correct: rep.correct,
    accuracy: Number(rep.accuracy.toFixed(5)),
    errorRate: Number(rep.errorRate.toFixed(5)),
    avgLatencyMs: Number(rep.avgLatencyMs.toFixed(4)),
    perClass: rep.perClass.map((c) => ({
      label: c.label,
      support: c.support,
      recall: Number(c.recall.toFixed(4)),
      precision: Number(c.precision.toFixed(4))
    })),
    confusion: rep.confusion,
    expertUse: rep.expertUse
  },
  finishedAt: new Date().toISOString()
};
fs.writeFileSync(path.join(outDir, 'report.json'), JSON.stringify(report, null, 2));

const mins = summary.elapsedMs / 60000;
console.log(`\n[PASS] Test 02 "${runName}"`);
console.log(`       TEST ACCURACY: ${(rep.accuracy * 100).toFixed(2)}%  (${rep.correct.toLocaleString()} / ${rep.count.toLocaleString()} images, one at a time)`);
console.log(`       best val acc ${(summary.bestValAcc * 100).toFixed(2)}% at epoch ${summary.bestEpoch} of ${cfg.epochs}`);
console.log(`       trained in ${mins.toFixed(1)} min on ${hardware.cpu} (1 thread, no GPU) · ${summary.avgSamplesPerSec.toLocaleString()} samples/s`);
console.log(`       inference ${rep.avgLatencyMs.toFixed(3)} ms per image · ${totalParams.toLocaleString()} params`);
console.log(`       outputs: ${path.relative(process.cwd(), outDir)}/`);
