#!/usr/bin/env node
/**
 * ChittaSutra CLI — export a trained FastCortexModel checkpoint to safetensors.
 *
 *   node scripts/export-safetensors.mjs \
 *     --checkpoint tests/test_02_mnist/outputs/h256-e8/checkpoint.json \
 *     --output models/chittasutra-mnist/model.safetensors \
 *     [--report tests/test_02_mnist/outputs/h256-e8/report.json] [--labels 0,1,2,3,4,5,6,7,8,9]
 *
 * Writes model.safetensors (Float32 weights + metadata) and config.json next to it.
 * Load it anywhere with CortexClassifier.fromSafetensors(bytes).
 */

import fs from 'node:fs';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { encodeSafetensors } from '../src/io/safetensors.js';
import { checkpointToTensors } from '../src/inference/cortex-classifier.js';

const { values } = parseArgs({
  options: {
    checkpoint: { type: 'string' },
    output: { type: 'string' },
    report: { type: 'string' },
    labels: { type: 'string' }
  }
});
if (!values.checkpoint || !values.output) {
  console.log('Usage: node scripts/export-safetensors.mjs --checkpoint <checkpoint.json> --output <model.safetensors> [--report report.json] [--labels a,b,c]');
  process.exit(1);
}

const ckpt = JSON.parse(fs.readFileSync(values.checkpoint, 'utf8'));
if (ckpt.format !== 'offgrid-fast-cortex-v1') throw new Error(`Unsupported checkpoint format: ${ckpt.format}`);
const arch = {
  inputDim: ckpt.architecture.inputDim,
  hiddenDim: ckpt.architecture.hiddenDim,
  outputDim: ckpt.architecture.outputDim,
  numExperts: ckpt.architecture.numExperts,
  topK: ckpt.architecture.topK
};
if (ckpt.architecture.useMemory) {
  console.warn('Warning: this model was trained with episodic memory; exported inference runs without it.');
}

const labels = values.labels
  ? values.labels.split(',')
  : Array.from({ length: arch.outputDim }, (_, i) => String(i));
const report = values.report ? JSON.parse(fs.readFileSync(values.report, 'utf8')) : null;

const metadata = {
  format: 'chittasutra-cortex-classifier-v1',
  framework: 'ChittaSutra (https://github.com/kcjagadeep/ChittaSutra)',
  architecture: JSON.stringify(arch),
  labels: JSON.stringify(labels),
  input: 'Float32 vector in [0, 1] (pixels / 255)'
};
if (report) {
  metadata.test_accuracy = String(report.test.accuracy);
  metadata.dataset = report.dataset;
  metadata.training = JSON.stringify({ ...report.training, hardware: report.hardware, config: report.config });
}

const bytes = encodeSafetensors(checkpointToTensors(ckpt), metadata);
fs.mkdirSync(path.dirname(values.output), { recursive: true });
fs.writeFileSync(values.output, bytes);

const config = {
  model_type: 'chittasutra-cortex-classifier',
  framework: 'ChittaSutra',
  ...arch,
  routing: 'per-input Top-K softmax over expert scores',
  activation: 'relu',
  labels,
  input_preprocessing: 'grayscale 28x28, values / 255; digit fitted into 20x20 and centred by mass (MNIST style)'
};
fs.writeFileSync(path.join(path.dirname(values.output), 'config.json'), JSON.stringify(config, null, 2) + '\n');

const params = Object.values(checkpointToTensors(ckpt)).reduce((s, t) => s + t.data.length, 0);
console.log(`[PASS] ${values.output}`);
console.log(`       ${params.toLocaleString()} params · ${(bytes.length / 1e6).toFixed(2)} MB · ${Object.keys(checkpointToTensors(ckpt)).length} tensors`);
console.log(`       config: ${path.join(path.dirname(values.output), 'config.json')}`);
