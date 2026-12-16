#!/usr/bin/env node
/**
 * Builds the draw-a-digit demo page from its template.
 *
 *   node scripts/build-mnist-demo.mjs                 # self-contained page, weights embedded
 *   node scripts/build-mnist-demo.mjs --external      # page fetches ./model.safetensors (for Hugging Face Spaces)
 *
 * Inputs:  demo/mnist/demo.src.html, src/io/safetensors.js, src/inference/*.js,
 *          models/chittasutra-mnist/model.safetensors, tests/test_02_mnist/data/mnist_test.ogcd
 * Output:  demo/mnist/index.html (+ model.safetensors copy when --external).
 *          index.html is a build output (4 MB, weights embedded) and is not stored in git.
 */

import fs from 'node:fs';
import path from 'node:path';
import { parseArgs } from 'node:util';
import { fileURLToPath } from 'node:url';
import { loadBinaryDataset } from '../src/dataset-loader.js';
import { CortexClassifier } from '../src/inference/cortex-classifier.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const { values } = parseArgs({
  options: {
    model: { type: 'string', default: 'models/chittasutra-mnist/model.safetensors' },
    out: { type: 'string', default: 'demo/mnist/index.html' },
    samples: { type: 'string', default: '60' },
    external: { type: 'boolean', default: false }
  }
});

// Inline the browser-safe library modules as one global `ChittaSutra` namespace
const modules = ['src/io/safetensors.js', 'src/inference/cortex-classifier.js', 'src/inference/digit-preprocess.js'];
const lib = modules
  .map((m) => {
    const code = fs
      .readFileSync(path.join(root, m), 'utf8')
      .replace(/^import .*?;\s*$/gm, '')
      .replace(/^export\s+(?=(async\s+)?(function|class|const))/gm, '');
    return `// ---- ${m}\n${code}`;
  })
  .join('\n');
const bundle =
  `const ChittaSutra = (() => {\n${lib}\nreturn { encodeSafetensors, decodeSafetensors, CortexClassifier, checkpointToTensors, mnistNormalize };\n})();`;

// A few real MNIST test images for the "Show a test image" button.
// Taken from the converted test set when present (and saved to demo/mnist/samples.json),
// otherwise read from the committed samples.json, so a fresh clone can build the demo.
const samplesPath = path.join(root, 'demo/mnist/samples.json');
const testOgcd = path.join(root, 'tests/test_02_mnist/data/mnist_test.ogcd');
let samples;
if (fs.existsSync(testOgcd)) {
  const test = loadBinaryDataset(testOgcd);
  const count = Math.min(+values.samples, test.count);
  samples = { source: 'ylecun/mnist test split', ids: [], labels: [], images: [] };
  for (let i = 0; i < count; i++) {
    samples.ids.push(i);
    samples.labels.push(test.targets[i]);
    samples.images.push(Buffer.from(test.inputs.subarray(i * 784, (i + 1) * 784)).toString('base64'));
  }
  fs.writeFileSync(samplesPath, JSON.stringify(samples) + '\n');
} else {
  samples = JSON.parse(fs.readFileSync(samplesPath, 'utf8'));
}
const n = samples.images.length;

// Accuracy and speed for every Top-K on the full test set (the demo's K slider shows these).
// Measured when the test set is present and saved to demo/mnist/k-sweep.json; read from there otherwise.
const sweepPath = path.join(root, 'demo/mnist/k-sweep.json');
let sweep;
if (fs.existsSync(testOgcd)) {
  const test = loadBinaryDataset(testOgcd);
  const clf = CortexClassifier.fromSafetensors(new Uint8Array(fs.readFileSync(path.join(root, values.model))));
  const trainedTopK = clf.topK;
  const x = new Float32Array(test.inputDim);
  sweep = { dataset: 'ylecun/mnist test split', images: test.count, trainedTopK, totalParams: clf.numParams, rows: [] };
  const pixels = (i) => {
    for (let j = 0; j < x.length; j++) x[j] = test.inputs[i * x.length + j] / 255;
    return x;
  };
  // Timing: warm up, then keep the fastest of 3 passes over 2,000 images (single-run timings are noisy)
  const timeK = (k) => {
    clf.setTopK(k);
    let best = Infinity;
    for (let pass = 0; pass < 3; pass++) {
      const t0 = performance.now();
      for (let i = 0; i < 2000; i++) clf.predict(pixels(i));
      best = Math.min(best, (performance.now() - t0) / 2000);
    }
    return best;
  };
  for (let k = 1; k <= clf.numExperts; k++) timeK(k); // warm-up for every K
  for (let k = 1; k <= clf.numExperts; k++) {
    clf.setTopK(k);
    let correct = 0;
    let leadWeight = 0;
    for (let i = 0; i < test.count; i++) {
      const out = clf.predict(pixels(i));
      if (out.label === test.targets[i]) correct++;
      leadWeight += out.experts[0].weight;
    }
    sweep.rows.push({
      k,
      correct,
      accuracy: Number((correct / test.count).toFixed(5)),
      activeParams: clf.activeParams(k),
      avgLeadExpertWeight: Number((leadWeight / test.count).toFixed(5)),
      msPerImageNode: Number(timeK(k).toFixed(4))
    });
  }
  fs.writeFileSync(sweepPath, JSON.stringify(sweep, null, 2) + '\n');
} else {
  sweep = JSON.parse(fs.readFileSync(sweepPath, 'utf8'));
}

const modelPath = path.join(root, values.model);
const modelBytes = fs.readFileSync(modelPath);
const outPath = path.join(root, values.out);
let html = fs.readFileSync(path.join(root, 'demo/mnist/demo.src.html'), 'utf8');
html = html
  .replace('/*__CHITTASUTRA_LIB__*/', () => bundle)
  .replace('__SAMPLES__', () => JSON.stringify(samples))
  .replace('__KSWEEP__', () => JSON.stringify(sweep))
  .replace('__MODEL_URL__', () => (values.external ? './model.safetensors' : ''))
  .replace('__MODEL_B64__', () => (values.external ? '' : modelBytes.toString('base64')));

fs.mkdirSync(path.dirname(outPath), { recursive: true });
fs.writeFileSync(outPath, html);
if (values.external) fs.copyFileSync(modelPath, path.join(path.dirname(outPath), 'model.safetensors'));

console.log(`[PASS] ${path.relative(root, outPath)} · ${(html.length / 1e6).toFixed(2)} MB · ${n} sample images · Top-K sweep ${sweep.rows.map((r) => `K${r.k}=${(r.accuracy * 100).toFixed(2)}%`).join(' ')} · model ${values.external ? 'fetched from ./model.safetensors' : 'embedded'}`);
