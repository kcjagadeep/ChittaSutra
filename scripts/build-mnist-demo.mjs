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

const modelPath = path.join(root, values.model);
const modelBytes = fs.readFileSync(modelPath);
const outPath = path.join(root, values.out);
let html = fs.readFileSync(path.join(root, 'demo/mnist/demo.src.html'), 'utf8');
html = html
  .replace('/*__CHITTASUTRA_LIB__*/', () => bundle)
  .replace('__SAMPLES__', () => JSON.stringify(samples))
  .replace('__MODEL_URL__', () => (values.external ? './model.safetensors' : ''))
  .replace('__MODEL_B64__', () => (values.external ? '' : modelBytes.toString('base64')));

fs.mkdirSync(path.dirname(outPath), { recursive: true });
fs.writeFileSync(outPath, html);
if (values.external) fs.copyFileSync(modelPath, path.join(path.dirname(outPath), 'model.safetensors'));

console.log(`[PASS] ${path.relative(root, outPath)} · ${(html.length / 1e6).toFixed(2)} MB · ${n} sample images · model ${values.external ? 'fetched from ./model.safetensors' : 'embedded'}`);
