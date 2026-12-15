/**
 * ChittaSutra metrics — honest evaluation helpers (zero dependencies).
 *
 *   const report = classificationReport(model, testData);
 *   report.accuracy;        // per-sample (deployment-style) accuracy
 *   report.confusion;       // [actual][predicted] counts
 *   report.perClass;        // [{ label, support, accuracy, precision, recall }]
 *   report.avgLatencyMs;    // mean single-sample inference time
 *
 * By default every sample is evaluated on its own (batch size 1), exactly as a
 * deployed model sees inputs. This matters for FastCortexModel because expert
 * routing is decided per forward call. Pass `{ batchSize: 256 }` for a faster
 * batched estimate.
 */

/**
 * @param {import('./fast-cortex.js').FastCortexModel} model
 * @param {import('./dataset-loader.js').CortexDataset} dataset - classification dataset
 * @param {{ batchSize?: number, numClasses?: number }} [opts]
 */
export function classificationReport(model, dataset, opts = {}) {
  if (dataset.task !== 'classification') throw new Error('classificationReport needs a classification dataset');
  const numClasses = opts.numClasses ?? model.outputDim;
  const batch = Math.max(1, opts.batchSize ?? 1);
  const inDim = dataset.inputDim;
  const x = new Float32Array(batch * inDim);
  const y = new Float32Array(batch);
  const idx = new Int32Array(batch);
  const confusion = Array.from({ length: numClasses }, () => new Array(numClasses).fill(0));
  const expertUse = new Array(model.numExperts ?? 0).fill(0);

  let correct = 0;
  const t0 = performance.now();
  for (let start = 0; start < dataset.count; start += batch) {
    const b = Math.min(batch, dataset.count - start);
    for (let i = 0; i < b; i++) idx[i] = start + i;
    dataset.fillBatch(idx, 0, b, x, y);
    const { pred, selected } = model.forward(x, b, false);
    if (selected) for (const s of selected) expertUse[s.index] += b;
    for (let i = 0; i < b; i++) {
      let best = 0;
      const off = i * numClasses;
      for (let k = 1; k < numClasses; k++) if (pred[off + k] > pred[off + best]) best = k;
      const actual = y[i];
      confusion[actual][best]++;
      if (best === actual) correct++;
    }
  }
  const elapsedMs = performance.now() - t0;

  const perClass = confusion.map((row, label) => {
    const support = row.reduce((a, v) => a + v, 0);
    const tp = row[label];
    const predicted = confusion.reduce((a, r) => a + r[label], 0);
    return {
      label,
      support,
      recall: support ? tp / support : 0,
      precision: predicted ? tp / predicted : 0
    };
  });

  return {
    count: dataset.count,
    correct,
    accuracy: correct / dataset.count,
    errorRate: 1 - correct / dataset.count,
    batchSize: batch,
    elapsedMs,
    avgLatencyMs: elapsedMs / dataset.count,
    confusion,
    perClass,
    expertUse
  };
}

/**
 * Splits a dataset into two contiguous views without copying (e.g. train / validation).
 * @param {import('./dataset-loader.js').CortexDataset} dataset
 * @param {number} firstCount - samples in the first part
 * @returns {[import('./dataset-loader.js').CortexDataset, import('./dataset-loader.js').CortexDataset]}
 */
export function splitDataset(dataset, firstCount) {
  const Ctor = dataset.constructor;
  const make = (a, b) =>
    new Ctor({
      inputs: dataset.inputs.subarray(a * dataset.inputDim, b * dataset.inputDim),
      targets: dataset.targets.subarray(a * dataset.targetDim, b * dataset.targetDim),
      count: b - a,
      inputDim: dataset.inputDim,
      targetDim: dataset.targetDim,
      task: dataset.task,
      inputScale: dataset.inputScale,
      targetScale: dataset.targetScale
    });
  return [make(0, firstCount), make(firstCount, dataset.count)];
}
