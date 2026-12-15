/**
 * ChittaSutra datasets — image-classification datasets from Parquet (zero dependencies).
 *
 * Turns Parquet files that hold encoded images + integer labels into a
 * ChittaSutra `CortexDataset` (or a `.ogcd` file). This matches the layout used
 * by Hugging Face `datasets` image datasets such as ylecun/mnist,
 * zalando-datasets/fashion_mnist, uoft-cs/cifar10, etc.:
 *
 *   image: struct<bytes: binary (PNG), path: string>, label: int64
 *
 * Usage:
 *   import { imageDatasetFromParquet, convertImageParquetToOgcd } from 'chittasutra';
 *
 *   const { dataset, info } = imageDatasetFromParquet(['train-00000-of-00001.parquet']);
 *   // dataset.inputs: Uint8Array [count * width*height*channels], dataset.targets: Uint8Array labels
 *
 *   convertImageParquetToOgcd({ inputs: ['train.parquet'], output: 'train.ogcd' });
 *
 * Images are decoded with the built-in PNG decoder; other formats (JPEG/WebP)
 * can be supported by passing a custom `decodeImage` function.
 */

import { ParquetFile } from '../io/parquet.js';
import { decodePng, toGrayscale, resizeImage } from '../io/png.js';
import { CortexDataset, saveBinaryDataset } from '../dataset-loader.js';

/**
 * Detects the column holding encoded image bytes and the label column.
 * @param {ParquetFile} file
 */
export function detectImageColumns(file) {
  const names = file.columnNames();
  const image =
    names.find((n) => n === 'image.bytes') ??
    names.find((n) => /(^|\.)(img|image|pixels)(\.bytes)?$/i.test(n) && file._column(n).type === 6) ??
    names.find((n) => n.endsWith('.bytes'));
  const label =
    names.find((n) => n === 'label') ??
    names.find((n) => /(^|\.)(label|labels|target|class|fine_label)$/i.test(n));
  return { image, label };
}

/**
 * Reads image-classification Parquet files into a CortexDataset.
 *
 * @param {string[] | string} files - one or more Parquet paths (rows are concatenated in order)
 * @param {object} [opts]
 * @param {string} [opts.imageColumn] - auto-detected (e.g. 'image.bytes')
 * @param {string} [opts.labelColumn] - auto-detected (e.g. 'label')
 * @param {number} [opts.width] - output width (default: first image's width)
 * @param {number} [opts.height] - output height (default: first image's height)
 * @param {'gray' | 'rgb'} [opts.color='gray'] - output channels: 1 (gray) or 3 (rgb)
 * @param {number} [opts.limit] - stop after this many rows (handy for quick experiments)
 * @param {(bytes: Uint8Array) => {width:number,height:number,channels:number,data:Uint8Array}} [opts.decodeImage=decodePng]
 * @param {(done: number, total: number) => void} [opts.onProgress]
 * @returns {{ dataset: CortexDataset, info: object }}
 */
export function imageDatasetFromParquet(files, opts = {}) {
  const paths = Array.isArray(files) ? files : [files];
  const parquetFiles = paths.map((p) => ParquetFile.open(p));
  const detected = detectImageColumns(parquetFiles[0]);
  const imageColumn = opts.imageColumn ?? detected.image;
  const labelColumn = opts.labelColumn ?? detected.label;
  if (!imageColumn) throw new Error('No image column found; pass opts.imageColumn');
  if (!labelColumn) throw new Error('No label column found; pass opts.labelColumn');

  const decodeImage = opts.decodeImage ?? decodePng;
  const color = opts.color ?? 'gray';
  const channels = color === 'rgb' ? 3 : 1;
  const totalRows = parquetFiles.reduce((s, f) => s + f.numRows, 0);
  const total = Math.min(totalRows, opts.limit ?? Infinity);

  let width = opts.width;
  let height = opts.height;
  let inputs = null;
  const labels = new Int32Array(total);
  let count = 0;
  let resized = 0;
  let skipped = 0;
  const started = performance.now();

  outer: for (const file of parquetFiles) {
    for (const rg of file.rowGroups([imageColumn, labelColumn])) {
      const imgs = rg.columns[imageColumn];
      const labs = rg.columns[labelColumn];
      for (let r = 0; r < rg.numRows; r++) {
        if (count >= total) break outer;
        if (imgs[r] === null || labs[r] === null) {
          skipped++;
          continue;
        }
        const img = decodeImage(imgs[r]);
        if (!inputs) {
          width ??= img.width;
          height ??= img.height;
          inputs = new Uint8Array(total * width * height * channels);
        }

        let pixels = channels === 1 ? toGrayscale(img) : toRgb(img);
        if (img.width !== width || img.height !== height) {
          pixels = resizeImage(pixels, img.width, img.height, width, height, channels);
          resized++;
        }
        inputs.set(pixels, count * width * height * channels);
        labels[count] = Number(labs[r]);
        count++;
      }
      opts.onProgress?.(count, total);
    }
  }

  if (count === 0) throw new Error('No usable rows found');

  const inputDim = width * height * channels;
  let maxLabel = 0;
  let minLabel = Infinity;
  for (let i = 0; i < count; i++) {
    if (labels[i] > maxLabel) maxLabel = labels[i];
    if (labels[i] < minLabel) minLabel = labels[i];
  }
  if (minLabel < 0) throw new Error(`Negative label ${minLabel} found; remap labels to 0..N-1 first`);
  const numClasses = maxLabel + 1;
  const targets = numClasses <= 256 ? new Uint8Array(count) : new Float32Array(count);
  const classCounts = new Array(numClasses).fill(0);
  for (let i = 0; i < count; i++) {
    targets[i] = labels[i];
    classCounts[labels[i]]++;
  }

  const dataset = new CortexDataset({
    inputs: inputs.subarray(0, count * inputDim),
    targets,
    count,
    inputDim,
    targetDim: 1,
    task: 'classification'
  });

  return {
    dataset,
    info: {
      files: paths,
      imageColumn,
      labelColumn,
      count,
      skipped,
      resized,
      width,
      height,
      channels,
      inputDim,
      numClasses,
      classCounts,
      elapsedMs: Math.round(performance.now() - started)
    }
  };
}

/**
 * Converts image-classification Parquet files straight to a `.ogcd` binary dataset.
 * @param {{ inputs: string[] | string, output: string } & Parameters<typeof imageDatasetFromParquet>[1]} opts
 * @returns {object} info (see imageDatasetFromParquet) plus `output` and `bytes`
 */
export function convertImageParquetToOgcd(opts) {
  const { inputs, output, ...rest } = opts;
  const { dataset, info } = imageDatasetFromParquet(inputs, rest);
  saveBinaryDataset(output, dataset);
  return { ...info, output, bytes: 32 + dataset.inputs.byteLength + dataset.targets.byteLength };
}

function toRgb(img) {
  const { width, height, channels, data } = img;
  if (channels === 3) return data;
  const out = new Uint8Array(width * height * 3);
  for (let i = 0; i < width * height; i++) {
    const p = i * channels;
    const g = data[p];
    out[i * 3] = channels >= 3 ? data[p] : g;
    out[i * 3 + 1] = channels >= 3 ? data[p + 1] : g;
    out[i * 3 + 2] = channels >= 3 ? data[p + 2] : g;
  }
  return out;
}
