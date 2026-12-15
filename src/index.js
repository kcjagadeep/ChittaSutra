export {
  AutogradTape,
  CortexModel,
  EpisodicRingBuffer,
  Tensor,
  AdamWOptimizer,
  loadCortexVisualCsv
} from './cortex-engine.js';

export {
  addBiasReluInto,
  biasBackwardInto,
  clipGradNorm,
  matmulBackwardInto,
  matmulInto,
  mseLossInto,
  reluBiasBackwardInto,
  softmaxCrossEntropyInto
} from './fast-ops.js';

export { FastAdamW, FastCortexModel, Param } from './fast-cortex.js';

export {
  CortexDataset,
  createPrng,
  loadBinaryDataset,
  loadCsvDataset,
  saveBinaryDataset
} from './dataset-loader.js';

export { CpuTrainer } from './trainer.js';

// I/O: zero-dependency readers for common dataset formats
export { ThriftCompactReader, ThriftType } from './io/thrift-compact.js';
export { snappyUncompress } from './io/snappy.js';
export {
  ParquetFile,
  ParquetType,
  ParquetCodec,
  ParquetEncoding,
  readParquet,
  decodeRleBitPackedHybrid
} from './io/parquet.js';
export { decodePng, toGrayscale, resizeImage, resizeGray } from './io/png.js';

// Datasets: ready-made converters into CortexDataset / .ogcd
export {
  imageDatasetFromParquet,
  convertImageParquetToOgcd,
  detectImageColumns
} from './datasets/image-parquet.js';

// Metrics: deployment-style evaluation
export { classificationReport, splitDataset } from './metrics.js';

// Weights and portable inference (browser-safe modules)
export { encodeSafetensors, decodeSafetensors } from './io/safetensors.js';
export { CortexClassifier, checkpointToTensors } from './inference/cortex-classifier.js';
export { mnistNormalize } from './inference/digit-preprocess.js';
