# ChittaSutra Data I/O

Zero-dependency readers for common dataset formats, built only on Node.js built-ins (`node:fs`, `node:zlib`). They live in `src/io/` and `src/datasets/` and are exported from `src/index.js`, so you can use them in your own projects with nothing else installed.

| Module | What it does |
| --- | --- |
| `src/io/parquet.js` | Apache Parquet reader: schema, row groups, nullable and nested struct columns |
| `src/io/snappy.js` | Snappy block decompressor (the default Parquet codec) |
| `src/io/thrift-compact.js` | Thrift Compact Protocol decoder (Parquet footer and page headers) |
| `src/io/png.js` | PNG decoder, plus grayscale conversion and resizing |
| `src/datasets/image-parquet.js` | Image-classification Parquet → `CortexDataset` / `.ogcd` |
| `scripts/parquet-to-ogcd.mjs` | Command-line tool for inspecting and converting Parquet files |

Correctness: on MNIST (70,000 images), every pixel and label decoded by these modules is identical to the output of `pyarrow` + Pillow.

---

## Command line

```bash
# Inspect a Parquet file: rows, row groups, columns, codecs, encodings
npm run data:inspect -- path/to/train-00000-of-00001.parquet

# Convert an image dataset to .ogcd (image and label columns are auto-detected)
npm run data:convert -- --input train.parquet --output train.ogcd

# Several input shards, resized to 32×32, keeping colour
npm run data:convert -- --input part-0.parquet --input part-1.parquet \
  --output train.ogcd --width 32 --height 32 --rgb

# MNIST for Test 02 (writes tests/test_02_mnist/data/mnist_{train,test}.ogcd)
npm run test02:prepare
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--input <file>` | (required) | Parquet file. Repeat for several shards; rows are concatenated in order. |
| `--output <file>` | (required) | Destination `.ogcd` file. |
| `--image-column <name>` | auto (`image.bytes`) | Column with encoded image bytes. |
| `--label-column <name>` | auto (`label`) | Integer class label column. |
| `--width`, `--height` | source size | Resize every image to this size. |
| `--rgb` | off (grayscale) | Keep 3 colour channels. |
| `--limit <n>` | all rows | Convert only the first `n` rows. |

---

## Library API

### Parquet

```js
import { ParquetFile, readParquet } from './src/index.js';

const pq = ParquetFile.open('train-00000-of-00001.parquet');
pq.numRows;              // 60000
pq.numRowGroups;         // 600
pq.columnNames();        // ['image.bytes', 'image.path', 'label']
pq.describe();           // schema + codecs + encodings, as plain JSON

const labels = pq.readColumn('label');                 // [5, 0, 4, 1, ...]
const { columns } = readParquet('file.parquet', { columns: ['label'] });

// Process one row group at a time to keep memory low on big files
for (const rg of pq.rowGroups(['image.bytes', 'label'])) {
  rg.numRows;                    // rows in this group
  rg.columns['image.bytes'];     // Uint8Array per row (zero-copy views)
}
```

Values are returned as:

| Parquet type | JavaScript value |
| --- | --- |
| INT32, FLOAT, DOUBLE | `number` |
| INT64 | `number`, or `BigInt` beyond ±2⁵³ |
| BOOLEAN | `boolean` |
| BYTE_ARRAY / FIXED_LEN_BYTE_ARRAY (UTF-8 or JSON) | `string` |
| BYTE_ARRAY / FIXED_LEN_BYTE_ARRAY (binary) | `Uint8Array` view |
| INT96 | 12-byte `Uint8Array` |
| null | `null` |

**Supported:** PLAIN, PLAIN_DICTIONARY / RLE_DICTIONARY and RLE (boolean) encodings; DATA_PAGE v1 and v2 plus dictionary pages; UNCOMPRESSED, SNAPPY, GZIP, BROTLI and ZSTD (ZSTD needs Node ≥ 22.15) codecs; nullable columns and nested structs.

**Not supported yet** (a clear error names the problem): repeated/list columns, DELTA_* and BYTE_STREAM_SPLIT encodings, LZO/LZ4 codecs, column chunks stored in separate files. The whole file is read into memory, which suits datasets up to a few GB.

### PNG

```js
import { decodePng, toGrayscale, resizeImage } from './src/index.js';

const img = decodePng(pngBytes);
// { width, height, channels, bitDepth, colorType, data: Uint8Array }

const gray = toGrayscale(img);                                // Uint8Array width*height (BT.601 luma)
const small = resizeImage(gray, img.width, img.height, 28, 28); // box filter when shrinking, bilinear when enlarging
```

All standard colour types (gray, RGB, palette, gray+alpha, RGBA) and bit depths 1/2/4/8/16 are supported; 16-bit samples are reduced to 8-bit and palettes are expanded to RGB or RGBA. Interlaced (Adam7) PNGs are not supported yet.

### Image datasets

```js
import { imageDatasetFromParquet, convertImageParquetToOgcd } from './src/index.js';

const { dataset, info } = imageDatasetFromParquet(['train-00000-of-00001.parquet'], {
  // all optional:
  imageColumn: 'image.bytes',
  labelColumn: 'label',
  width: 28, height: 28,          // resize if needed
  color: 'gray',                  // or 'rgb'
  limit: 1000,
  decodeImage: decodePng,         // plug in your own decoder for JPEG/WebP
  onProgress: (done, total) => {}
});

dataset;  // CortexDataset: Uint8 pixels, labels as classification targets
info;     // { count, width, height, channels, numClasses, classCounts, skipped, resized, elapsedMs, ... }

convertImageParquetToOgcd({ inputs: ['train.parquet'], output: 'train.ogcd' });
```

The layout matches Hugging Face `datasets` image datasets (`image: struct<bytes, path>`, `label: int64`), for example `ylecun/mnist` and `zalando-datasets/fashion_mnist`. Datasets that store JPEGs need a custom `decodeImage` function for now.

---

## Tests

```bash
npm run test:io
```

The tests build Snappy, Thrift, RLE and PNG inputs by hand (every PNG filter type and colour type), so they run without any downloaded data. If the MNIST Parquet files from Test 02 are present, the real-file checks run too.

## Adding a new format

Keep the same rules as the rest of ChittaSutra:

1. Import only `node:` built-ins.
2. Put generic decoders in `src/io/` and dataset-specific glue in `src/datasets/`.
3. Return typed arrays or plain values; throw a clear error for anything unsupported.
4. Export the public functions from `src/index.js`.
5. Add hand-built test inputs to `tests/io/test-io.mjs`.
