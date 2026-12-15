#!/usr/bin/env node
/**
 * ChittaSutra CLI — inspect Parquet files and convert image datasets to `.ogcd`.
 *
 *   # Show schema, codecs and encodings
 *   node scripts/parquet-to-ogcd.mjs --inspect data/train-00000-of-00001.parquet
 *
 *   # Convert (columns auto-detected; several --input files are concatenated)
 *   node scripts/parquet-to-ogcd.mjs --input data/train.parquet --output data/train.ogcd
 *
 * Options:
 *   --input <file>          Parquet file (repeatable)
 *   --output <file>         Destination .ogcd file
 *   --image-column <name>   Default: auto (e.g. image.bytes)
 *   --label-column <name>   Default: auto (e.g. label)
 *   --width <n> --height <n>  Resize to this size (default: keep source size)
 *   --rgb                   Keep 3 colour channels (default: grayscale)
 *   --limit <n>             Only convert the first n rows
 *   --inspect <file>        Print a summary of a Parquet file and exit
 */

import { parseArgs } from 'node:util';
import { ParquetFile } from '../src/io/parquet.js';
import { convertImageParquetToOgcd } from '../src/datasets/image-parquet.js';

const { values } = parseArgs({
  options: {
    input: { type: 'string', multiple: true },
    output: { type: 'string' },
    'image-column': { type: 'string' },
    'label-column': { type: 'string' },
    width: { type: 'string' },
    height: { type: 'string' },
    rgb: { type: 'boolean', default: false },
    limit: { type: 'string' },
    inspect: { type: 'string' },
    help: { type: 'boolean', short: 'h', default: false }
  }
});

function usage(code = 0) {
  console.log(
    'Usage:\n' +
      '  node scripts/parquet-to-ogcd.mjs --inspect <file.parquet>\n' +
      '  node scripts/parquet-to-ogcd.mjs --input <file.parquet> [--input ...] --output <file.ogcd>\n' +
      '        [--image-column image.bytes] [--label-column label] [--width 28 --height 28] [--rgb] [--limit N]'
  );
  process.exit(code);
}

if (values.help) usage(0);

if (values.inspect) {
  const info = ParquetFile.open(values.inspect).describe();
  console.log(`${values.inspect}`);
  console.log(`  rows: ${info.numRows.toLocaleString()} in ${info.numRowGroups} row group(s)`);
  if (info.createdBy) console.log(`  created by: ${info.createdBy}`);
  for (const c of info.columns) {
    const flags = [c.nullable && 'nullable', c.repeated && 'repeated', c.string && 'utf8']
      .filter(Boolean)
      .join(', ');
    console.log(`  - ${c.name}: ${c.type}${flags ? ` (${flags})` : ''} · ${c.codec} · ${c.encodings.join('/')}`);
  }
  process.exit(0);
}

if (!values.input?.length || !values.output) usage(1);

const toInt = (v) => (v === undefined ? undefined : Number.parseInt(v, 10));
let lastPct = -1;
const info = convertImageParquetToOgcd({
  inputs: values.input,
  output: values.output,
  imageColumn: values['image-column'],
  labelColumn: values['label-column'],
  width: toInt(values.width),
  height: toInt(values.height),
  color: values.rgb ? 'rgb' : 'gray',
  limit: toInt(values.limit),
  onProgress(done, total) {
    const pct = Math.floor((done / total) * 10) * 10;
    if (pct !== lastPct) {
      lastPct = pct;
      process.stdout.write(`\r  decoding ${done.toLocaleString()} / ${total.toLocaleString()} (${pct}%)`);
    }
  }
});
process.stdout.write('\n');

console.log(`[PASS] ${info.output}`);
console.log(
  `       ${info.count.toLocaleString()} images · ${info.width}×${info.height}×${info.channels} · ` +
    `${info.numClasses} classes · ${(info.bytes / 1e6).toFixed(1)} MB · ${info.elapsedMs} ms`
);
console.log(`       columns: ${info.imageColumn} → inputs, ${info.labelColumn} → targets`);
console.log(`       class counts: [${info.classCounts.join(', ')}]`);
if (info.skipped) console.log(`       skipped ${info.skipped} row(s) with null image or label`);
if (info.resized) console.log(`       resized ${info.resized} image(s) to ${info.width}×${info.height}`);
