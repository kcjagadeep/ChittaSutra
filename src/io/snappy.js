/**
 * ChittaSutra I/O — Snappy block decompressor (zero dependencies).
 *
 * Decodes the raw Snappy *block* format (as used inside Parquet pages, not the
 * framed `.sz` stream format).
 *
 *   const raw = snappyUncompress(compressedBytes);   // Uint8Array
 *
 * Spec: https://github.com/google/snappy/blob/main/format_description.txt
 */

/**
 * @param {Uint8Array} input - Snappy-compressed block
 * @param {number} [expectedLength] - Optional sanity check against the header
 * @returns {Uint8Array}
 */
export function snappyUncompress(input, expectedLength) {
  let pos = 0;
  const len = input.length;

  // Preamble: uncompressed length as unsigned varint
  let outLen = 0;
  let mul = 1;
  for (;;) {
    if (pos >= len) throw new Error('Snappy: truncated length header');
    const b = input[pos++];
    outLen += (b & 0x7f) * mul;
    if ((b & 0x80) === 0) break;
    mul *= 128;
    if (mul > 2 ** 35) throw new Error('Snappy: length header too long');
  }
  if (expectedLength !== undefined && expectedLength !== outLen) {
    throw new Error(`Snappy: length mismatch (header ${outLen}, expected ${expectedLength})`);
  }

  const out = new Uint8Array(outLen);
  let op = 0;

  while (pos < len) {
    const tag = input[pos++];
    const kind = tag & 3;

    if (kind === 0) {
      // Literal
      let litLen = tag >> 2;
      if (litLen >= 60) {
        const extra = litLen - 59; // 1..4 bytes, little-endian
        if (pos + extra > len) throw new Error('Snappy: truncated literal length');
        litLen = 0;
        for (let i = 0; i < extra; i++) litLen += input[pos + i] * 2 ** (8 * i);
        pos += extra;
      }
      litLen += 1;
      if (pos + litLen > len || op + litLen > outLen) throw new Error('Snappy: literal overflow');
      out.set(input.subarray(pos, pos + litLen), op);
      pos += litLen;
      op += litLen;
      continue;
    }

    let copyLen;
    let offset;
    if (kind === 1) {
      copyLen = ((tag >> 2) & 0x07) + 4;
      offset = ((tag >> 5) << 8) | input[pos++];
    } else if (kind === 2) {
      copyLen = (tag >> 2) + 1;
      offset = input[pos] | (input[pos + 1] << 8);
      pos += 2;
    } else {
      copyLen = (tag >> 2) + 1;
      offset = (input[pos] | (input[pos + 1] << 8) | (input[pos + 2] << 16)) + input[pos + 3] * 0x1000000;
      pos += 4;
    }
    if (pos > len) throw new Error('Snappy: truncated copy tag');
    if (offset === 0 || offset > op) throw new Error('Snappy: invalid copy offset');
    if (op + copyLen > outLen) throw new Error('Snappy: copy overflow');

    let src = op - offset;
    if (offset >= copyLen) {
      out.copyWithin(op, src, src + copyLen);
      op += copyLen;
    } else {
      // Overlapping copy (run-length style) must go byte by byte
      for (let i = 0; i < copyLen; i++) out[op++] = out[src++];
    }
  }

  if (op !== outLen) throw new Error(`Snappy: decoded ${op} bytes, header says ${outLen}`);
  return out;
}
