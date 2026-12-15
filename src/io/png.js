/**
 * ChittaSutra I/O — PNG decoder and small image helpers (zero dependencies).
 *
 * Decodes non-interlaced PNGs of every standard colour type and bit depth using
 * only `node:zlib`, then offers the conversions ML pipelines usually need.
 *
 *   const img = decodePng(bytes);
 *   // { width, height, channels, data: Uint8Array (8-bit, row-major, interleaved) }
 *   const gray = toGrayscale(img);                 // Uint8Array width*height
 *   const small = resizeGray(gray, img.width, img.height, 28, 28);
 *
 * Colour types: 0 gray, 2 RGB, 3 palette (expanded to RGB/RGBA), 4 gray+alpha, 6 RGBA.
 * Bit depths 1/2/4/8/16 (16-bit is reduced to 8-bit). Adam7 interlacing is not supported yet.
 */

import zlib from 'node:zlib';

const SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function readU32BE(buf, pos) {
  return buf[pos] * 0x1000000 + ((buf[pos + 1] << 16) | (buf[pos + 2] << 8) | buf[pos + 3]);
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

/**
 * @param {Uint8Array} bytes - PNG file contents
 * @returns {{ width: number, height: number, channels: number, bitDepth: number, colorType: number, data: Uint8Array }}
 */
export function decodePng(bytes) {
  for (let i = 0; i < 8; i++) {
    if (bytes[i] !== SIGNATURE[i]) throw new Error('PNG: invalid signature');
  }

  let pos = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  let interlace = 0;
  let palette = null;
  let transparency = null;
  const idat = [];

  while (pos + 8 <= bytes.length) {
    const len = readU32BE(bytes, pos);
    const type = String.fromCharCode(bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]);
    const data = bytes.subarray(pos + 8, pos + 8 + len);
    pos += 12 + len; // length + type + data + crc

    if (type === 'IHDR') {
      width = readU32BE(data, 0);
      height = readU32BE(data, 4);
      bitDepth = data[8];
      colorType = data[9];
      interlace = data[12];
    } else if (type === 'PLTE') {
      palette = data;
    } else if (type === 'tRNS') {
      transparency = data;
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      break;
    }
  }

  if (!width || !height) throw new Error('PNG: missing IHDR');
  if (CHANNELS[colorType] === undefined) throw new Error(`PNG: unknown colour type ${colorType}`);
  if (interlace !== 0) throw new Error('PNG: interlaced (Adam7) images are not supported yet');
  if (colorType === 3 && !palette) throw new Error('PNG: palette image without PLTE chunk');

  const srcChannels = CHANNELS[colorType];
  const bitsPerPixel = srcChannels * bitDepth;
  const stride = Math.ceil((width * bitsPerPixel) / 8);
  const bpp = Math.max(1, bitsPerPixel >> 3); // filter byte distance
  const raw = new Uint8Array(zlib.inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat)));
  if (raw.length < height * (stride + 1)) throw new Error('PNG: image data is truncated');

  // Undo per-row filters in place into `pixels`
  const pixels = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const row = y * stride;
    const prev = row - stride;
    for (let x = 0; x < stride; x++) {
      const a = x >= bpp ? pixels[row + x - bpp] : 0;
      const b = y > 0 ? pixels[prev + x] : 0;
      const c = x >= bpp && y > 0 ? pixels[prev + x - bpp] : 0;
      let v = raw[src + x];
      switch (filter) {
        case 0: break;
        case 1: v += a; break;
        case 2: v += b; break;
        case 3: v += (a + b) >> 1; break;
        case 4: v += paeth(a, b, c); break;
        default: throw new Error(`PNG: invalid filter type ${filter}`);
      }
      pixels[row + x] = v & 0xff;
    }
  }

  // Expand to 8-bit samples
  const sampleCount = width * height * srcChannels;
  let samples;
  if (bitDepth === 8) {
    samples = pixels;
  } else if (bitDepth === 16) {
    samples = new Uint8Array(sampleCount);
    for (let y = 0, o = 0; y < height; y++) {
      const row = y * stride;
      for (let i = 0; i < width * srcChannels; i++) samples[o++] = pixels[row + i * 2];
    }
  } else {
    // 1, 2, 4-bit: gray or palette indices, packed MSB-first
    samples = new Uint8Array(sampleCount);
    const maxVal = (1 << bitDepth) - 1;
    const scale = colorType === 3 ? 1 : 255 / maxVal;
    for (let y = 0, o = 0; y < height; y++) {
      const row = y * stride;
      for (let x = 0; x < width; x++) {
        const bit = x * bitDepth;
        const v = (pixels[row + (bit >> 3)] >> (8 - bitDepth - (bit & 7))) & maxVal;
        samples[o++] = Math.round(v * scale);
      }
    }
  }

  if (colorType !== 3) {
    return { width, height, channels: srcChannels, bitDepth, colorType, data: samples };
  }

  // Palette → RGB or RGBA
  const hasAlpha = transparency !== null;
  const channels = hasAlpha ? 4 : 3;
  const data = new Uint8Array(width * height * channels);
  for (let i = 0, o = 0; i < width * height; i++) {
    const idx = samples[i];
    data[o++] = palette[idx * 3];
    data[o++] = palette[idx * 3 + 1];
    data[o++] = palette[idx * 3 + 2];
    if (hasAlpha) data[o++] = idx < transparency.length ? transparency[idx] : 255;
  }
  return { width, height, channels, bitDepth, colorType, data };
}

/**
 * Converts a decoded image to single-channel 8-bit luminance (ITU-R BT.601).
 * Alpha is ignored.
 * @param {{ width: number, height: number, channels: number, data: Uint8Array }} img
 * @returns {Uint8Array} width*height
 */
export function toGrayscale(img) {
  const { width, height, channels, data } = img;
  if (channels === 1) return data;
  const out = new Uint8Array(width * height);
  if (channels === 2) {
    for (let i = 0; i < out.length; i++) out[i] = data[i * 2];
    return out;
  }
  for (let i = 0; i < out.length; i++) {
    const p = i * channels;
    out[i] = Math.round(0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2]);
  }
  return out;
}

/**
 * Resizes an interleaved 8-bit image with bilinear sampling (area-averaged when shrinking).
 * @param {Uint8Array} src
 * @param {number} srcW
 * @param {number} srcH
 * @param {number} dstW
 * @param {number} dstH
 * @param {number} [channels=1]
 * @returns {Uint8Array}
 */
export function resizeImage(src, srcW, srcH, dstW, dstH, channels = 1) {
  if (srcW === dstW && srcH === dstH) return src;
  const out = new Uint8Array(dstW * dstH * channels);
  const sx = srcW / dstW;
  const sy = srcH / dstH;

  if (sx >= 1 && sy >= 1) {
    // Box filter: average every source pixel that falls inside the target pixel
    for (let y = 0; y < dstH; y++) {
      const y0 = Math.floor(y * sy);
      const y1 = Math.max(y0 + 1, Math.floor((y + 1) * sy));
      for (let x = 0; x < dstW; x++) {
        const x0 = Math.floor(x * sx);
        const x1 = Math.max(x0 + 1, Math.floor((x + 1) * sx));
        const n = (y1 - y0) * (x1 - x0);
        for (let c = 0; c < channels; c++) {
          let sum = 0;
          for (let yy = y0; yy < y1; yy++) {
            for (let xx = x0; xx < x1; xx++) sum += src[(yy * srcW + xx) * channels + c];
          }
          out[(y * dstW + x) * channels + c] = Math.round(sum / n);
        }
      }
    }
    return out;
  }

  // Bilinear for upscaling
  for (let y = 0; y < dstH; y++) {
    const fy = Math.min(srcH - 1, Math.max(0, (y + 0.5) * sy - 0.5));
    const y0 = Math.floor(fy);
    const y1 = Math.min(srcH - 1, y0 + 1);
    const wy = fy - y0;
    for (let x = 0; x < dstW; x++) {
      const fx = Math.min(srcW - 1, Math.max(0, (x + 0.5) * sx - 0.5));
      const x0 = Math.floor(fx);
      const x1 = Math.min(srcW - 1, x0 + 1);
      const wx = fx - x0;
      for (let c = 0; c < channels; c++) {
        const p00 = src[(y0 * srcW + x0) * channels + c];
        const p01 = src[(y0 * srcW + x1) * channels + c];
        const p10 = src[(y1 * srcW + x0) * channels + c];
        const p11 = src[(y1 * srcW + x1) * channels + c];
        const top = p00 + (p01 - p00) * wx;
        const bottom = p10 + (p11 - p10) * wx;
        out[(y * dstW + x) * channels + c] = Math.round(top + (bottom - top) * wy);
      }
    }
  }
  return out;
}

/** Backwards-friendly alias for single-channel use. */
export function resizeGray(src, srcW, srcH, dstW, dstH) {
  return resizeImage(src, srcW, srcH, dstW, dstH, 1);
}
