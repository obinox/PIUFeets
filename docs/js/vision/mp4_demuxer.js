import { t } from "../i18n.js";

// Zero-dependency ISO BMFF (MP4) video track demuxer for WebCodecs VideoDecoder.
// Works in both Web Workers and Node.js with any File/Blob-like object ({ size, slice(start, end) }).

function readFourCC(u8, off) {
  return String.fromCharCode(u8[off], u8[off + 1], u8[off + 2], u8[off + 3]);
}

function readU64(dv, off) {
  const hi = dv.getUint32(off, false);
  const lo = dv.getUint32(off + 4, false);
  return hi * 4294967296 + lo;
}

function readI64(dv, off) {
  const hi = dv.getInt32(off, false);
  const lo = dv.getUint32(off + 4, false);
  return hi * 4294967296 + lo;
}

function hex2(n) {
  return (n & 0xff).toString(16).padStart(2, "0");
}

function iterChildBoxes(dv, u8, start, end) {
  const boxes = [];
  let off = start;
  while (off + 8 <= end) {
    let size = dv.getUint32(off, false);
    const type = readFourCC(u8, off + 4);
    let headerSize = 8;
    if (size === 1) {
      if (off + 16 > end) break;
      size = readU64(dv, off + 8);
      headerSize = 16;
    } else if (size === 0) {
      size = end - off;
    }
    if (size < headerSize || off + size > end) break;
    boxes.push({ type, start: off, dataStart: off + headerSize, end: off + size });
    off += size;
  }
  return boxes;
}

function findChild(dv, u8, start, end, targetType) {
  let off = start;
  while (off + 8 <= end) {
    let size = dv.getUint32(off, false);
    const type = readFourCC(u8, off + 4);
    let headerSize = 8;
    if (size === 1) {
      if (off + 16 > end) break;
      size = readU64(dv, off + 8);
      headerSize = 16;
    } else if (size === 0) {
      size = end - off;
    }
    if (size < headerSize || off + size > end) break;
    if (type === targetType) {
      return { type, start: off, dataStart: off + headerSize, end: off + size };
    }
    off += size;
  }
  return null;
}

function findChildren(dv, u8, start, end, targetType) {
  return iterChildBoxes(dv, u8, start, end).filter((b) => b.type === targetType);
}

function buildHevcCodecString(payload) {
  // ISO/IEC 14496-15 HEVCDecoderConfigurationRecord
  if (payload.length < 13) return null;
  const generalProfileSpace = (payload[1] >> 6) & 0x03;
  const generalTierFlag = (payload[1] >> 5) & 0x01;
  const generalProfileIdc = payload[1] & 0x1f;
  const spaceChars = ["", "A", "B", "C"];
  const profileSpace = spaceChars[generalProfileSpace] || "";

  // Reverse bit order of 32-bit profile_compatibility_flags as required by RFC 6381
  let compat =
    ((payload[2] << 24) | (payload[3] << 16) | (payload[4] << 8) | payload[5]) >>> 0;
  let rev = 0;
  for (let i = 0; i < 32; i++) {
    rev = (rev << 1) | (compat & 1);
    compat >>>= 1;
  }
  const compatHex = (rev >>> 0).toString(16);

  const tierChar = generalTierFlag ? "H" : "L";
  const levelIdc = payload[12];

  const constraints = [];
  for (let i = 0; i < 6; i++) constraints.push(payload[6 + i]);
  while (constraints.length > 0 && constraints[constraints.length - 1] === 0) {
    constraints.pop();
  }
  const constraintStr = constraints.map((b) => b.toString(16)).join(".");
  const base = `${profileSpace}${generalProfileIdc}.${compatHex}.${tierChar}${levelIdc}`;
  return constraintStr ? `${base}.${constraintStr}` : base;
}

function parseVisualSampleEntry(dv, u8, stsdBox) {
  if (stsdBox.dataStart + 8 > stsdBox.end) return null;
  const entryCount = dv.getUint32(stsdBox.dataStart + 4, false);
  if (entryCount < 1) return null;

  const entryStart = stsdBox.dataStart + 8;
  if (entryStart + 86 > stsdBox.end) return null;
  let entrySize = dv.getUint32(entryStart, false);
  const entryType = readFourCC(u8, entryStart + 4);
  if (entrySize === 0) entrySize = stsdBox.end - entryStart;
  const entryEnd = Math.min(stsdBox.end, entryStart + entrySize);

  const codedWidth = dv.getUint16(entryStart + 32, false); // 8B header + 24B offset
  const codedHeight = dv.getUint16(entryStart + 34, false);

  const childStart = entryStart + 86; // 8B box header + 78B VisualSampleEntry
  const children = iterChildBoxes(dv, u8, childStart, entryEnd);

  let codec = null;
  let description = null;

  if (entryType === "avc1" || entryType === "avc3") {
    const avcC = children.find((b) => b.type === "avcC");
    if (!avcC || avcC.dataStart + 4 > avcC.end) return null;
    const payload = u8.slice(avcC.dataStart, avcC.end);
    codec = `${entryType}.${hex2(payload[1])}${hex2(payload[2])}${hex2(payload[3])}`;
    description = payload;
  } else if (entryType === "hvc1" || entryType === "hev1") {
    const hvcC = children.find((b) => b.type === "hvcC");
    if (!hvcC || hvcC.dataStart + 13 > hvcC.end) return null;
    const payload = u8.slice(hvcC.dataStart, hvcC.end);
    const suffix = buildHevcCodecString(payload);
    if (!suffix) return null;
    codec = `${entryType}.${suffix}`;
    description = payload;
  } else if (entryType === "vp09") {
    const vpcC = children.find((b) => b.type === "vpcC");
    if (!vpcC || vpcC.dataStart + 7 > vpcC.end) return null;
    const profile = String(u8[vpcC.dataStart + 4]).padStart(2, "0");
    const level = String(u8[vpcC.dataStart + 5]).padStart(2, "0");
    const bitDepth = String((u8[vpcC.dataStart + 6] >> 4) & 0x0f).padStart(2, "0");
    codec = `vp09.${profile}.${level}.${bitDepth}`;
  } else if (entryType === "av01") {
    const av1C = children.find((b) => b.type === "av1C");
    if (!av1C || av1C.dataStart + 4 > av1C.end) return null;
    const payload = u8.slice(av1C.dataStart, av1C.end);
    const profile = (payload[1] >> 5) & 0x07;
    const level = String(payload[1] & 0x1f).padStart(2, "0");
    const tier = (payload[2] & 0x80) ? "H" : "M";
    const highBit = (payload[2] & 0x40) !== 0;
    const twelveBit = (payload[2] & 0x20) !== 0;
    const bitDepth = highBit ? (twelveBit ? 12 : 10) : 8;
    codec = `av01.${profile}.${level}${tier}.${String(bitDepth).padStart(2, "0")}`;
    description = payload;
  } else {
    return null;
  }

  return {
    codec,
    codedWidth,
    codedHeight,
    ...(description ? { description } : {}),
  };
}

function parseElstOffsetSec(dv, trakBox, movieTimescale, trackTimescale) {
  const u8 = new Uint8Array(dv.buffer, dv.byteOffset, dv.byteLength);
  const edts = findChild(dv, u8, trakBox.dataStart, trakBox.end, "edts");
  if (!edts) return 0;
  const elst = findChild(dv, u8, edts.dataStart, edts.end, "elst");
  if (!elst || elst.dataStart + 8 > elst.end) return 0;

  const version = u8[elst.dataStart];
  const count = dv.getUint32(elst.dataStart + 4, false);
  let off = elst.dataStart + 8;
  let emptySec = 0;

  for (let i = 0; i < count; i++) {
    let segDur;
    let mediaTime;
    if (version === 1) {
      if (off + 20 > elst.end) break;
      segDur = readU64(dv, off);
      mediaTime = readI64(dv, off + 8);
      off += 20;
    } else {
      if (off + 12 > elst.end) break;
      segDur = dv.getUint32(off, false);
      mediaTime = dv.getInt32(off + 4, false);
      off += 12;
    }
    if (mediaTime === -1) {
      if (movieTimescale > 0) emptySec += segDur / movieTimescale;
    } else if (mediaTime >= 0) {
      return emptySec - mediaTime / trackTimescale;
    }
  }
  return 0;
}

/**
 * Parse the first video track from an MP4 file without loading the full file into memory.
 */
export async function parseMp4VideoTrack(fileLike) {
  if (!fileLike || typeof fileLike.slice !== "function" || !Number.isFinite(fileLike.size)) {
    throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.demux_invalid_file", null, "유효하지 않은 파일 객체입니다.")}`);
  }

  const fileSize = fileLike.size;
  let pos = 0;
  let hasFtyp = false;
  let hasMoof = false;
  let moovOffset = -1;
  let moovSize = 0;
  let moovHeaderSize = 8;

  while (pos + 8 <= fileSize) {
    const hdrBuf = await fileLike.slice(pos, Math.min(fileSize, pos + 16)).arrayBuffer();
    if (hdrBuf.byteLength < 8) break;
    const hdrDv = new DataView(hdrBuf);
    const hdrU8 = new Uint8Array(hdrBuf);
    let size = hdrDv.getUint32(0, false);
    const type = readFourCC(hdrU8, 4);
    let headerSize = 8;
    if (size === 1) {
      if (hdrBuf.byteLength < 16) break;
      size = readU64(hdrDv, 8);
      headerSize = 16;
    } else if (size === 0) {
      size = fileSize - pos;
    }
    if (size < headerSize || pos + size > fileSize) break;

    if (type === "ftyp") hasFtyp = true;
    else if (type === "moof") hasMoof = true;
    else if (type === "moov") {
      moovOffset = pos;
      moovSize = size;
      moovHeaderSize = headerSize;
      break;
    }
    pos += size;
  }

  if (!hasFtyp && moovOffset < 0) {
    throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.demux_not_mp4", null, "MP4 컨테이너가 아닙니다.")}`);
  }
  if (moovOffset < 0) {
    throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.demux_no_moov", null, "moov 박스를 찾을 수 없습니다.")}`);
  }

  const moovBuf = await fileLike
    .slice(moovOffset + moovHeaderSize, moovOffset + moovSize)
    .arrayBuffer();
  const dv = new DataView(moovBuf);
  const u8 = new Uint8Array(moovBuf);
  const moovEnd = moovBuf.byteLength;

  if (hasMoof || findChild(dv, u8, 0, moovEnd, "mvex")) {
    // Fragmented MP4 is allowed only if the moov track itself contains samples
    hasMoof = true;
  }

  const mvhd = findChild(dv, u8, 0, moovEnd, "mvhd");
  let movieTimescale = 1000;
  if (mvhd && mvhd.dataStart + 24 <= mvhd.end) {
    const ver = u8[mvhd.dataStart];
    movieTimescale =
      ver === 1 ? dv.getUint32(mvhd.dataStart + 20, false) : dv.getUint32(mvhd.dataStart + 12, false);
  }

  const traks = findChildren(dv, u8, 0, moovEnd, "trak");
  let chosen = null;
  for (const trak of traks) {
    const mdia = findChild(dv, u8, trak.dataStart, trak.end, "mdia");
    if (!mdia) continue;
    const hdlr = findChild(dv, u8, mdia.dataStart, mdia.end, "hdlr");
    if (!hdlr || hdlr.dataStart + 12 > hdlr.end) continue;
    if (readFourCC(u8, hdlr.dataStart + 8) === "vide") {
      chosen = { trak, mdia };
      break;
    }
  }
  if (!chosen) {
    throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.demux_no_video_track", null, "MP4 비디오 트랙을 찾을 수 없습니다.")}`);
  }

  const { trak, mdia } = chosen;
  const mdhd = findChild(dv, u8, mdia.dataStart, mdia.end, "mdhd");
  if (!mdhd || mdhd.dataStart + 24 > mdhd.end) {
    throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.demux_bad_mdhd", null, "mdhd 박스가 손상되었습니다.")}`);
  }
  const mdhdVer = u8[mdhd.dataStart];
  const timescale =
    mdhdVer === 1
      ? dv.getUint32(mdhd.dataStart + 20, false)
      : dv.getUint32(mdhd.dataStart + 12, false);
  const mdhdDuration =
    mdhdVer === 1
      ? readU64(dv, mdhd.dataStart + 24)
      : dv.getUint32(mdhd.dataStart + 16, false);
  if (!timescale) {
    throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.demux_bad_timescale", null, "유효하지 않은 timescale입니다.")}`);
  }

  const minf = findChild(dv, u8, mdia.dataStart, mdia.end, "minf");
  const stbl = minf && findChild(dv, u8, minf.dataStart, minf.end, "stbl");
  if (!stbl) {
    throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.demux_no_stbl", null, "stbl 테이블이 없습니다.")}`);
  }

  const stsd = findChild(dv, u8, stbl.dataStart, stbl.end, "stsd");
  const config = stsd && parseVisualSampleEntry(dv, u8, stsd);
  if (!config) {
    throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.demux_unsupported_codec", null, "지원하지 않는 비디오 코덱입니다.")}`);
  }

  // stsz (sample sizes)
  const stsz = findChild(dv, u8, stbl.dataStart, stbl.end, "stsz");
  if (!stsz || stsz.dataStart + 12 > stsz.end) {
    throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.demux_no_stsz", null, "stsz 테이블이 없습니다.")}`);
  }
  const defaultSampleSize = dv.getUint32(stsz.dataStart + 4, false);
  const sampleCount = dv.getUint32(stsz.dataStart + 8, false);
  if (sampleCount === 0) {
    throw new Error(
      hasMoof
        ? `WEBCODECS_UNSUPPORTED: ${t("worker.demux_fragmented", null, "Fragmented MP4는 현재 기본 스캐너로 처리합니다.")}`
        : `WEBCODECS_UNSUPPORTED: ${t("worker.demux_zero_samples", null, "비디오 샘플이 0개입니다.")}`
    );
  }
  const sampleSizes = new Uint32Array(sampleCount);
  if (defaultSampleSize > 0) {
    sampleSizes.fill(defaultSampleSize);
  } else {
    for (let i = 0; i < sampleCount; i++) {
      sampleSizes[i] = dv.getUint32(stsz.dataStart + 12 + i * 4, false);
    }
  }

  // stco / co64 (chunk offsets)
  const stco = findChild(dv, u8, stbl.dataStart, stbl.end, "stco");
  const co64 = !stco ? findChild(dv, u8, stbl.dataStart, stbl.end, "co64") : null;
  let chunkOffsets = [];
  if (stco) {
    const cnt = dv.getUint32(stco.dataStart + 4, false);
    chunkOffsets = new Array(cnt);
    for (let i = 0; i < cnt; i++) {
      chunkOffsets[i] = dv.getUint32(stco.dataStart + 8 + i * 4, false);
    }
  } else if (co64) {
    const cnt = dv.getUint32(co64.dataStart + 4, false);
    chunkOffsets = new Array(cnt);
    for (let i = 0; i < cnt; i++) {
      chunkOffsets[i] = readU64(dv, co64.dataStart + 8 + i * 8);
    }
  } else {
    throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.demux_no_stco", null, "stco/co64 테이블이 없습니다.")}`);
  }

  // stsc (sample-to-chunk)
  const stsc = findChild(dv, u8, stbl.dataStart, stbl.end, "stsc");
  if (!stsc || stsc.dataStart + 8 > stsc.end) {
    throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.demux_no_stsc", null, "stsc 테이블이 없습니다.")}`);
  }
  const stscCount = dv.getUint32(stsc.dataStart + 4, false);
  const stscEntries = new Array(stscCount);
  for (let i = 0; i < stscCount; i++) {
    const base = stsc.dataStart + 8 + i * 12;
    stscEntries[i] = {
      firstChunk: dv.getUint32(base, false),
      samplesPerChunk: dv.getUint32(base + 4, false),
    };
  }

  // Expand chunk offsets + stsc into per-sample file offsets
  const sampleOffsets = new Float64Array(sampleCount);
  let sampleIdx = 0;
  let stscIdx = 0;
  for (let chunkIdx = 0; chunkIdx < chunkOffsets.length && sampleIdx < sampleCount; chunkIdx++) {
    const chunkNum = chunkIdx + 1;
    while (stscIdx + 1 < stscEntries.length && stscEntries[stscIdx + 1].firstChunk <= chunkNum) {
      stscIdx++;
    }
    const spc = stscEntries[stscIdx].samplesPerChunk;
    let fileOff = chunkOffsets[chunkIdx];
    for (let s = 0; s < spc && sampleIdx < sampleCount; s++) {
      sampleOffsets[sampleIdx] = fileOff;
      fileOff += sampleSizes[sampleIdx];
      sampleIdx++;
    }
  }

  // stts (decoding time-to-sample)
  const stts = findChild(dv, u8, stbl.dataStart, stbl.end, "stts");
  if (!stts || stts.dataStart + 8 > stts.end) {
    throw new Error(`WEBCODECS_UNSUPPORTED: ${t("worker.demux_no_stts", null, "stts 테이블이 없습니다.")}`);
  }
  const sttsCount = dv.getUint32(stts.dataStart + 4, false);
  const sampleDts = new Float64Array(sampleCount);
  const sampleDur = new Uint32Array(sampleCount);
  let dts = 0;
  let di = 0;
  for (let i = 0; i < sttsCount && di < sampleCount; i++) {
    const base = stts.dataStart + 8 + i * 8;
    const cnt = dv.getUint32(base, false);
    const delta = dv.getUint32(base + 4, false);
    for (let j = 0; j < cnt && di < sampleCount; j++) {
      sampleDts[di] = dts;
      sampleDur[di] = delta;
      dts += delta;
      di++;
    }
  }

  // ctts (optional composition time offsets; v0 unsigned, v1 signed)
  const ctts = findChild(dv, u8, stbl.dataStart, stbl.end, "ctts");
  const sampleCts = new Int32Array(sampleCount);
  if (ctts && ctts.dataStart + 8 <= ctts.end) {
    const cttsVer = u8[ctts.dataStart];
    const cttsCount = dv.getUint32(ctts.dataStart + 4, false);
    let ci = 0;
    for (let i = 0; i < cttsCount && ci < sampleCount; i++) {
      const base = ctts.dataStart + 8 + i * 8;
      const cnt = dv.getUint32(base, false);
      const val = cttsVer === 1 ? dv.getInt32(base + 4, false) : dv.getUint32(base + 4, false);
      for (let j = 0; j < cnt && ci < sampleCount; j++) {
        sampleCts[ci++] = val;
      }
    }
  }

  // stss (optional sync/keyframe sample numbers, 1-based)
  const stss = findChild(dv, u8, stbl.dataStart, stbl.end, "stss");
  const keySet = stss ? new Uint8Array(sampleCount) : null;
  if (stss && stss.dataStart + 8 <= stss.end) {
    const keyCount = dv.getUint32(stss.dataStart + 4, false);
    for (let i = 0; i < keyCount; i++) {
      const num = dv.getUint32(stss.dataStart + 8 + i * 4, false);
      if (num >= 1 && num <= sampleCount) keySet[num - 1] = 1;
    }
  }

  const ptsOffsetSec = parseElstOffsetSec(dv, trak, movieTimescale, timescale);
  const samples = new Array(sampleCount);
  for (let i = 0; i < sampleCount; i++) {
    const rawPts = sampleDts[i] + sampleCts[i];
    samples[i] = {
      offset: sampleOffsets[i],
      size: sampleSizes[i],
      dts: sampleDts[i],
      cts: sampleCts[i],
      ptsSec: rawPts / timescale + ptsOffsetSec,
      duration: sampleDur[i],
      isKey: keySet ? keySet[i] === 1 : true,
    };
  }

  const durationSec = dts > 0 ? dts / timescale : mdhdDuration / timescale;
  const fps = durationSec > 0 ? sampleCount / durationSec : 60;

  return {
    config,
    timescale,
    durationSec,
    fps,
    ptsOffsetSec,
    samples,
  };
}

/**
 * Sliding-window buffered slice reader so sequential sample reads hit disk only ~12 times
 * for a 50MB file instead of once per frame.
 */
export function createBufferedSliceReader(fileLike, chunkBytes = 4 * 1024 * 1024) {
  const fileSize = fileLike.size;
  let bufStart = 0;
  let bufEnd = 0;
  let buf = new Uint8Array(0);

  async function ensure(offset, end) {
    if (offset >= bufStart && end <= bufEnd) return true;
    const readSize = Math.max(chunkBytes, end - offset);
    const sliceEnd = Math.min(fileSize, offset + readSize);
    const ab = await fileLike.slice(offset, sliceEnd).arrayBuffer();
    buf = new Uint8Array(ab);
    bufStart = offset;
    bufEnd = offset + buf.byteLength;
    return end <= bufEnd;
  }

  return {
    async read(offset, size) {
      const end = Math.min(fileSize, offset + size);
      if (end <= offset) return new Uint8Array(0);
      await ensure(offset, end);
      const localStart = offset - bufStart;
      const localEnd = end - bufStart;
      return buf.subarray(localStart, localEnd);
    },
  };
}
