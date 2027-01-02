import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import { resolveCoopSpacing, solveFooting } from "../docs/js/footing/solver.js";
import { matchVideoToSimfile, searchSongs } from "../docs/js/simfiles/catalog.js";
import { parseSscChart, parseSscHeader, unescapeSsc } from "../docs/js/simfiles/parser.js";
import { SYNC_SAMPLE_HZ, alignSscToTrace } from "../docs/js/simfiles/sync.js";
import { encodeRgbaToPacked } from "../docs/js/vision/color_masks.js";
import { detectLayoutFromPacked } from "../docs/js/vision/layout_detector.js";
import { createBufferedSliceReader, parseMp4VideoTrack } from "../docs/js/vision/mp4_demuxer.js";
import {
  calibrateWithReceptorFlash,
  extractChartsFromPacked,
} from "../docs/js/vision/note_extractor.js";
import { extractYouTubeId, parseDifficultyHints } from "../docs/js/youtube.js";
import { hasKey, setI18nDict, t } from "../docs/js/i18n.js";

function makeChart(items, mode = "single") {
  const notes = items.map((item, i) =>
    item.length === 2
      ? { id: `n_${String(i).padStart(4, "0")}`, lane: item[0], time_sec: item[1], end_sec: null, kind: "tap", confidence: 1.0, source: "auto" }
      : { id: `n_${String(i).padStart(4, "0")}`, lane: item[0], time_sec: item[1], end_sec: item[2], kind: "hold", confidence: 1.0, source: "auto" }
  );
  return {
    video_id: "test",
    playfield_id: mode === "single" ? "p1" : "double",
    label: mode === "single" ? "S18" : "D21",
    mode,
    scroll_segments: [],
    notes,
  };
}

test("JS footing solver: basic alternation, 90° twist, and 360° continuous spin", () => {
  // Basic alternation
  const basic = solveFooting(
    makeChart([[0, 1.0], [2, 1.2], [4, 1.4], [2, 1.6], [1, 1.8], [2, 2.0], [3, 2.2], [2, 2.4]], "single"),
    { preset: "standard" }
  );
  assert.equal(basic.summary.double_step_count, 0);
  const feet = basic.steps.map((s) => Object.values(s.assignments)[0].foot);
  for (let i = 1; i < feet.length; i++) assert.notEqual(feet[i], feet[i - 1]);

  // 360° continuous spin at fast spin tempo
  const spinChart = makeChart([[4, 0.85], [0, 1.0], [1, 1.15], [3, 1.30], [4, 1.45], [0, 1.60]], "single");
  const spinStd = solveFooting(spinChart, { preset: "standard" });
  assert.equal(spinStd.summary.double_step_count, 0);
  assert.ok(spinStd.summary.spin_count >= 1);
  assert.ok(spinStd.steps.some((s) => s.tags.includes("SPIN_360")));
  assert.ok(spinStd.steps.some((s) => s.tags.includes("BACK_180")));

  // low_twist refuses spin
  const spinLow = solveFooting(spinChart, { preset: "low_twist" });
  assert.equal(spinLow.summary.spin_count, 0);
  assert.equal(spinLow.summary.back_180_count, 0);
});

test("JS footing solver: brackets with toe/heel, hold pinning, double 10-panel, overrides & unresolved", () => {
  // 3-note bracket
  const plan3 = solveFooting(makeChart([[0, 1.0], [2, 1.0], [3, 1.0]], "single"), { preset: "standard" });
  assert.ok(plan3.steps[0].tags.includes("BRACKET"));
  assert.equal(plan3.steps[0].left_panels.length + plan3.steps[0].right_panels.length, 3);

  // Hold pinning
  const holdPlan = solveFooting(
    makeChart([[0, 1.0, 2.5], [2, 1.3], [3, 1.6], [4, 1.9]], "single"),
    { preset: "standard" }
  );
  const holdFoot = holdPlan.steps[0].assignments["n_0000"].foot;
  for (const st of holdPlan.steps.slice(1)) {
    assert.equal(st.assignments["n_0000"].foot, holdFoot);
    assert.equal(st.assignments["n_0000"].is_hold_continuation, true);
  }

  // Double traversal + center bridge bracket
  const dblPlan = solveFooting(
    makeChart(
      [[0, 1.0], [2, 1.2], [4, 1.4], [5, 1.6], [7, 1.8], [8, 2.0], [2, 2.4], [3, 2.4], [6, 2.4]],
      "double"
    ),
    { preset: "standard" }
  );
  assert.equal(dblPlan.summary.unresolved_count, 0);
  assert.equal(dblPlan.summary.double_step_count, 0);
  assert.ok(dblPlan.steps[dblPlan.steps.length - 1].tags.includes("BRACKET"));

  // Manual override
  const ovPlan = solveFooting(makeChart([[0, 1.0], [2, 1.2], [4, 1.4]], "single"), { preset: "standard" }, { n_0000: "R" });
  assert.equal(ovPlan.steps[0].assignments["n_0000"].foot, "R");

  // Impossible 5-note chord handled safely
  const imp = solveFooting(
    makeChart([[0, 1.0], [0, 1.5], [1, 1.5], [2, 1.5], [3, 1.5], [4, 1.5], [4, 2.0]], "single")
  );
  assert.equal(imp.summary.unresolved_count, 1);
  assert.ok(imp.steps[1].tags.includes("UNRESOLVED"));

  // Wide Double splits (span=5.0, span=4.0) + 5-panel hold+tap fallback
  const wide = solveFooting(
    makeChart([[1, 1.0], [8, 1.0], [1, 1.5], [2, 1.5], [7, 1.5], [8, 1.5]], "double"),
    { preset: "standard" }
  );
  assert.equal(wide.summary.unresolved_count, 0);
  const hd = solveFooting(
    makeChart([[5, 1.0, 3.0], [7, 1.2, 3.0], [4, 1.4, 3.0], [1, 2.0], [2, 2.0]], "double"),
    { preset: "standard" }
  );
  assert.equal(hd.summary.unresolved_count, 0);
  assert.ok(hd.steps[hd.steps.length - 1].tags.includes("HOLD_SWITCH"));
});

test("JS vision pipeline: dual_single + irregular 2x tab-capture FPS resampling + taps & holds", () => {
  const W = 320;
  const H = 180;
  const LANE_RGB = [
    [30, 185, 245], // 0: blue/cyan
    [240, 50, 75],  // 1: red/magenta
    [245, 200, 35], // 2: yellow/orange
    [240, 50, 75],  // 3: red
    [30, 185, 245], // 4: blue
  ];

  const p1Expected = [
    { lane: 0, t: 1.5, end: null },
    { lane: 2, t: 1.85, end: null },
    { lane: 4, t: 2.2, end: null },
    { lane: 1, t: 2.55, end: null },
    { lane: 3, t: 2.9, end: null },
    { lane: 2, t: 3.3, end: 4.1 }, // hold!
  ];
  const p2Expected = [
    { lane: 4, t: 1.6, end: null },
    { lane: 3, t: 1.95, end: null },
    { lane: 2, t: 2.3, end: null },
    { lane: 1, t: 2.65, end: null },
    { lane: 0, t: 3.0, end: null },
    { lane: 0, t: 3.5, end: null },
    { lane: 4, t: 3.5, end: null }, // jump chord!
  ];

  const recY = Math.round(H * 0.14);
  const lw = Math.round(W * 0.062);
  const arrowR = Math.max(4, Math.round(lw * 0.42));
  const p1X = [0, 1, 2, 3, 4].map((k) => Math.round(W * 0.27) + (k - 2) * lw);
  const p2X = [0, 1, 2, 3, 4].map((k) => Math.round(W * 0.73) + (k - 2) * lw);
  const vyNorm = 1.05; // norm y / sec

  // Simulate irregular 2x tab-capture timestamps (~26-32 video fps, non-uniform dt!)
  const timestamps = [];
  let tCur = 0.0;
  let stepIdx = 0;
  while (tCur <= 5.0) {
    timestamps.push(tCur);
    tCur += 0.032 + (stepIdx % 3) * 0.004; // alternating 32ms, 36ms, 40ms jitter!
    stepIdx++;
  }

  const packedFrames = [];
  const grayThumbnails = [];
  const rgba = new Uint8Array(W * H * 4);

  const fillRect = (x0, y0, x1, y1, rgb) => {
    const lx0 = Math.max(0, Math.round(x0));
    const ly0 = Math.max(0, Math.round(y0));
    const lx1 = Math.min(W - 1, Math.round(x1));
    const ly1 = Math.min(H - 1, Math.round(y1));
    for (let y = ly0; y <= ly1; y++) {
      let p = (y * W + lx0) * 4;
      for (let x = lx0; x <= lx1; x++, p += 4) {
        rgba[p] = rgb[0];
        rgba[p + 1] = rgb[1];
        rgba[p + 2] = rgb[2];
        rgba[p + 3] = 255;
      }
    }
  };

  for (let f = 0; f < timestamps.length; f++) {
    const t = timestamps[f];
    rgba.fill(18);

    // Static receptor white outlines
    for (const xs of [p1X, p2X]) {
      for (const cx of xs) {
        fillRect(cx - arrowR, recY - arrowR, cx + arrowR, recY + arrowR, [185, 185, 195]);
        fillRect(cx - arrowR + 2, recY - arrowR + 2, cx + arrowR - 2, recY + arrowR - 2, [35, 35, 42]);
      }
    }

    // Draw notes for both P1 and P2
    for (const [xs, notes] of [[p1X, p1Expected], [p2X, p2Expected]]) {
      for (const n of notes) {
        const cx = xs[n.lane];
        const rgb = LANE_RGB[n.lane];
        const yHead = recY + (n.t - t) * vyNorm * H;
        if (n.end != null) {
          const yTail = recY + (n.end - t) * vyNorm * H;
          const yStart = Math.max(recY, yHead);
          if (yTail > recY && yStart < H) {
            fillRect(cx - Math.max(2, arrowR >> 1), yStart, cx + Math.max(2, arrowR >> 1), yTail, rgb);
          }
        }
        if (yHead >= recY - 4 && yHead <= H + arrowR) {
          fillRect(cx - arrowR, yHead - arrowR, cx + arrowR, yHead + arrowR, rgb);
        }
      }
    }

    const keepGray = f % Math.max(1, Math.floor(timestamps.length / 40)) === 0;
    const gray = keepGray ? new Uint8Array(W * H) : null;
    const packed = encodeRgbaToPacked(rgba, W, H, null, gray);
    packedFrames.push(packed);
    if (gray) grayThumbnails.push(gray);
  }

  const layout = detectLayoutFromPacked({
    packedFrames,
    grayThumbnails,
    timestamps,
    width: W,
    height: H,
    durationSec: 5.0,
    difficultyHints: ["S16", "S19"],
  });

  assert.equal(layout.layout_type, "dual_single");
  assert.equal(layout.playfields.length, 2);
  assert.equal(layout.playfields[0].label, "S16");
  assert.equal(layout.playfields[1].label, "S19");
  assert.ok(Math.abs(layout.playfields[0].receptor_y - 0.14) < 0.035);

  const charts = extractChartsFromPacked({
    videoId: "syn_js",
    packedFrames,
    timestamps,
    width: W,
    height: H,
    layout,
  });

  // Verify every single note on P1 (including hold!) and P2 (including jump chord!)
  const matchAll = (expected, detected) => {
    assert.equal(detected.length, expected.length, `expected ${expected.length}, got ${JSON.stringify(detected)}`);
    for (const exp of expected) {
      const found = detected.find((d) => d.lane === exp.lane && Math.abs(d.time_sec - exp.t) < 0.045);
      assert.ok(found, `Missing note lane=${exp.lane} t=${exp.t} in ${JSON.stringify(detected)}`);
      if (exp.end != null) {
        assert.equal(found.kind, "hold");
        assert.ok(Math.abs(found.end_sec - exp.end) < 0.10, `Hold end mismatch: ${found.end_sec} vs ${exp.end}`);
      }
    }
  };

  matchAll(p1Expected, charts.p1.notes);
  matchAll(p2Expected, charts.p2.notes);
});

test("JS youtube URL & difficulty hint parsing", () => {
  assert.equal(extractYouTubeId("https://www.youtube.com/watch?v=i06GY6bV25s"), "i06GY6bV25s");
  assert.equal(extractYouTubeId("https://youtu.be/lA4elP80eIw?t=10"), "lA4elP80eIw");
  assert.equal(extractYouTubeId("aA69fvL3ldE"), "aA69fvL3ldE");
  assert.throws(() => extractYouTubeId("https://example.com/nope"));

  assert.deepEqual(parseDifficultyHints("[PUMP IT UP XX] Tropicanic (트로피카닉) S16, S19"), ["S16", "S19"]);
  assert.deepEqual(parseDifficultyHints("[PUMP IT UP XX] Tropicanic (트로피카닉) D21"), ["D21"]);
  assert.deepEqual(parseDifficultyHints("[PUMP IT UP XX] Beethoven Virus(베토벤 바이러스) CO-OPx2"), ["COOP2"]);
  assert.deepEqual(parseDifficultyHints("[PUMP IT UP PHOENIX] Tropicanic (트로피카닉) CO-OPx3"), ["COOP3"]);
});

test("JS MP4 demuxer: synthetic avc1 + ctts v1 + buffered reader & real asset check", async () => {
  const u32 = (n) => {
    const b = Buffer.alloc(4);
    b.writeUInt32BE(n >>> 0, 0);
    return b;
  };
  const i32 = (n) => {
    const b = Buffer.alloc(4);
    b.writeInt32BE(n, 0);
    return b;
  };
  const u16 = (n) => {
    const b = Buffer.alloc(2);
    b.writeUInt16BE(n & 0xffff, 0);
    return b;
  };
  const box = (type, ...parts) => {
    const payload = Buffer.concat(parts);
    return Buffer.concat([u32(8 + payload.length), Buffer.from(type, "latin1"), payload]);
  };
  const fullbox = (type, ver, flags, ...parts) =>
    box(type, Buffer.from([ver, (flags >> 16) & 0xff, (flags >> 8) & 0xff, flags & 0xff]), ...parts);

  const avcCPayload = Buffer.from([0x01, 0x64, 0x00, 0x20, 0xff, 0xe1, 0x00, 0x00]);
  const avcC = box("avcC", avcCPayload);
  const visualFixed = Buffer.alloc(78);
  visualFixed.writeUInt16BE(640, 24);
  visualFixed.writeUInt16BE(360, 26);
  const avc1 = box("avc1", visualFixed, avcC);
  const stsd = fullbox("stsd", 0, 0, u32(1), avc1);

  const ftyp = box("ftyp", Buffer.from("isom", "latin1"), u32(0), Buffer.from("isom", "latin1"));
  const mvhd = fullbox("mvhd", 0, 0, u32(0), u32(0), u32(1000), u32(100), Buffer.alloc(80));
  const mdhd = fullbox("mdhd", 0, 0, u32(0), u32(0), u32(1000), u32(100), u16(0), u16(0));
  const hdlr = fullbox("hdlr", 0, 0, u32(0), Buffer.from("vide", "latin1"), Buffer.alloc(13));
  const stts = fullbox("stts", 0, 0, u32(1), u32(3), u32(33));
  const ctts = fullbox("ctts", 1, 0, u32(3), u32(1), i32(0), u32(1), i32(33), u32(1), i32(-33));
  const stsc = fullbox("stsc", 0, 0, u32(1), u32(1), u32(3), u32(1));
  const stsz = fullbox("stsz", 0, 0, u32(0), u32(3), u32(10), u32(8), u32(6));
  const stss = fullbox("stss", 0, 0, u32(1), u32(1));
  const mdatPayload = Buffer.from("0123456789ABCDEFGH123456", "latin1");
  const mdat = box("mdat", mdatPayload);

  // Build once with placeholder stco to get exact mdat payload offset
  const makeMp4 = (mdatDataOff) => {
    const stco = fullbox("stco", 0, 0, u32(1), u32(mdatDataOff));
    const stbl = box("stbl", stsd, stts, ctts, stsc, stsz, stco, stss);
    const minf = box("minf", stbl);
    const mdia = box("mdia", mdhd, hdlr, minf);
    const trak = box("trak", mdia);
    const moov = box("moov", mvhd, trak);
    return Buffer.concat([ftyp, moov, mdat]);
  };
  const dummy = makeMp4(0);
  const realBuf = makeMp4(dummy.length - mdatPayload.length);

  const bufToFileLike = (b) => ({
    size: b.length,
    slice(start, end) {
      const sub = b.subarray(start, end);
      return {
        async arrayBuffer() {
          return sub.buffer.slice(sub.byteOffset, sub.byteOffset + sub.byteLength);
        },
      };
    },
  });

  const synFile = bufToFileLike(realBuf);
  const synTrack = await parseMp4VideoTrack(synFile);
  assert.equal(synTrack.config.codec, "avc1.640020");
  assert.equal(synTrack.config.codedWidth, 640);
  assert.equal(synTrack.config.codedHeight, 360);
  assert.deepEqual(Buffer.from(synTrack.config.description), avcCPayload);
  assert.equal(synTrack.samples.length, 3);
  assert.equal(synTrack.samples[0].isKey, true);
  assert.equal(synTrack.samples[1].isKey, false);
  assert.equal(synTrack.samples[1].cts, 33);
  assert.equal(synTrack.samples[2].cts, -33);
  assert.ok(Math.abs(synTrack.samples[1].ptsSec - 0.066) < 1e-6);
  assert.ok(Math.abs(synTrack.samples[2].ptsSec - 0.033) < 1e-6);

  const reader = createBufferedSliceReader(synFile, 12);
  const s0 = await reader.read(synTrack.samples[0].offset, synTrack.samples[0].size);
  const s1 = await reader.read(synTrack.samples[1].offset, synTrack.samples[1].size);
  const s2 = await reader.read(synTrack.samples[2].offset, synTrack.samples[2].size);
  assert.equal(Buffer.from(s0).toString("latin1"), "0123456789");
  assert.equal(Buffer.from(s1).toString("latin1"), "ABCDEFGH");
  assert.equal(Buffer.from(s2).toString("latin1"), "123456");

  // Also verify against real asset MP4 when present locally
  const assetPath = path.resolve("asset/Tropicanic_S16_S19.mp4");
  if (fs.existsSync(assetPath)) {
    const stat = fs.statSync(assetPath);
    const fd = fs.openSync(assetPath, "r");
    try {
      const fdFile = {
        size: stat.size,
        slice(start, end) {
          return {
            async arrayBuffer() {
              const len = Math.max(0, end - start);
              const out = Buffer.alloc(len);
              fs.readSync(fd, out, 0, len, start);
              return out.buffer.slice(out.byteOffset, out.byteOffset + out.byteLength);
            },
          };
        },
      };
      const track = await parseMp4VideoTrack(fdFile);
      assert.equal(track.config.codec, "avc1.640020");
      assert.equal(track.config.codedWidth, 1280);
      assert.equal(track.config.codedHeight, 720);
      assert.equal(track.samples.length, 6959);
      assert.ok(Math.abs(track.durationSec - 116) < 1);
      const firstKey = track.samples.find((s) => s.isKey);
      assert.ok(firstKey && Math.abs(firstKey.ptsSec) < 0.1);
      const lastSample = track.samples[track.samples.length - 1];
      assert.ok(Math.abs(lastSample.ptsSec - 115.97) < 0.15);
      for (const s of track.samples) {
        assert.ok(s.offset >= 0 && s.offset + s.size <= stat.size);
      }
    } finally {
      fs.closeSync(fd);
    }
  }
});

test("JS vision pipeline: preserves SV slowdown+accel segments and does not fake holds on slowdown taps", () => {
  const W = 320;
  const H = 180;
  const LANE_RGB = [
    [30, 185, 245],
    [240, 50, 75],
    [245, 200, 35],
    [240, 50, 75],
    [30, 185, 245],
  ];
  const recY = Math.round(H * 0.14);
  const lw = Math.round(W * 0.062);
  const arrowR = Math.max(4, Math.round(lw * 0.34));
  const xs = [0, 1, 2, 3, 4].map((k) => Math.round(W * 0.5) + (k - 2) * lw);

  // Piece-wise scroll speed curve: 0..3.5s normal (1.15), 3.5..6.5s half-speed slowdown (0.58),
  // 6.5..9.0s smooth ramp back to 1.15, 9.0..12.0s normal (1.15)
  const duration = 12.0;
  const fps = 30.0;
  const dt = 1.0 / fps;
  const vyAt = (t) => {
    if (t < 3.5) return 1.15;
    if (t < 6.5) return 0.58;
    if (t < 9.0) return 0.58 + (1.15 - 0.58) * ((t - 6.5) / 2.5);
    return 1.15;
  };
  const nF = Math.floor(duration * fps) + 1;
  const timestamps = Array.from({ length: nF }, (_, i) => i * dt);
  const cumNormY = new Float64Array(nF);
  for (let i = 1; i < nF; i++) cumNormY[i] = cumNormY[i - 1] + vyAt(timestamps[i - 1]) * dt;
  const sampleCum = (t) => {
    const f = Math.max(0, Math.min(nF - 1.001, t * fps));
    const i0 = Math.floor(f);
    const a = f - i0;
    return cumNormY[i0] * (1 - a) + cumNormY[i0 + 1] * a;
  };

  // All TAP notes across normal, slowdown, accel, and recovery sections
  const expected = [];
  for (let i = 0; i < 34; i++) {
    const t = 1.2 + i * 0.28;
    if (t > 10.6) break;
    expected.push({ lane: [0, 2, 4, 3, 1][i % 5], t });
  }

  const packedFrames = [];
  const rgba = new Uint8Array(W * H * 4);
  const fillRect = (x0, y0, x1, y1, rgb) => {
    const lx0 = Math.max(0, Math.round(x0));
    const ly0 = Math.max(0, Math.round(y0));
    const lx1 = Math.min(W - 1, Math.round(x1));
    const ly1 = Math.min(H - 1, Math.round(y1));
    for (let y = ly0; y <= ly1; y++) {
      let p = (y * W + lx0) * 4;
      for (let x = lx0; x <= lx1; x++, p += 4) {
        rgba[p] = rgb[0];
        rgba[p + 1] = rgb[1];
        rgba[p + 2] = rgb[2];
        rgba[p + 3] = 255;
      }
    }
  };

  for (let f = 0; f < nF; f++) {
    const t = timestamps[f];
    const cy = cumNormY[f];
    rgba.fill(18);
    for (const cx of xs) {
      fillRect(cx - arrowR, recY - arrowR, cx + arrowR, recY + arrowR, [185, 185, 195]);
      fillRect(cx - arrowR + 2, recY - arrowR + 2, cx + arrowR - 2, recY + arrowR - 2, [35, 35, 42]);
    }
    for (const n of expected) {
      const yHead = recY + (sampleCum(n.t) - cy) * H;
      if (yHead >= recY - 4 && yHead <= H + arrowR) {
        const cx = xs[n.lane];
        fillRect(cx - arrowR, yHead - arrowR, cx + arrowR, yHead + arrowR, LANE_RGB[n.lane]);
      }
    }
    packedFrames.push(encodeRgbaToPacked(rgba, W, H));
  }

  const layout = {
    video_id: "sv_syn",
    layout_type: "single_solo",
    width: W,
    height: H,
    fps,
    duration_sec: duration,
    play_start_sec: 0.0,
    play_end_sec: duration,
    playfields: [
      {
        id: "p1",
        label: "S18",
        mode: "single",
        receptor_y: 0.14,
        lane_x: xs.map((x) => x / W),
        lane_width: lw / W,
        scan_y_top: 0.18,
        scan_y_bottom: 0.92,
        confidence: 1.0,
      },
    ],
  };

  const charts = extractChartsFromPacked({
    videoId: "sv_syn",
    packedFrames,
    timestamps,
    width: W,
    height: H,
    layout,
  });

  const ch = charts.p1;
  assert.ok(ch.scroll_segments.length >= 3, `expected >=3 SV segments, got ${JSON.stringify(ch.scroll_segments)}`);
  const minVy = Math.min(...ch.scroll_segments.map((s) => s.norm_vy_per_sec));
  assert.ok(minVy < 0.78, `slowdown segment was wiped out: ${JSON.stringify(ch.scroll_segments)}`);
  const fakeHolds = ch.notes.filter((n) => n.kind === "hold");
  assert.equal(fakeHolds.length, 0, `slowdown taps misclassified as holds: ${JSON.stringify(fakeHolds)}`);
  assert.ok(ch.notes.length >= expected.length - 1, `missing notes: got ${ch.notes.length} of ${expected.length}`);
});

test("JS footing solver: fast zure chord bottom-arrow lag merges and slides without merging B->T->T rolls", () => {
  // Re:End S21 zure: 7 -> 5 -> (1,9) with 30ms T->B lag, then 9 -> 5 -> (7,3) with 29ms T->B lag
  const zurePlan = solveFooting(
    makeChart(
      [
        [1, 1.000], [2, 1.086], [3, 1.151], [0, 1.181],
        [3, 1.569], [2, 1.654], [1, 1.715], [4, 1.744],
      ],
      "single"
    ),
    { preset: "standard" }
  );
  assert.equal(zurePlan.steps.length, 6);
  assert.equal(zurePlan.summary.twist_count, 0);
  assert.equal(zurePlan.summary.double_step_count, 0);
  assert.ok(zurePlan.steps.every((s) => s.facing_deg === 0));
  assert.deepEqual(zurePlan.steps[2].left_panels, [0]);
  assert.deepEqual(zurePlan.steps[2].right_panels, [3]);
  assert.deepEqual(zurePlan.steps[5].left_panels, [1]);
  assert.deepEqual(zurePlan.steps[5].right_panels, [4]);

  // Genuine staggered B->T->T hold roll (Uh-Heung S22 style) must NOT merge
  const rollPlan = solveFooting(
    makeChart([[0, 1.000, 1.4], [4, 1.000, 1.4], [1, 1.028, 1.4], [3, 1.058, 1.4]], "single"),
    { preset: "standard" }
  );
  assert.equal(rollPlan.steps.length, 3);
});

test("JS receptor flash calibration aligns inter-lane offsets and ignores beat pulse", () => {
  const fps = 50.0;
  const nEval = 1000;
  const nLanes = 5;
  const rec = new Float32Array(nEval * nLanes);

  // Common-mode beat-sync pulse every 0.5s across all 5 lanes
  for (let f = 0; f < nEval; f++) {
    const phase = (f / fps) % 0.5;
    if (phase < 0.09) {
      const val = 0.55 * (1.0 - phase / 0.09);
      for (let k = 0; k < nLanes; k++) rec[f * nLanes + k] = val;
    }
  }

  const addFlash = (lane, tTrue) => {
    const f0 = Math.round(tTrue * fps);
    for (let df = 0; df < 8; df++) {
      const idx = f0 + df;
      if (idx >= 0 && idx < nEval) {
        const amp = 0.85 * (1.0 - df / 8.0);
        rec[idx * nLanes + lane] = Math.min(1.0, rec[idx * nLanes + lane] + amp);
      }
    }
  };

  const offsets = { 0: 0.020, 4: 0.020, 1: -0.015, 3: -0.015, 2: 0.0 };
  const notes = [];
  const truth = new Map();
  let nid = 0;
  const push = (lane, tTrue) => {
    addFlash(lane, tTrue);
    const id = `n_${String(nid++).padStart(4, "0")}`;
    truth.set(id, tTrue);
    notes.push({
      id,
      lane,
      time_sec: Number((tTrue + offsets[lane]).toFixed(4)),
      end_sec: null,
      kind: "tap",
      confidence: 0.95,
      source: "auto",
    });
  };

  for (let i = 0; i < 5; i++) {
    const base = 1.15 + i * 2.5;
    push(0, base);
    push(4, base + 0.45);
    push(1, base + 0.90);
    push(3, base + 1.35);
    push(2, base + 1.80);
  }
  const chordT = 15.15;
  push(1, chordT);
  push(4, chordT);
  const chordIds = [notes[notes.length - 2].id, notes[notes.length - 1].id];

  const cal = calibrateWithReceptorFlash(notes, rec, nEval, nLanes, 0.0, fps);
  const byId = new Map(cal.map((n) => [n.id, n]));
  for (const [id, tTrue] of truth.entries()) {
    assert.ok(Math.abs(byId.get(id).time_sec - tTrue) < 0.010, `${id}: got ${byId.get(id).time_sec}, expected ${tTrue}`);
  }
  const chordSpread = Math.abs(byId.get(chordIds[0]).time_sec - byId.get(chordIds[1]).time_sec);
  assert.ok(chordSpread < 0.010, `chord spread stayed ${(chordSpread * 1000).toFixed(1)}ms`);

  // No-flash graceful no-op
  const uncal = calibrateWithReceptorFlash(notes, new Float32Array(nEval * nLanes), nEval, nLanes, 0.0, fps);
  assert.deepEqual(uncal.map((n) => n.time_sec), notes.map((n) => n.time_sec));
});

test("JS vision pipeline: short holds are not split into 2 taps while real 2-tap jacks stay separate", () => {
  const W = 320, H = 180;
  const recY = Math.round(H * 0.14);
  const lw = Math.round(W * 0.056);
  const arrowR = Math.max(3, Math.round(lw * 0.38));
  const xs = [0, 1, 2, 3, 4].map((k) => Math.round(W * 0.5 + (k - 2) * lw));
  const LANE_RGB = [
    [40, 210, 255],
    [255, 70, 95],
    [255, 225, 45],
    [255, 70, 95],
    [40, 210, 255],
  ];

  const duration = 4.6;
  const fps = 30.0;
  const vy = 1.45 * H;
  const nF = Math.floor(duration * fps) + 1;
  const timestamps = Array.from({ length: nF }, (_, i) => i / fps);

  const expected = [
    { lane: 0, t: 1.50, end: null },
    { lane: 1, t: 1.90, end: 1.995 },
    { lane: 3, t: 2.35, end: 2.455 },
    { lane: 2, t: 2.95, end: null },
    { lane: 2, t: 3.13, end: null },
    { lane: 4, t: 3.55, end: null },
  ];

  const rgba = new Uint8Array(W * H * 4);
  const fillRect = (x0, y0, x1, y1, rgb) => {
    const lx0 = Math.max(0, Math.round(x0));
    const ly0 = Math.max(0, Math.round(y0));
    const lx1 = Math.min(W - 1, Math.round(x1));
    const ly1 = Math.min(H - 1, Math.round(y1));
    for (let y = ly0; y <= ly1; y++) {
      let p = (y * W + lx0) * 4;
      for (let x = lx0; x <= lx1; x++, p += 4) {
        rgba[p] = rgb[0];
        rgba[p + 1] = rgb[1];
        rgba[p + 2] = rgb[2];
        rgba[p + 3] = 255;
      }
    }
  };

  const packedFrames = [];
  for (let f = 0; f < nF; f++) {
    const t = timestamps[f];
    rgba.fill(18);
    for (const cx of xs) {
      fillRect(cx - arrowR, recY - arrowR, cx + arrowR, recY + arrowR, [185, 185, 195]);
      fillRect(cx - arrowR + 2, recY - arrowR + 2, cx + arrowR - 2, recY + arrowR - 2, [35, 35, 42]);
    }
    for (const n of expected) {
      const yHead = recY + (n.t - t) * vy;
      const cx = xs[n.lane];
      if (n.end != null) {
        const yTail = recY + (n.end - t) * vy;
        const yStart = Math.max(recY, yHead);
        const bodyRgb = LANE_RGB[n.lane].map((c) => Math.round(c * 0.60));
        if (yTail > recY && yStart < H) {
          fillRect(cx - arrowR * 0.65, yStart, cx + arrowR * 0.65, yTail, bodyRgb);
        }
        if (yTail >= recY - 4 && yTail <= H + arrowR) {
          fillRect(cx - arrowR, yTail - arrowR, cx + arrowR, yTail + arrowR, LANE_RGB[n.lane]);
        }
      }
      if (yHead >= recY - 4 && yHead <= H + arrowR) {
        fillRect(cx - arrowR, yHead - arrowR, cx + arrowR, yHead + arrowR, LANE_RGB[n.lane]);
      }
    }
    packedFrames.push(encodeRgbaToPacked(rgba, W, H));
  }

  const layout = {
    video_id: "sh_syn",
    layout_type: "single_solo",
    width: W,
    height: H,
    fps,
    duration_sec: duration,
    play_start_sec: 0.0,
    play_end_sec: duration,
    playfields: [
      {
        id: "p1",
        label: "S19",
        mode: "single",
        receptor_y: 0.14,
        lane_x: xs.map((x) => x / W),
        lane_width: lw / W,
        scan_y_top: 0.18,
        scan_y_bottom: 0.92,
        confidence: 1.0,
      },
    ],
  };

  const charts = extractChartsFromPacked({
    videoId: "sh_syn",
    packedFrames,
    timestamps,
    width: W,
    height: H,
    layout,
  });

  const notes = charts.p1.notes;
  const holds = notes.filter((n) => n.kind === "hold");
  assert.deepEqual(holds.map((h) => h.lane), [1, 3], `notes=${JSON.stringify(notes)}`);
  const jack = notes.filter((n) => n.lane === 2);
  assert.equal(jack.length, 2, `jack=${JSON.stringify(jack)}`);
  assert.ok(jack.every((n) => n.kind === "tap"), `jack=${JSON.stringify(jack)}`);
  assert.equal(notes.length, expected.length, `notes=${JSON.stringify(notes)}`);
});

test("JS footing solver: fast single-to-chord brackets with free foot while relaxed jump splits normally", () => {
  const fastPlan = solveFooting(
    makeChart(
      [[4, 1.000], [1, 1.050], [3, 1.130], [0, 1.225], [1, 1.275], [2, 1.275]],
      "single"
    ),
    { preset: "standard" }
  );
  assert.equal(fastPlan.summary.double_step_count, 0);
  const last = fastPlan.steps[fastPlan.steps.length - 1];
  assert.deepEqual(last.left_panels, [0]);
  assert.deepEqual(last.right_panels, [1, 2]);
  assert.ok(last.tags.includes("BRACKET"));

  const relaxedPlan = solveFooting(
    makeChart([[0, 1.000], [1, 1.200], [2, 1.200]], "single"),
    { preset: "standard" }
  );
  const rl = relaxedPlan.steps[relaxedPlan.steps.length - 1];
  assert.deepEqual(rl.left_panels, [1]);
  assert.deepEqual(rl.right_panels, [2]);
  assert.ok(!rl.tags.includes("BRACKET"));

  // Re:End S21 39.4..40.3s bracket trill: BOTH -> single fast relocation keeps clean L / R separation
  const trillPlan = solveFooting(
    makeChart(
      [
        [1, 1.000],
        [2, 1.146], [3, 1.146],
        [0, 1.232],
        [2, 1.354], [3, 1.354],
        [1, 1.418],
        [2, 1.564], [3, 1.564],
        [0, 1.650],
        [2, 1.772], [3, 1.772],
        [1, 1.839],
      ],
      "single"
    ),
    { preset: "standard" }
  );
  assert.equal(trillPlan.summary.double_step_count, 0);
  for (const idx of [1, 3, 5, 7]) {
    const st = trillPlan.steps[idx];
    assert.deepEqual(st.right_panels, [2, 3]);
    assert.ok(st.tags.includes("BRACKET"));
  }

  // Re:End D25 8.9..9.4s: keep holding foot planted at hold end, bracket chord with free foot
  const holdTailPlan = solveFooting(
    makeChart([[3, 1.000], [5, 1.142, 1.425], [2, 1.425], [4, 1.425]], "double"),
    { preset: "standard" }
  );
  const htLast = holdTailPlan.steps[holdTailPlan.steps.length - 1];
  assert.deepEqual(htLast.right_panels, [5]);
  assert.deepEqual(htLast.left_panels, [2, 4]);
  assert.ok(htLast.tags.includes("BRACKET"));
});

test("JS vision pipeline: CO-OPx3 hintless detection and per-player color separation", () => {
  const W = 320;
  const H = 180;
  const recY = Math.round(H * 0.14);
  const lw = Math.round(W * 0.062);
  const arrowR = Math.max(3, Math.round(lw * 0.36));
  const xs = Array.from({ length: 10 }, (_, k) => Math.round(W * 0.5 + (k - 4.5) * lw));
  const CH_RGB = {
    red: [240, 50, 75],
    blue: [30, 185, 245],
    yellow: [245, 210, 35],
  };

  const p1Exp = [{ lane: 0, t: 1.5, end: null }, { lane: 4, t: 1.9, end: null }, { lane: 7, t: 2.3, end: null }, { lane: 9, t: 2.7, end: null }];
  const p2Exp = [{ lane: 1, t: 1.6, end: null }, { lane: 2, t: 2.0, end: null }, { lane: 6, t: 2.4, end: null }, { lane: 8, t: 2.8, end: null }];
  const p3Exp = [{ lane: 0, t: 1.75, end: null }, { lane: 3, t: 2.15, end: null }, { lane: 5, t: 2.55, end: 3.25 }, { lane: 8, t: 3.0, end: null }];

  const duration = 4.2;
  const fps = 30.0;
  const vy = 1.05 * H;
  const nF = Math.floor(duration * fps) + 1;
  const timestamps = Array.from({ length: nF }, (_, i) => i / fps);
  const rgba = new Uint8Array(W * H * 4);
  const packedFrames = [];
  const grayThumbnails = [];

  const fillRect = (x0, y0, x1, y1, rgb) => {
    const lx0 = Math.max(0, Math.round(x0));
    const ly0 = Math.max(0, Math.round(y0));
    const lx1 = Math.min(W - 1, Math.round(x1));
    const ly1 = Math.min(H - 1, Math.round(y1));
    for (let y = ly0; y <= ly1; y++) {
      let p = (y * W + lx0) * 4;
      for (let x = lx0; x <= lx1; x++, p += 4) {
        rgba[p] = rgb[0];
        rgba[p + 1] = rgb[1];
        rgba[p + 2] = rgb[2];
        rgba[p + 3] = 255;
      }
    }
  };

  for (let f = 0; f < nF; f++) {
    const t = timestamps[f];
    rgba.fill(18);
    for (const cx of xs) {
      fillRect(cx - arrowR, recY - arrowR, cx + arrowR, recY + arrowR, [185, 185, 195]);
      fillRect(cx - arrowR + 2, recY - arrowR + 2, cx + arrowR - 2, recY + arrowR - 2, [35, 35, 42]);
    }
    for (const [ch, list] of [["red", p1Exp], ["blue", p2Exp], ["yellow", p3Exp]]) {
      const rgb = CH_RGB[ch];
      for (const n of list) {
        const cx = xs[n.lane];
        const yHead = recY + (n.t - t) * vy;
        if (n.end != null) {
          const yTail = recY + (n.end - t) * vy;
          const yStart = Math.max(recY, yHead);
          if (yTail > recY && yStart < H) {
            fillRect(cx - Math.max(2, arrowR >> 1), yStart, cx + Math.max(2, arrowR >> 1), yTail, rgb);
          }
        }
        if (yHead >= recY - 4 && yHead <= H + arrowR) {
          fillRect(cx - arrowR, yHead - arrowR, cx + arrowR, yHead + arrowR, rgb);
        }
      }
    }
    const keepGray = f % 3 === 0;
    const gray = keepGray ? new Uint8Array(W * H) : null;
    packedFrames.push(encodeRgbaToPacked(rgba, W, H, null, gray));
    if (gray) grayThumbnails.push(gray);
  }

  const layout = detectLayoutFromPacked({
    packedFrames,
    grayThumbnails,
    timestamps,
    width: W,
    height: H,
    durationSec: duration,
    difficultyHints: [],
  });
  assert.equal(layout.layout_type, "coop_3");
  assert.deepEqual(layout.playfields.map((pf) => [pf.id, pf.color_channel, pf.mode]), [
    ["p1", "red", "double"],
    ["p2", "blue", "double"],
    ["p3", "yellow", "double"],
  ]);

  const charts = extractChartsFromPacked({
    videoId: "syn_coop3_js",
    packedFrames,
    timestamps,
    width: W,
    height: H,
    layout,
  });
  for (const [pid, exp] of [["p1", p1Exp], ["p2", p2Exp], ["p3", p3Exp]]) {
    const det = charts[pid].notes;
    assert.equal(det.length, exp.length, `${pid}: expected ${exp.length}, got ${JSON.stringify(det)}`);
    for (const e of exp) {
      const hit = det.find((d) => d.lane === e.lane && Math.abs(d.time_sec - e.t) < 0.05);
      assert.ok(hit, `${pid}: missing ${JSON.stringify(e)} in ${JSON.stringify(det)}`);
      if (e.end != null) assert.equal(hit.kind, "hold");
    }
  }
});

test("JS footing solver: 15-degree torso facing grid uses intermediate angles", () => {
  const plan = solveFooting(
    makeChart([[4, 0.85], [0, 1.0], [1, 1.15], [3, 1.30], [4, 1.45], [0, 1.60]], "single"),
    { preset: "standard" }
  );
  assert.equal(plan.summary.unresolved_count, 0);
  assert.ok(plan.steps.every((s) => Math.abs(s.facing_deg) % 15 === 0));
  assert.ok(
    plan.steps.some((s) => Math.abs(s.facing_deg) % 45 !== 0),
    `facings=${JSON.stringify(plan.steps.map((s) => s.facing_deg))}`
  );
});

test("JS vision pipeline: rejects ghost notes from receptor halos and mid-screen judgment flashes", () => {
  const W = 320;
  const H = 180;
  const recY = Math.round(H * 0.16);
  const lw = Math.round(W * 0.057);
  const arrowR = Math.max(3, Math.round(lw * 0.36));
  const xs = Array.from({ length: 10 }, (_, k) => Math.round(W * 0.24 + k * lw));
  const BLUE = [30, 185, 245];
  const RED = [240, 50, 75];

  const duration = 5.4;
  const fps = 30.0;
  const vy = 1.0 * H;
  const nF = Math.floor(duration * fps) + 1;
  const timestamps = Array.from({ length: nF }, (_, i) => i / fps);
  const rgba = new Uint8Array(W * H * 4);
  const packedFrames = [];

  const fillRect = (x0, y0, x1, y1, rgb) => {
    const lx0 = Math.max(0, Math.round(x0));
    const ly0 = Math.max(0, Math.round(y0));
    const lx1 = Math.min(W - 1, Math.round(x1));
    const ly1 = Math.min(H - 1, Math.round(y1));
    for (let y = ly0; y <= ly1; y++) {
      let p = (y * W + lx0) * 4;
      for (let x = lx0; x <= lx1; x++, p += 4) {
        rgba[p] = rgb[0];
        rgba[p + 1] = rgb[1];
        rgba[p + 2] = rgb[2];
        rgba[p + 3] = 255;
      }
    }
  };

  // Real scrolling blue notes on lane 4 + constant red notes on lane 1 so scroll velocity is strong
  const realBlue = [1.2, 1.9, 3.6, 4.4];
  const redVel = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5];

  for (let f = 0; f < nF; f++) {
    const t = timestamps[f];
    rgba.fill(18);
    for (const cx of xs) {
      fillRect(cx - arrowR, recY - arrowR, cx + arrowR, recY + arrowR, [185, 185, 195]);
    }
    for (const tt of redVel) {
      const yH = recY + (tt - t) * vy;
      if (yH >= recY - 4 && yH <= H + arrowR) {
        fillRect(xs[1] - arrowR, yH - arrowR, xs[1] + arrowR, yH + arrowR, RED);
      }
    }
    for (const tt of realBlue) {
      const yH = recY + (tt - t) * vy;
      if (yH >= recY - 4 && yH <= H + arrowR) {
        fillRect(xs[4] - arrowR, yH - arrowR, xs[4] + arrowR, yH + arrowR, BLUE);
      }
    }
    // Ghost receptor halo (y in [0.18, 0.29]) + mid-screen PERFECT flash (y in [0.36, 0.50]) on lane 4
    if (t >= 2.45 && t <= 2.75) {
      fillRect(xs[4] - arrowR, H * 0.18, xs[4] + arrowR, H * 0.29, BLUE);
    }
    if (t >= 2.25 && t <= 2.55) {
      fillRect(xs[4] - arrowR, H * 0.36, xs[4] + arrowR, H * 0.50, BLUE);
    }
    packedFrames.push(encodeRgbaToPacked(rgba, W, H));
  }

  const layout = {
    layout_type: "coop_2",
    width: W,
    height: H,
    fps,
    duration_sec: duration,
    play_start_sec: 0.0,
    play_end_sec: duration,
    playfields: [
      { id: "p1", label: "1P", mode: "double", receptor_y: 0.16, lane_x: xs.map((x) => x / W), lane_width: lw / W, scan_y_top: 0.19, scan_y_bottom: 0.92, confidence: 1, color_channel: "red" },
      { id: "p2", label: "2P", mode: "double", receptor_y: 0.16, lane_x: xs.map((x) => x / W), lane_width: lw / W, scan_y_top: 0.19, scan_y_bottom: 0.92, confidence: 1, color_channel: "blue" },
    ],
  };

  const charts = extractChartsFromPacked({
    videoId: "ghost_syn",
    packedFrames,
    timestamps,
    width: W,
    height: H,
    layout,
  });

  const lane4 = charts.p2.notes.filter((n) => n.lane === 4);
  assert.equal(lane4.length, realBlue.length, `ghosts detected: ${JSON.stringify(lane4)}`);
  for (let i = 0; i < realBlue.length; i++) {
    assert.ok(Math.abs(lane4[i].time_sec - realBlue[i]) < 0.06, `note=${JSON.stringify(lane4[i])}`);
  }
});

test("JS footing solver: CO-OP idle-foot evasion and breathing-room spacing", () => {
  const mk = (id, items) => ({ ...makeChart(items, "double"), playfield_id: id });

  const c1 = mk("p1", [[0, 1.0], [1, 1.3], [0, 1.6]]);
  const c2 = mk("p2", [[9, 1.0], [7, 1.3], [9, 1.6]]);
  const p2 = solveFooting(c2, { preset: "standard" }, null, [c1]);
  for (const s of p2.steps) {
    assert.ok(!s.left_panels.includes(0) && !s.right_panels.includes(0));
    assert.ok(!s.left_panels.includes(1) && !s.right_panels.includes(1));
  }

  const s1 = mk("p1", [[2, 1.0], [4, 1.0], [2, 1.3], [4, 1.3]]);
  const s2 = mk("p2", [[5, 1.0], [7, 1.0], [5, 1.3], [7, 1.3]]);
  const indep1 = solveFooting(s1, { preset: "standard", heel_toe: true });
  const indep2 = solveFooting(s2, { preset: "standard", heel_toe: true });
  const coopPlans = {
    p1: solveFooting(s1, { preset: "standard", heel_toe: true }, null, [s2]),
    p2: solveFooting(s2, { preset: "standard", heel_toe: true }, null, [s1]),
  };
  resolveCoopSpacing(coopPlans, true);

  const metrics = (a, b) => {
    const sa = a.steps[0];
    const sb = b.steps[0];
    const fa = [sa.left_pos, sa.right_pos];
    const fb = [sb.left_pos, sb.right_pos];
    let minF = Infinity;
    for (const pa of fa) for (const pb of fb) minF = Math.min(minF, Math.hypot(pa[0] - pb[0], pa[1] - pb[1]));
    const ca = [(fa[0][0] + fa[1][0]) * 0.5, (fa[0][1] + fa[1][1]) * 0.5];
    const cb = [(fb[0][0] + fb[1][0]) * 0.5, (fb[0][1] + fb[1][1]) * 0.5];
    return [minF, Math.hypot(ca[0] - cb[0], ca[1] - cb[1])];
  };
  const [indF, indC] = metrics(indep1, indep2);
  const [spF, spC] = metrics(coopPlans.p1, coopPlans.p2);
  assert.ok(spF > indF, `foot sep ${spF} <= ${indF}`);
  assert.ok(spC > indC, `com sep ${spC} <= ${indC}`);
  assert.ok(coopPlans.p1.steps[0].right_pos[0] < indep1.steps[0].right_pos[0]);
  assert.ok(coopPlans.p2.steps[0].left_pos[0] > indep2.steps[0].left_pos[0]);
});


test("JS simfiles: SSC parser, split timing, CO-OP X/Y/Z, title matching, and FFT cross-correlation sync", () => {
  const sampleSsc = `#TITLE:Re \\: End of a Dream;
#ARTIST:uma vs. Morimori Atsushi;
#OFFSET:-0.100;
#BPMS:0.000=120.000;
#NOTEDATA:;
#STEPSTYPE:pump-single;
#METER:19;
#DESCRIPTION:S19;
#OFFSET:0.000;
#BPMS:0.000=120.000,4.000=240.000;
#STOPS:2.000=0.500;
#DELAYS:3.000=0.250;
#WARPS:6.000=1.000;
#SPEEDS:0.000=1.000=0.000=0,4.000=0.500=0.000=0;
#NOTES:
10000
01000
00200
{1|f}0001
,
00300
00001
00010
00000
;
#NOTEDATA:;
#STEPSTYPE:pump-double;
#METER:99;
#DESCRIPTION:DP99 COOP 3P;
#OFFSET:0.000;
#BPMS:0.000=120.000;
#NOTES:
X000000000
0Y00000000
00Z0000000
00x0000y0z
,
0030000303
0000000000
0000000000
0000000000
;
`;
  assert.equal(unescapeSsc("Re \\: End of a Dream"), "Re : End of a Dream");
  const hdr = parseSscHeader(sampleSsc);
  assert.equal(hdr.title, "Re : End of a Dream");
  assert.equal(hdr.charts.length, 2);
  assert.equal(hdr.charts[0].chart_type, "s");
  assert.equal(hdr.charts[1].chart_type, "c3");
  assert.equal(hdr.charts[1].is_official, true);

  const s19 = parseSscChart(sampleSsc, 0);
  const notes = s19.notes_by_player.main;
  assert.equal(notes.length, 6);
  assert.ok(Math.abs(notes[2].time_sec - 1.0) < 1e-3);
  assert.ok(Math.abs(notes[2].end_sec - 2.75) < 1e-3);
  assert.ok(Math.abs(notes[3].time_sec - 2.25) < 1e-3);
  assert.ok(Math.abs(notes[4].time_sec - 3.0) < 1e-3);
  assert.ok(s19.rel_scroll_segments.some(([, , r]) => r < 0.7));

  const coop = parseSscChart(sampleSsc, 1);
  assert.equal(coop.coop_players, 3);
  assert.deepEqual(Object.keys(coop.notes_by_player).sort(), ["p1", "p2", "p3"]);

  const index = JSON.parse(fs.readFileSync(path.resolve("docs/simfiles_index.json"), "utf8"));
  assert.ok(index.songs.length > 1000);
  const m1 = matchVideoToSimfile(index, "[PUMP IT UP PHOENIX] Euphorianic (유포리아닉) S16, S19", ["S16", "S19"]);
  assert.ok(m1 && m1.song.title === "Euphorianic");
  const m2 = matchVideoToSimfile(index, "[PUMP IT UP PHOENIX] Tropicanic (트로피카닉) CO-OPx3", ["COOP3"]);
  assert.ok(m2 && m2.song.title === "Tropicanic" && m2.chart_assignments.coop !== undefined);
  const dualLayout = {
    layout_type: "dual_single",
    playfields: [{ id: "p1", mode: "single" }, { id: "p2", mode: "single" }],
  };
  const mMirror = matchVideoToSimfile(
    index,
    "[PUMP IT UP XX] Re：End of a Dream (Re：엔드 오브 어 드림) S23",
    ["S23"],
    dualLayout
  );
  assert.ok(
    mMirror &&
      mMirror.song.title === "Re : End of a Dream" &&
      mMirror.chart_assignments.p1 === mMirror.chart_assignments.p2
  );
  const mBad = matchVideoToSimfile(index, "Beethoven Virus (EZ2ON SHD15) S24 [FEFEMZ*]", ["S24"]);
  assert.equal(mBad, null);
  assert.ok(searchSongs(index, "euphor").length > 0);

  // Synthetic FFT cross-correlation alignment test (+4.37s shift)
  const rows = [];
  for (let i = 0; i < 40; i++) {
    const row = ["0", "0", "0", "0", "0"];
    row[(i * 7 + (i >> 2)) % 5] = "1";
    rows.push(row.join(""));
  }
  const measures = [];
  for (let i = 0; i < rows.length; i += 4) measures.push(rows.slice(i, i + 4).join("\n"));
  const syncSsc = `#TITLE:SyncTest;\n#OFFSET:0;\n#BPMS:0=120;\n#NOTEDATA:;\n#STEPSTYPE:pump-single;\n#METER:15;\n#DESCRIPTION:S15;\n#NOTES:\n${measures.join("\n,\n")}\n;\n`;
  const parsed = parseSscChart(syncSsc, 0);
  const trueDelta = 4.37;
  const dur = 30.0;
  const nSamples = Math.ceil(dur * SYNC_SAMPLE_HZ);
  const onsets = Array.from({ length: 5 }, () => new Float32Array(nSamples));
  for (const n of parsed.notes_by_player.main) {
    const idx = Math.round((n.time_sec + trueDelta) * SYNC_SAMPLE_HZ);
    if (idx >= 0 && idx < nSamples) onsets[n.lane][idx] = 1.0;
  }
  const tracePf = {
    playfield_id: "p1",
    n_lanes: 5,
    n_samples: nSamples,
    sample_hz: SYNC_SAMPLE_HZ,
    onsets,
    vel_times: [0, 5, 10, 15, 20],
    vel_norm_vy: [0.9, 0.9, 0.9, 0.9, 0.9],
    median_vy: 0.9,
  };
  const aligned = alignSscToTrace({
    parsedChart: parsed,
    tracePf,
    durationSec: dur,
    videoId: "syn",
    songMeta: { id: "syn", path: "syn.ssc", title: "SyncTest" },
    chartIndex: 0,
    pfSpecs: [["p1", "S15", "single"]],
    playerKeys: ["main"],
    strict: true,
  });
  assert.ok(aligned.charts && aligned.info.ok);
  assert.ok(Math.abs(aligned.info.delta_t - trueDelta) <= 0.015, `got ${aligned.info.delta_t}`);
  assert.equal(aligned.charts.p1.chart_source, "simfile");
});

test("JS simfiles: deduplicates 0-second combo-gimmick holds and simultaneous same-lane notes", () => {
  const gimmickSsc = `#TITLE:GimmickTest;
#OFFSET:0.000;
#BPMS:0.000=120.000,1.000=100000000.000,3.000=120.000;
#SCROLLS:0.000=1.000,1.000=0.000,3.000=1.000;
#NOTEDATA:;
#STEPSTYPE:pump-single;
#METER:23;
#DESCRIPTION:S23;
#NOTES:
10000
00100
00200
00300
;
`;
  const parsed = parseSscChart(gimmickSsc, 0);
  const notes = parsed.notes_by_player.main;
  assert.equal(notes.length, 2);
  assert.equal(notes[0].lane, 0);
  assert.equal(notes[0].kind, "tap");
  assert.equal(notes[1].lane, 2);
  assert.equal(notes[1].kind, "tap");
  assert.equal(notes[1].end_sec, null);
});

test("JS simfiles: skips #FAKES beat ranges and ignores extreme blink #SPEEDS spikes", () => {
  const ssc = `#TITLE:FakeSpeedTest;
#OFFSET:0.000;
#BPMS:0.000=120.000;
#FAKES:4.000=4.000;
#SCROLLS:0.000=1.000,2.000=200.000,2.500=1.000;
#SPEEDS:0.000=1.000=0.000=0,1.000=10000000000.000=0.000=0,1.500=1.000=0.000=0;
#NOTEDATA:;
#STEPSTYPE:pump-double;
#METER:20;
#DESCRIPTION:D20;
#NOTES:
1000000000
0000000000
0100000000
0000000000
,
1111111111
1111111111
1111111111
1111111111
,
0000000001
0000000000
0000000000
0000000000
;
`;
  const parsed = parseSscChart(ssc, 0);
  const notes = parsed.notes_by_player.main;
  assert.deepEqual(
    notes.map((n) => [n.lane, n.time_sec]),
    [
      [0, 0],
      [1, 1],
      [9, 4],
    ]
  );
  assert.ok(parsed.rel_scroll_segments.every(([, , r]) => r <= 1.2));
});

test("i18n: parity between web/ and docs/, lookup, interpolation, and fallback", () => {
  const webJson = fs.readFileSync(path.resolve("web/i18n/ko.json"), "utf8");
  const docsJson = fs.readFileSync(path.resolve("docs/i18n/ko.json"), "utf8");
  assert.equal(webJson, docsJson, "web/i18n/ko.json and docs/i18n/ko.json must match byte-for-byte");

  const webHelper = fs.readFileSync(path.resolve("web/js/i18n.js"), "utf8");
  const docsHelper = fs.readFileSync(path.resolve("docs/js/i18n.js"), "utf8");
  assert.equal(webHelper, docsHelper, "web/js/i18n.js and docs/js/i18n.js must match byte-for-byte");

  const webMinimap = fs.readFileSync(path.resolve("web/js/minimap.js"), "utf8");
  const docsMinimap = fs.readFileSync(path.resolve("docs/js/minimap.js"), "utf8");
  assert.equal(webMinimap, docsMinimap, "web/js/minimap.js and docs/js/minimap.js must match byte-for-byte");

  const dict = JSON.parse(webJson);

  // Before loading dict, fallback works cleanly
  setI18nDict(null);
  assert.equal(t("missing.key", { x: 42 }, "기본값 {x}"), "기본값 42");
  assert.equal(t("missing.key"), "missing.key");

  // After loading dict, dot lookup & interpolation work
  setI18nDict(dict, "ko");
  assert.equal(hasKey("meta.player_title"), true);
  assert.equal(hasKey("no.such.key"), false);
  assert.equal(t("batch.selected_count", { count: 5 }), "5곡 선택");
  assert.equal(t("tags.TWIST.short"), "T");
  assert.equal(t("batch.summary_pill", { running: 1, queued: 2, completed: 3 }), "실행 1 · 대기 2 · 완료 3");
  assert.equal(t("batch.selected_count", {}), "{count}곡 선택");

  // Reset dict so other tests keep fallback behavior
  setI18nDict(null);
});

test("i18n: all data-i18n* HTML keys and literal JS t() keys exist in ko.json", () => {
  const dict = JSON.parse(fs.readFileSync(path.resolve("web/i18n/ko.json"), "utf8"));
  setI18nDict(dict, "ko");

  const htmlFiles = ["web/index.html", "web/batch.html", "docs/index.html", "docs/youtube.html"];
  const attrRe = /data-i18n(?:-(?:html|placeholder|title|aria))?="([^"]+)"/g;
  const missing = [];
  for (const rel of htmlFiles) {
    const html = fs.readFileSync(path.resolve(rel), "utf8");
    let m;
    while ((m = attrRe.exec(html)) !== null) {
      if (!hasKey(m[1])) missing.push(`${rel}: ${m[1]}`);
    }
  }

  const jsCallRe = /\bt\(\s*["']([a-zA-Z0-9_.-]+)["']/g;
  const walkJs = (dir) => {
    const out = [];
    for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, ent.name);
      if (ent.isDirectory()) out.push(...walkJs(full));
      else if (ent.name.endsWith(".js")) out.push(full);
    }
    return out;
  };
  for (const full of [...walkJs(path.resolve("web/js")), ...walkJs(path.resolve("docs/js"))]) {
    if (full.endsWith("i18n.js")) continue;
    const src = fs.readFileSync(full, "utf8");
    let m;
    while ((m = jsCallRe.exec(src)) !== null) {
      if (!hasKey(m[1])) missing.push(`${path.relative(process.cwd(), full)}: ${m[1]}`);
    }
  }

  // Also check dynamic key families used via template strings
  for (const tag of ["TWIST", "BACK_180", "SPIN_360", "BRACKET", "DOUBLE_STEP", "HOLD_SWITCH", "UNRESOLVED"]) {
    if (!hasKey(`tags.${tag}.full`)) missing.push(`tags.${tag}.full`);
    if (!hasKey(`tags.${tag}.short`)) missing.push(`tags.${tag}.short`);
  }
  for (const st of ["queued", "running", "completed", "failed", "cancelled"]) {
    if (!hasKey(`batch.status.${st}`)) missing.push(`batch.status.${st}`);
  }
  for (const sr of ["duplicate_in_batch", "already_queued", "already_cached"]) {
    if (!hasKey(`batch.skip_reason.${sr}`)) missing.push(`batch.skip_reason.${sr}`);
  }

  setI18nDict(null);
  assert.deepEqual(missing, [], `Missing i18n keys:\n${missing.join("\n")}`);
});
