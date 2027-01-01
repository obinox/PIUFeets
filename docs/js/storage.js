// Local Folder Storage (File System Access API)
// - Chart JSONs (meta.json / layout.json / chart_*.json or <stem>.piufeets.json) are written directly
//   into the user's linked local folder — never stored in IndexedDB.
// - IndexedDB is used ONLY to remember the last linked FileSystemDirectoryHandle across reloads.
// - Video files are read directly via FileSystemFileHandle without copying or uploading (0 extra disk space).

const IDB_NAME = "piufeets_fs_handle_v1";
const IDB_STORE = "handles";
const IDB_KEY = "root_dir";
const VIDEO_EXT_RE = /\.(mp4|webm|m4v|mov|mkv)$/i;
const YT_ID_RE = /^[A-Za-z0-9_-]{11}$/;
const PREFIX_TAG_RE = /^\s*\[[^\]]+\]\s*/;
const DIFF_TAG_RE = /\b([SD])(\d{1,2})\b/i;

function compareVideoTitles(aTitle, bTitle) {
  const parse = (t) => {
    const stripped = (t || "").replace(PREFIX_TAG_RE, "").trim();
    const m = DIFF_TAG_RE.exec(stripped);
    if (m) {
      return {
        base: stripped.slice(0, m.index).trim(),
        modeRank: m[1].toUpperCase() === "S" ? 0 : 1,
        level: Number(m[2]),
      };
    }
    return { base: stripped, modeRank: 2, level: 999 };
  };
  const pa = parse(aTitle);
  const pb = parse(bTitle);
  const baseCmp = pa.base.localeCompare(pb.base, "ko", { numeric: true, sensitivity: "base" });
  if (baseCmp !== 0) return baseCmp;
  if (pa.modeRank !== pb.modeRank) return pa.modeRank - pb.modeRank;
  if (pa.level !== pb.level) return pa.level - pb.level;
  return (aTitle || "").localeCompare(bTitle || "", "ko", { numeric: true, sensitivity: "base" });
}

export function supportsDirectoryPicker() {
  return typeof window !== "undefined" && typeof window.showDirectoryPicker === "function";
}

function openHandleDb() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      resolve(null);
      return;
    }
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function saveDirHandle(dirHandle) {
  try {
    const db = await openHandleDb();
    if (!db) return;
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).put(dirHandle, IDB_KEY);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    db.close();
  } catch {
    // Ignore IDB errors (e.g. private browsing)
  }
}

export async function loadSavedDirHandle() {
  try {
    const db = await openHandleDb();
    if (!db) return null;
    const handle = await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readonly");
      const req = tx.objectStore(IDB_STORE).get(IDB_KEY);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
    db.close();
    return handle;
  } catch {
    return null;
  }
}

export async function queryFolderPermission(dirHandle, writable = true) {
  if (!dirHandle || typeof dirHandle.queryPermission !== "function") return "denied";
  const opts = { mode: writable ? "readwrite" : "read" };
  try {
    return await dirHandle.queryPermission(opts);
  } catch {
    return "denied";
  }
}

export async function requestFolderPermission(dirHandle, writable = true) {
  if (!dirHandle || typeof dirHandle.requestPermission !== "function") return false;
  const opts = { mode: writable ? "readwrite" : "read" };
  try {
    const st = await dirHandle.requestPermission(opts);
    return st === "granted";
  } catch {
    if (writable) {
      try {
        const ro = await dirHandle.requestPermission({ mode: "read" });
        return ro === "granted";
      } catch {
        return false;
      }
    }
    return false;
  }
}

export async function pickLocalFolder() {
  let handle;
  let writable = true;
  try {
    handle = await window.showDirectoryPicker({ mode: "readwrite" });
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    handle = await window.showDirectoryPicker({ mode: "read" });
    writable = false;
  }
  await saveDirHandle(handle);
  return { handle, writable };
}

async function readJsonFromHandle(fileHandle) {
  const file = await fileHandle.getFile();
  const text = await file.text();
  return JSON.parse(text);
}

async function writeJsonToDir(dirHandle, fileName, data) {
  const fh = await dirHandle.getFileHandle(fileName, { create: true });
  const writable = await fh.createWritable();
  await writable.write(JSON.stringify(data, null, 2));
  await writable.close();
}

function stripExt(name) {
  const idx = name.lastIndexOf(".");
  return idx > 0 ? name.slice(0, idx) : name;
}

/**
 * Scan a linked FileSystemDirectoryHandle for:
 *  1) Python data/cache-style subfolders ({id}/video.mp4 + meta.json + layout.json + chart_*.json)
 *     Also supports JSON-only YouTube subfolders (no video.mp4, played via YouTube IFrame!)
 *  2) Flat video files directly inside the folder (<stem>.mp4 + optional <stem>.piufeets.json)
 */
export async function scanLocalFolder(dirHandle, { localOnly = false } = {}) {
  const entries = [];
  const rootFiles = new Map();
  const subDirs = [];

  for await (const [name, handle] of dirHandle.entries()) {
    if (handle.kind === "file") {
      rootFiles.set(name, handle);
    } else if (handle.kind === "directory" && !name.startsWith(".")) {
      subDirs.push([name, handle]);
    }
  }

  // 1) Subfolder entries (Python cache compatible + saved YouTube JSONs)
  for (const [dirName, subHandle] of subDirs) {
    let metaHandle = null;
    let layoutHandle = null;
    let videoHandle = null;
    const chartHandles = [];

    for await (const [fname, fhandle] of subHandle.entries()) {
      if (fhandle.kind !== "file") continue;
      if (fname === "meta.json") metaHandle = fhandle;
      else if (fname === "layout.json") layoutHandle = fhandle;
      else if (fname.startsWith("chart_") && fname.endsWith(".json")) {
        chartHandles.push([fname, fhandle]);
      } else if (VIDEO_EXT_RE.test(fname)) {
        if (!videoHandle || fname.toLowerCase() === "video.mp4") {
          videoHandle = fhandle;
        }
      }
    }

    const hasChart = Boolean(layoutHandle && chartHandles.length > 0);
    if (!videoHandle && (localOnly || !hasChart)) continue;

    let meta = null;
    if (metaHandle) {
      try {
        meta = await readJsonFromHandle(metaHandle);
      } catch {
        meta = null;
      }
    }

    const videoId = meta?.video_id || dirName;
    const isYoutubeBacked = !videoHandle && (YT_ID_RE.test(videoId) || Boolean(meta?.source_url));
    if (!videoHandle && !isYoutubeBacked) continue;

    entries.push({
      key: `dir:${dirName}`,
      kind: "dir",
      dirName,
      dirHandle: subHandle,
      videoHandle,
      metaHandle,
      layoutHandle,
      chartHandles,
      videoId,
      title: meta?.title || dirName,
      hasChart,
      sourceType: videoHandle ? "local" : "youtube",
    });
  }

  // 2) Flat video files directly inside root folder
  for (const [fileName, fileHandle] of rootFiles.entries()) {
    if (!VIDEO_EXT_RE.test(fileName)) continue;
    const stem = stripExt(fileName);
    const jsonFileName = `${stem}.piufeets.json`;
    const jsonHandle = rootFiles.get(jsonFileName) || null;
    let title = stem;
    if (jsonHandle) {
      try {
        const parsed = await readJsonFromHandle(jsonHandle);
        if (parsed?.meta?.title) title = parsed.meta.title;
      } catch {
        // ignore
      }
    }
    entries.push({
      key: `flat:${fileName}`,
      kind: "flat",
      fileName,
      stem,
      videoHandle: fileHandle,
      jsonFileName,
      jsonHandle,
      videoId: stem,
      title,
      hasChart: Boolean(jsonHandle),
      sourceType: "local",
    });
  }

  entries.sort((a, b) => {
    if (a.hasChart !== b.hasChart) return a.hasChart ? -1 : 1;
    return compareVideoTitles(a.title, b.title);
  });
  return entries;
}

/**
 * Fallback read-only scanner for browsers without showDirectoryPicker (uses <input webkitdirectory>).
 */
export async function scanFileListFallback(fileList, { localOnly = false } = {}) {
  const byDir = new Map();
  const rootFiles = new Map();

  for (const file of Array.from(fileList || [])) {
    const rel = file.webkitRelativePath || file.name;
    const parts = rel.split("/").filter(Boolean);
    if (parts.length <= 2) {
      const fname = parts[parts.length - 1];
      rootFiles.set(fname, file);
    } else if (parts.length === 3) {
      const sub = parts[1];
      const fname = parts[2];
      if (!byDir.has(sub)) byDir.set(sub, new Map());
      byDir.get(sub).set(fname, file);
    }
  }

  const entries = [];
  for (const [dirName, fmap] of byDir.entries()) {
    const metaFile = fmap.get("meta.json") || null;
    const layoutFile = fmap.get("layout.json") || null;
    const chartFiles = [];
    let videoFile = null;
    for (const [fname, f] of fmap.entries()) {
      if (fname.startsWith("chart_") && fname.endsWith(".json")) chartFiles.push([fname, f]);
      else if (VIDEO_EXT_RE.test(fname) && (!videoFile || fname.toLowerCase() === "video.mp4")) {
        videoFile = f;
      }
    }
    const hasChart = Boolean(layoutFile && chartFiles.length > 0);
    if (!videoFile && (localOnly || !hasChart)) continue;
    let meta = null;
    if (metaFile) {
      try {
        meta = JSON.parse(await metaFile.text());
      } catch {
        meta = null;
      }
    }
    const videoId = meta?.video_id || dirName;
    entries.push({
      key: `dir:${dirName}`,
      kind: "dir_ro",
      dirName,
      videoFile,
      metaFile,
      layoutFile,
      chartFiles,
      videoId,
      title: meta?.title || dirName,
      hasChart,
      sourceType: videoFile ? "local" : "youtube",
    });
  }

  for (const [fileName, file] of rootFiles.entries()) {
    if (!VIDEO_EXT_RE.test(fileName)) continue;
    const stem = stripExt(fileName);
    const jsonFile = rootFiles.get(`${stem}.piufeets.json`) || null;
    entries.push({
      key: `flat:${fileName}`,
      kind: "flat_ro",
      fileName,
      stem,
      videoFile: file,
      jsonFile,
      videoId: stem,
      title: stem,
      hasChart: Boolean(jsonFile),
      sourceType: "local",
    });
  }

  entries.sort((a, b) => {
    if (a.hasChart !== b.hasChart) return a.hasChart ? -1 : 1;
    return compareVideoTitles(a.title, b.title);
  });
  return entries;
}

/**
 * Load video File (zero-copy) + saved chart JSONs for a catalog entry.
 */
export async function loadFolderEntry(entry) {
  let videoFile = null;
  let meta = null;
  let layout = null;
  let charts = null;

  if (entry.kind === "dir") {
    if (entry.videoHandle) videoFile = await entry.videoHandle.getFile();
    if (entry.metaHandle) {
      try {
        meta = await readJsonFromHandle(entry.metaHandle);
      } catch {
        meta = null;
      }
    }
    if (entry.layoutHandle && entry.chartHandles.length > 0) {
      layout = await readJsonFromHandle(entry.layoutHandle);
      charts = {};
      for (const [, chHandle] of entry.chartHandles) {
        const ch = await readJsonFromHandle(chHandle);
        if (ch && ch.playfield_id) charts[ch.playfield_id] = ch;
      }
    }
  } else if (entry.kind === "flat") {
    videoFile = await entry.videoHandle.getFile();
    if (entry.jsonHandle) {
      const bundle = await readJsonFromHandle(entry.jsonHandle);
      meta = bundle.meta || null;
      layout = bundle.layout || null;
      charts = bundle.charts || null;
    }
  } else if (entry.kind === "dir_ro") {
    videoFile = entry.videoFile || null;
    if (entry.metaFile) {
      try {
        meta = JSON.parse(await entry.metaFile.text());
      } catch {
        meta = null;
      }
    }
    if (entry.layoutFile && entry.chartFiles.length > 0) {
      layout = JSON.parse(await entry.layoutFile.text());
      charts = {};
      for (const [, chFile] of entry.chartFiles) {
        const ch = JSON.parse(await chFile.text());
        if (ch && ch.playfield_id) charts[ch.playfield_id] = ch;
      }
    }
  } else if (entry.kind === "flat_ro") {
    videoFile = entry.videoFile;
    if (entry.jsonFile) {
      const bundle = JSON.parse(await entry.jsonFile.text());
      meta = bundle.meta || null;
      layout = bundle.layout || null;
      charts = bundle.charts || null;
    }
  }

  return { videoFile, meta, layout, charts };
}

/**
 * Persist chart JSON files directly into the linked local folder.
 * - For Python-style subfolder entries or YouTube videos: writes {dirName}/meta.json, layout.json, chart_{pf_id}.json
 * - For flat MP4 entries: writes <stem>.piufeets.json alongside the video file
 */
export async function saveBundleToLocalFolder(rootDirHandle, entry, { meta, layout, charts }) {
  if (!rootDirHandle || !layout || !charts) return false;
  const granted = await requestFolderPermission(rootDirHandle, true);
  if (!granted) return false;

  if (entry && entry.kind === "flat") {
    await writeJsonToDir(rootDirHandle, entry.jsonFileName, {
      meta: meta || { video_id: entry.videoId, title: entry.title, source_type: "local" },
      layout,
      charts,
    });
    return true;
  }

  const subName = entry?.dirName || meta?.video_id || "chart";
  const subDir = await rootDirHandle.getDirectoryHandle(subName, { create: true });

  // Clean up stale chart_*.json if playfield layout changed during calibration
  const desiredCharts = new Set(Object.keys(charts).map((pfId) => `chart_${pfId}.json`));
  for await (const [fname, fhandle] of subDir.entries()) {
    if (
      fhandle.kind === "file" &&
      fname.startsWith("chart_") &&
      fname.endsWith(".json") &&
      !desiredCharts.has(fname)
    ) {
      try {
        await subDir.removeEntry(fname);
      } catch {
        // ignore
      }
    }
  }

  if (meta) {
    await writeJsonToDir(subDir, "meta.json", meta);
  }
  await writeJsonToDir(subDir, "layout.json", layout);
  for (const [pfId, chart] of Object.entries(charts)) {
    await writeJsonToDir(subDir, `chart_${pfId}.json`, chart);
  }
  return true;
}
