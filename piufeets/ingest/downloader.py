from __future__ import annotations

import hashlib
import re
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

import cv2

from piufeets.models import VideoMeta
from piufeets.storage import CacheStorage

ProgressCallback = Callable[[float, str], None]

_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_DIFF_RE = re.compile(r"(?<![A-Za-z0-9])([SDsd])(?:[Pp])?(\d{1,2})(?![A-Za-z0-9])")
_COOP_RE = re.compile(r"(?<![A-Za-z0-9])CO[\s-]?OP\s*[xX×]?\s*([23])(?![A-Za-z0-9])", re.IGNORECASE)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


class DownloadCancelledError(Exception):
    """Raised when a YouTube download is cancelled cooperatively."""


def extract_youtube_id(url: str) -> str:
    """Extract canonical 11-character YouTube video ID from a URL or raw ID."""
    text = url.strip()
    if _YT_ID_RE.match(text):
        return text

    parsed = urlparse(text)
    host = parsed.netloc.lower().removeprefix("www.").removeprefix("m.")
    if host == "youtu.be":
        vid = parsed.path.strip("/").split("/")[0]
        if _YT_ID_RE.match(vid):
            return vid
    elif host in {"youtube.com", "music.youtube.com", "youtube-nocookie.com"}:
        if parsed.path == "/watch":
            qs = parse_qs(parsed.query)
            v_list = qs.get("v")
            if v_list and _YT_ID_RE.match(v_list[0]):
                return v_list[0]
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live", "v"}:
            if _YT_ID_RE.match(parts[1]):
                return parts[1]

    raise ValueError(f"유효한 유튜브 영상 URL이 아닙니다: {url}")


def parse_difficulty_hints(title: str) -> list[str]:
    """Parse Pump It Up difficulty tags such as S16, S19, D22, COOP2, COOP3 from a video title."""
    hints: list[str] = []
    text = title or ""
    for match in _COOP_RE.finditer(text):
        tag = f"COOP{match.group(1)}"
        if tag not in hints:
            hints.append(tag)
    for match in _DIFF_RE.finditer(text):
        prefix = match.group(1).upper()
        level = int(match.group(2))
        if 1 <= level <= 30:
            tag = f"{prefix}{level}"
            if tag not in hints:
                hints.append(tag)
    return hints


def probe_video_properties(video_path: Path) -> tuple[int, int, float, float]:
    """Return (width, height, fps, duration_sec) using OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"영상 파일을 열 수 없습니다: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        if fps <= 1.0 or fps > 240.0:
            fps = 60.0
        duration = frame_count / fps if frame_count > 0 else 0.0
        return width, height, fps, duration
    finally:
        cap.release()


def expand_youtube_playlist(url: str) -> tuple[str, list[dict]]:
    """Expand a YouTube playlist (or single video) URL into (title, items) without downloading."""
    target = (url or "").strip()
    if not target:
        raise ValueError("유효한 유튜브 URL 또는 재생목록 URL을 입력해 주세요.")

    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp가 설치되어 있지 않습니다. `pip install yt-dlp`를 실행해 주세요.") from exc

    opts = {
        "extract_flat": "in_playlist",
        "skip_download": True,
        "quiet": True,
        "no_warnings": True,
        "noplaylist": False,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(target, download=False)
    except Exception as exc:
        detail = _ANSI_RE.sub("", str(exc)).strip()
        raise RuntimeError(f"유튜브 재생목록 정보를 가져올 수 없습니다. (상세: {detail})") from exc

    if not info:
        raise RuntimeError("유튜브 재생목록 정보를 찾을 수 없습니다.")

    playlist_title = str(info.get("title") or target)
    raw_entries = info.get("entries")
    candidates = list(raw_entries) if raw_entries is not None else [info]

    seen: set[str] = set()
    items: list[dict] = []
    for entry in candidates:
        if not isinstance(entry, dict):
            continue
        vid = str(entry.get("id") or "").strip()
        if not _YT_ID_RE.match(vid):
            entry_url = str(entry.get("url") or "")
            try:
                vid = extract_youtube_id(entry_url)
            except ValueError:
                continue
        if vid in seen:
            continue
        seen.add(vid)
        items.append(
            {
                "video_id": vid,
                "url": f"https://www.youtube.com/watch?v={vid}",
                "title": str(entry.get("title") or vid),
                "duration_sec": float(entry.get("duration") or 0.0),
            }
        )

    if not items:
        raise RuntimeError("재생목록에서 유효한 유튜브 영상을 찾지 못했습니다.")
    return playlist_title, items


def download_youtube_video(
    url: str,
    storage: CacheStorage,
    progress_cb: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> VideoMeta:
    """Download a YouTube video (preferring 60fps H.264 MP4 up to 1080p) into local cache."""
    if cancel_event and cancel_event.is_set():
        raise DownloadCancelledError("작업이 취소되었습니다.")
    video_id = extract_youtube_id(url)
    target_mp4 = storage.video_path(video_id)

    if storage.has_video(video_id):
        existing = storage.load_meta(video_id)
        if existing is not None:
            if progress_cb:
                progress_cb(1.0, "캐시된 영상을 사용합니다.")
            return existing

    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp가 설치되어 있지 않습니다. `pip install yt-dlp`를 실행해 주세요.") from exc

    def _hook(d: dict) -> None:
        if cancel_event and cancel_event.is_set():
            raise DownloadCancelledError("작업이 취소되었습니다.")
        if not progress_cb:
            return
        status = d.get("status")
        if status == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            downloaded = d.get("downloaded_bytes") or 0
            frac = min(0.95, downloaded / total) if total > 0 else 0.1
            progress_cb(frac, f"유튜브 영상 다운로드 중... ({int(frac * 100)}%)")
        elif status == "finished":
            progress_cb(0.98, "영상 스트림 정리 중...")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        try:
            import imageio_ffmpeg

            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_bin = None

    js_runtimes: dict[str, dict[str, str]] = {}
    for rt in ("deno", "node"):
        rt_bin = shutil.which(rt)
        if rt_bin:
            js_runtimes[rt] = {"path": rt_bin}

    out_tmpl = str(storage.video_dir(video_id) / "video.%(ext)s")
    base_opts: dict = {
        "format": (
            "bestvideo[ext=mp4][vcodec^=avc1][height<=1080][fps>=50]+bestaudio[ext=m4a]/"
            "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/"
            "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best"
        ),
        "merge_output_format": "mp4",
        "outtmpl": out_tmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "retries": 5,
        "fragment_retries": 5,
        "continuedl": True,
        "progress_hooks": [_hook],
    }
    if ffmpeg_bin:
        base_opts["ffmpeg_location"] = ffmpeg_bin
    if js_runtimes:
        base_opts["js_runtimes"] = js_runtimes
        base_opts["remote_components"] = ["ejs:github"]

    # Try default client with EJS solver first, then modern fallback player clients
    client_attempts: list[dict | None] = [
        None,
        {"youtube": {"player_client": ["web", "mweb"]}},
        {"youtube": {"player_client": ["ios", "web"]}},
    ]
    info = None
    last_exc: Exception | None = None
    for extra_args in client_attempts:
        if cancel_event and cancel_event.is_set():
            raise DownloadCancelledError("작업이 취소되었습니다.")
        ydl_opts = dict(base_opts)
        if extra_args is not None:
            ydl_opts["extractor_args"] = extra_args
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
            break
        except DownloadCancelledError:
            for part in storage.video_dir(video_id).glob("*.part"):
                part.unlink(missing_ok=True)
            raise
        except Exception as exc:
            last_exc = exc
            # Remove partial fragments before trying alternate client
            for part in storage.video_dir(video_id).glob("*.part"):
                part.unlink(missing_ok=True)
            continue

    if info is None:
        detail = _ANSI_RE.sub("", str(last_exc)).strip()
        raise RuntimeError(
            f"유튜브 영상을 다운로드할 수 없습니다. URL 공개 여부나 네트워크 상태를 확인하거나 "
            f"로컬 MP4 업로드를 사용해 주세요. (상세: {detail})"
        ) from last_exc

    if not target_mp4.exists():
        # Fallback if yt-dlp saved another extension
        candidates = [
            p
            for p in storage.video_dir(video_id).glob("video.*")
            if p.suffix.lower() in {".mp4", ".mkv", ".webm"}
        ]
        if not candidates:
            raise RuntimeError("다운로드된 영상 파일을 찾을 수 없습니다.")
        candidates[0].rename(target_mp4)

    width, height, fps, duration = probe_video_properties(target_mp4)
    title = str(info.get("title") or video_id)
    channel = info.get("channel") or info.get("uploader")
    meta = VideoMeta(
        video_id=video_id,
        title=title,
        source_url=f"https://www.youtube.com/watch?v={video_id}",
        source_type="youtube",
        channel=str(channel) if channel else None,
        duration_sec=round(duration or float(info.get("duration") or 0.0), 3),
        fps=round(fps, 3),
        width=width,
        height=height,
        difficulty_hints=parse_difficulty_hints(title),
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    storage.save_meta(meta)
    if progress_cb:
        progress_cb(1.0, "다운로드 완료")
    return meta


def import_local_video(
    src_bytes: bytes,
    filename: str,
    storage: CacheStorage,
) -> VideoMeta:
    """Save an uploaded local MP4 file into the cache directory and probe metadata."""
    if not src_bytes:
        raise ValueError("비어 있는 영상 파일입니다.")
    digest = hashlib.sha1(src_bytes).hexdigest()[:10]
    video_id = f"local_{digest}"
    target = storage.video_path(video_id)
    if not target.exists():
        target.write_bytes(src_bytes)

    width, height, fps, duration = probe_video_properties(target)
    stem = Path(filename or video_id).stem
    meta = VideoMeta(
        video_id=video_id,
        title=stem,
        source_url=None,
        source_type="local",
        channel=None,
        duration_sec=round(duration, 3),
        fps=round(fps, 3),
        width=width,
        height=height,
        difficulty_hints=parse_difficulty_hints(stem),
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    storage.save_meta(meta)
    return meta
