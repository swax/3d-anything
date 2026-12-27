"""Probe, decode, encode and mux video with ffmpeg.

Frames cross the pipe as RGB at a constant frame rate that starts at time zero,
so a video with a late first frame or an odd time base stays in sync with its audio.
"""

import functools
import json
import queue
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

STANDARD_RATES = [Fraction(n, d) for n, d in ((24000, 1001), (24, 1), (25, 1), (30000, 1001), (30, 1), (48, 1),
                                              (50, 1), (60000, 1001), (60, 1))]  # fmt: skip
HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}
MP4 = (".mp4", ".m4v", ".mov")


class MediaError(RuntimeError):
    pass


@dataclass(frozen=True)
class Video:
    path: Path
    width: int  # stored pixels
    height: int
    sar: Fraction  # sample aspect ratio: 1 for square pixels
    rate: Fraction
    duration: float  # of the video stream, from the start of the file
    matrix: str
    interlaced: bool
    has_audio: bool

    @property
    def square(self):
        """The (width, height) that shows the picture with square pixels, both even."""
        return max(2, round(self.width * self.sar / 2) * 2), max(2, round(self.height / 2) * 2)


def run(command):
    result = subprocess.run(
        [str(c) for c in command], capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode:
        raise MediaError(f"{command[0]} failed: {result.stderr.strip()[-2000:]}")
    return result.stdout


def snap_rate(text):
    """The nearest broadcast rate, when a container's own rate is a rounding of one."""
    rate = Fraction(text) if text and not text.endswith("/0") else Fraction(0)
    nearest = min(STANDARD_RATES, key=lambda r: abs(r - rate))
    return nearest if abs(nearest - rate) / nearest < Fraction(4, 1000) else rate


def probe(path):
    path = Path(path)
    if not path.is_file():
        raise MediaError(f"No such file: {path}")
    info = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path]))
    pictures = [s for s in info["streams"] if s["codec_type"] == "video" and not s["disposition"].get("attached_pic")]
    if not pictures:
        raise MediaError(f"No video stream in {path}")
    s = pictures[0]
    if s.get("color_transfer") in HDR_TRANSFERS:
        raise MediaError(f"{path.name} is HDR ({s['color_transfer']}). Only SDR video is supported.")
    if any(d.get("side_data_type") == "Stereo 3D" for d in s.get("side_data_list", [])):
        raise MediaError(f"{path.name} is already 3D")
    average, base = snap_rate(s.get("avg_frame_rate")), snap_rate(s.get("r_frame_rate"))
    # A few files average a hair off their real rate because a frame is missing.
    rate = average if average in STANDARD_RATES else base if base in STANDARD_RATES else average or base
    if not 1 <= rate <= 120:
        raise MediaError(
            f"Can't tell the frame rate of {path.name} ({s.get('avg_frame_rate')}, {s.get('r_frame_rate')})"
        )
    sar = s.get("sample_aspect_ratio", "1:1").replace(":", "/")
    sar = Fraction(sar) if not sar.startswith("0") else Fraction(1)
    duration = s.get("duration") or info["format"].get("duration")
    if not duration:
        raise MediaError(f"Can't tell how long {path.name} is")
    matrix = s.get("color_space", "unknown")
    if matrix in ("unknown", "reserved", "gbr"):
        matrix = "bt709" if s["height"] >= 720 else "smpte170m"
    return Video(
        path=path,
        width=s["width"],
        height=s["height"],
        # Encoders round the ratio of square pixels to things like 483:484.
        sar=Fraction(1) if abs(sar - 1) < Fraction(1, 100) else sar,
        rate=rate,
        duration=float(duration),
        matrix=matrix,
        interlaced=s.get("field_order", "progressive") in ("tt", "bb", "tb", "bt"),
        has_audio=any(x["codec_type"] == "audio" for x in info["streams"]),
    )


def _end(process):
    """End ffmpeg at once, and not only what started it.

    Chocolatey and Scoop start it through a small program of their own on Windows. Killing just that
    would leave ffmpeg running, with its file locked.
    """
    if sys.platform == "win32":
        command = ["taskkill", "/F", "/T", "/PID", str(process.pid)]
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    process.kill()


def _pipe(command, shape, kind, name):
    """Yield raw frames from ffmpeg, decoding a few ahead on another thread."""
    size, waiting, stop = int(np.prod(shape)) * np.dtype(kind).itemsize, queue.Queue(6), threading.Event()
    errors = tempfile.TemporaryFile()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, bufsize=size)

    def pump():
        while not stop.is_set():
            data = process.stdout.read(size)
            waiting.put(data if len(data) == size else None)
            if len(data) < size:
                return

    thread = threading.Thread(target=pump, daemon=True)
    thread.start()
    finished = False
    try:
        while (data := waiting.get()) is not None:
            yield np.frombuffer(data, kind).reshape(shape)
        finished = True
    finally:
        stop.set()
        if not finished:
            _end(process)
            # Let a blocked put through. When Python is shutting down, its threads are frozen for good.
            while thread.is_alive() and not sys.is_finalizing():
                try:
                    waiting.get(timeout=0.05)
                except queue.Empty:
                    pass
        if sys.is_finalizing():
            return
        thread.join()
        process.stdout.close()
        code = process.wait()
        errors.seek(0)
        message = errors.read().decode(errors="replace")[-2000:]
        errors.close()
    if code:
        raise MediaError(f"Could not decode {name}: {message}")


def read_frames(video, *, size=None, first=0, frames=None, deep=False):
    """Yield RGB frames of shape (height, width, 3), `size` being (width, height).

    They are uint8, or uint16 when `deep` keeps the precision of a 10-bit source. The rate is
    made even before anything is skipped, so frame `first` is the same frame in every pass.
    """
    width, height = size or video.square
    pixels = "rgb48le" if deep else "rgb24"
    filters = ["bwdif=mode=send_frame"] if video.interlaced else []
    filters += [f"fps={video.rate}:start_time=0"] + ([f"trim=start_frame={first}"] if first else [])
    shrinking = width * height < video.width * video.height
    flags = "area" if shrinking else "bicubic+accurate_rnd+full_chroma_int"
    filters += [f"scale={width}:{height}:flags={flags}:in_color_matrix={video.matrix}", f"format={pixels}"]
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(video.path), "-map", "0:v:0", "-vf", ",".join(filters)]
    command += ["-fps_mode", "passthrough"]
    command += ["-frames:v", str(frames)] if frames is not None else []
    command += ["-f", "rawvideo", "-pix_fmt", pixels, "-"]
    yield from _pipe(command, (height, width, 3), np.dtype("<u2") if deep else np.uint8, video.path.name)


def read_gray(path, size, *, first=0, frames=None):
    """Yield the 16-bit frames of a depth file."""
    width, height = size
    select = f"trim=start_frame={first}" + (f":end_frame={first + frames}" if frames is not None else "")
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vf", select, "-fps_mode", "passthrough",
               "-f", "rawvideo", "-pix_fmt", "gray16le", "-"]  # fmt: skip
    yield from _pipe(command, (height, width), np.dtype("<u2"), Path(path).name)


class Encoder:
    """Feed raw frames to ffmpeg from another thread."""

    def __init__(self, path, options, shape):
        self.path, self.shape, self.frames = Path(path), shape, 0
        self.errors = tempfile.TemporaryFile()
        command = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", *options, str(path)]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=self.errors)
        self.waiting, self.broken = queue.Queue(6), False
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()

    def _pump(self):
        while (frame := self.waiting.get()) is not None:
            if self.broken:
                continue  # keep emptying the queue, so nobody waits on it
            try:
                self.process.stdin.write(frame)
            except OSError:
                self.broken = True

    def write(self, frame):
        if frame.shape != self.shape or frame.dtype != np.uint16:
            raise ValueError(f"Expected {self.shape} uint16, got {frame.shape} {frame.dtype}")
        if self.broken:
            raise MediaError(f"The encoder stopped: {self._tail()}")
        self.waiting.put(np.ascontiguousarray(frame).data)
        self.frames += 1

    def _tail(self):
        self.process.wait()
        self.errors.seek(0)
        return self.errors.read().decode(errors="replace")[-2000:]

    def close(self):
        self.waiting.put(None)
        self.thread.join()
        try:
            self.process.stdin.close()
        except OSError:
            self.broken = True
        if self.process.wait() or self.broken:
            raise MediaError(f"The encoder failed: {self._tail()}")
        self.errors.close()

    def abort(self):
        _end(self.process)
        self.waiting.put(None)
        self.thread.join()
        self.process.wait()
        self.errors.close()


@functools.cache
def gpu_encoder():
    """Whether ffmpeg can encode on the GPU. Rented machines often don't pass that part of the card on."""
    test = ["-f", "lavfi", "-i", "color=size=320x180:rate=25:duration=0.2", "-pix_fmt", "p010le"]
    command = ["ffmpeg", "-v", "error", "-nostdin", *test, "-c:v", "hevc_nvenc", "-f", "null", "-"]
    works = not subprocess.run(command, capture_output=True).returncode
    if not works:
        print("  No GPU encoder here: encoding on the processor instead", flush=True)
    return works


def encoder_options(quality):
    if gpu_encoder():
        # Left alone, it stays below the 25 Mbit/s of the format's basic tier at 4320x1620, whatever the quality.
        # That is too little for a wide shot full of detail. The next tier allows 100, which most shots don't need.
        return ["-c:v", "hevc_nvenc", "-profile:v", "main10", "-preset", "p5", "-tune", "hq",
                "-rc", "vbr", "-cq", str(quality), "-b:v", "0", "-maxrate", "100M", "-bufsize", "200M",
                "-spatial-aq", "1", "-temporal-aq", "1"]  # fmt: skip
    # In shots full of detail, x265 needs a number 4 lower to come as close to the original. Slower presets
    # keep the GPU waiting for the processor.
    return ["-pix_fmt", "yuv420p10le", "-c:v", "libx265", "-preset", "superfast", "-crf", str(max(0, quality - 4)),
            "-x265-params", "log-level=error"]  # fmt: skip


def video_writer(path, size, rate, *, quality=20, stereo=None):
    """Encode P010 frames of shape (height * 3 / 2, width) to 10-bit HEVC."""
    width, height = size
    options = [
        "-pix_fmt", "p010le", "-s", f"{width}x{height}", "-r", str(rate),
        "-colorspace", "bt709", "-color_range", "tv", "-i", "-",
        *encoder_options(quality),
        "-g", str(round(rate * 2)), "-bf", "3", "-tag:v", "hvc1",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
    ]  # fmt: skip
    options += ["-metadata:s:v:0", f"stereo_mode={stereo}"] if stereo else []
    return Encoder(path, options, (height * 3 // 2, width))


def gray_writer(path, size, rate):
    """Store 16-bit depth frames without loss."""
    width, height = size
    options = ["-pix_fmt", "gray16le", "-s", f"{width}x{height}", "-r", str(rate), "-i", "-",
               "-c:v", "ffv1", "-level", "3", "-slices", "12", "-g", "1"]  # fmt: skip
    return Encoder(path, options, (height, width))


def count_frames(path):
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
               "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path])  # fmt: skip
    return int(out.strip().rstrip(",") or 0)


def join(parts, rate, listing, output, source, *, title, comment, stereo=None, start=0.0, length=None):
    """Join encoded parts without re-encoding and add the source's audio and, in MKV, its subtitles.

    `parts` are pairs of a path and its number of frames.
    """
    lines, at = [], 0
    for path, frames in parts:
        name = str(Path(path).resolve()).replace("\\", "/").replace("'", "'\\''")
        # A file's own length is rounded, and over many parts that would add up to a visible delay.
        start_us, at = round(at / rate * 1000000), at + frames
        lines += [f"file '{name}'", f"duration {round(at / rate * 1000000) - start_us}us"]
    Path(listing).write_text("\n".join(lines) + "\n", encoding="utf-8")
    command = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", listing]
    trimmed = bool(start or length)
    command += ["-ss", f"{start:.6f}"] if start else []
    command += ["-t", f"{length:.6f}"] if length else []
    command += ["-i", source, "-map", "0:v:0", "-map", "1:a?", "-c", "copy"]
    if Path(output).suffix.lower() in MP4:
        # "unofficial" lets the muxer write the box that marks the video as stereoscopic.
        command += ["-tag:v", "hvc1", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", "-strict", "unofficial"]
    elif trimmed:
        # A copied stream can only start at a packet the container can seek to, seconds early.
        command += ["-c:a", "libopus", "-b:a", "192k"]
    else:
        command += ["-map", "1:s?"]
    command += ["-map_metadata", "1", "-map_chapters", "-1" if trimmed else "1"]
    command += ["-metadata:s:v:0", f"stereo_mode={stereo}"] if stereo else []
    command += ["-metadata", f"title={title}", "-metadata", f"comment={comment}", output]
    run(command)


def start_of(path, kind):
    """When a stream's first packet plays, in seconds. `kind` is v or a."""
    out = run(["ffprobe", "-v", "error", "-select_streams", f"{kind}:0", "-read_intervals", "%+#8",
               "-show_entries", "packet=pts_time", "-of", "csv=p=0", path])  # fmt: skip
    times = [float(t.strip(",")) for t in out.split() if t.strip(",") not in ("", "N/A")]
    return min(times, default=0.0)
