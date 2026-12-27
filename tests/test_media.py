import tempfile
import shutil
import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np
from support import make_video, needs_ffmpeg

from stereo import media


class Rates(unittest.TestCase):
    def test_rounded_rates_snap_to_the_broadcast_rate(self):
        self.assertEqual(media.snap_rate("2997/100"), Fraction(30000, 1001))
        self.assertEqual(media.snap_rate("2997/125"), Fraction(24000, 1001))
        self.assertEqual(media.snap_rate("25/1"), 25)

    def test_other_rates_stay(self):
        self.assertEqual(media.snap_rate("15/1"), 15)


@needs_ffmpeg
class Files(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name)

    def test_without_a_gpu_encoder_the_processor_does_it(self):
        frames, path = np.full((270, 320), 512 << 6, np.uint16), self.path / "part.mkv"
        with mock.patch.object(media, "gpu_encoder", return_value=False):
            writer = media.video_writer(path, (320, 180), Fraction(25))
            for _ in range(30):
                writer.write(frames)
            writer.close()
        self.assertEqual(media.count_frames(path), 30)
        video = media.probe(path)
        self.assertEqual((video.width, video.height, video.matrix), (320, 180, "bt709"))
        entries = "stream=codec_name,pix_fmt,color_range"
        said = media.run(["ffprobe", "-v", "error", "-show_entries", entries, "-of", "csv=p=0", path])
        self.assertEqual(said.strip(), "hevc,yuv420p10le,tv")

    @unittest.skipUnless(shutil.which("ffmpeg") and media.gpu_encoder(), "needs a GPU encoder")
    def test_quality_counts_in_pictures_full_of_detail(self):
        """The GPU encoder has a limit of its own, which used to make every quality look the same there."""
        noise = np.random.default_rng(0).normal(500, 80, (30, 540, 640)).clip(64, 940).astype(np.uint16) << 6
        sizes = []
        for quality in (20, 26):
            path = self.path / f"{quality}.mkv"
            writer = media.video_writer(path, (640, 360), Fraction(30), quality=quality)
            for frame in noise:
                writer.write(frame)
            writer.close()
            sizes.append(path.stat().st_size)
        self.assertGreater(sizes[0], 1.25 * sizes[1])

    def test_probe_and_decode(self):
        video = media.probe(make_video(self.path / "a.mkv", rate="30000/1001"))
        self.assertEqual((video.width, video.height, video.rate), (320, 180, Fraction(30000, 1001)))
        self.assertTrue(video.has_audio)
        frames = list(media.read_frames(video, size=(64, 36)))
        self.assertEqual((len(frames), frames[0].shape), (60, (36, 64, 3)))
        self.assertEqual(len(list(media.read_frames(video, frames=7))), 7)

    def test_anamorphic_video_keeps_its_shape(self):
        video = media.probe(make_video(self.path / "a.mkv", size="720x480", filters="setsar=8/9"))
        self.assertEqual(video.square, (640, 480))
        self.assertEqual(next(media.read_frames(video, frames=1)).shape, (480, 640, 3))

    def test_deep_frames_keep_more_than_8_bits(self):
        video = media.probe(make_video(self.path / "a.mkv"))
        self.assertEqual(next(media.read_frames(video, frames=1, deep=True)).dtype, np.uint16)

    def test_depth_survives_exactly(self):
        rng = np.random.default_rng(0)
        stored = [rng.integers(0, 65536, (18, 32), np.uint16) for _ in range(12)]
        writer = media.gray_writer(self.path / "d.mkv", (32, 18), Fraction(30000, 1001))
        for frame in stored:
            writer.write(frame)
        writer.close()
        back = list(media.read_gray(self.path / "d.mkv", (32, 18), first=5, frames=4))
        self.assertEqual(len(back), 4)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(back, stored[5:9])))

    def test_a_failed_encoder_is_reported(self):
        writer = media.gray_writer(self.path / "no such folder" / "d.mkv", (32, 18), 25)
        with self.assertRaises(media.MediaError):
            for _ in range(200):
                writer.write(np.zeros((18, 32), np.uint16))
            writer.close()

    def test_full_views_are_labeled_as_3d(self):
        source = make_video(self.path / "a.mkv")
        plain = make_video(self.path / "plain.mkv", audio=False, codec="libx265")
        part = self.path / "part.mkv"  # labeled as video_writer does: MP4 takes its label from here
        media.run(
            ["ffmpeg", "-v", "error", "-i", plain, "-c", "copy", "-metadata:s:v:0", "stereo_mode=left_right", part]
        )
        for suffix in (".mkv", ".mp4"):
            output = self.path / f"out{suffix}"
            media.join([(part, media.count_frames(part))], 25, self.path / "list.txt", output, source,
                       title="t", comment="c", stereo="left_right")  # fmt: skip
            with self.assertRaisesRegex(media.MediaError, "already 3D"):
                media.probe(output)

    def test_a_crash_while_reading_still_ends_the_program(self):
        source = make_video(self.path / "a.mkv", seconds=4)
        code = f"""
import sys
sys.path[:0] = {[str(p) for p in sys.path if p]!r}
from stereo import media
reader = media.read_frames(media.probe({str(source)!r}))
next(reader)
raise RuntimeError("on purpose")
"""
        ended = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(ended.returncode, 1)
        self.assertIn("on purpose", ended.stderr)

    def test_leaving_early_frees_the_files(self):
        """Also where Chocolatey or Scoop start ffmpeg, through a small program of their own."""
        start = subprocess.Popen
        stand_in = [sys.executable, "-c", "import subprocess, sys; sys.exit(subprocess.run(sys.argv[1:]).returncode)"]
        for before in ([], stand_in):
            with mock.patch.object(
                subprocess, "Popen", lambda command, **options: start([*before, *command], **options)
            ):
                video = media.probe(make_video(self.path / "a.mkv", seconds=20))
                reader = media.read_frames(video)
                next(reader)
                reader.close()
                video.path.unlink()  # Windows refuses that while a program has the file open
                writer = media.video_writer(self.path / "part.mkv", (320, 180), Fraction(25))
                for _ in range(30):
                    writer.write(np.full((270, 320), 512 << 6, np.uint16))
                writer.abort()
                (self.path / "part.mkv").unlink()

    def test_a_late_picture_stays_in_sync(self):
        # The first picture comes 0.4 s after the sound, so it has to repeat until then.
        video = media.probe(make_video(self.path / "a.mkv", filters="setpts=PTS+0.4/TB"))
        frames = [f.astype(int) for f in media.read_frames(video, size=(64, 36))]
        self.assertGreaterEqual(len(frames), 59)
        self.assertEqual(np.abs(frames[0] - frames[9]).max(), 0)

    def test_join_trims_the_sound_to_the_picture(self):
        source = make_video(self.path / "a.mkv", seconds=4)
        part = make_video(self.path / "part.mkv", seconds=1, audio=False, codec="libx265")
        for suffix in (".mkv", ".mp4"):
            output = self.path / f"out{suffix}"
            media.join([(part, 25)] * 2, 25, self.path / "list.txt", output, source,
                       title="t", comment="c", start=1.0, length=2.0)  # fmt: skip
            self.assertEqual(media.count_frames(output), 50)
            self.assertTrue(media.probe(output).has_audio)
            self.assertLess(media.start_of(output, "v"), 0.05)
            length = float(
                media.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", output])
            )
            self.assertAlmostEqual(length, 2.0, delta=0.1)

    def test_many_parts_stay_in_time(self):
        rate, count, path = Fraction(30000, 1001), 60, self.path / "part.mkv"
        writer = media.video_writer(path, (320, 180), rate)
        for i in range(7):
            writer.write(np.full((270, 320), (300 + 40 * i) << 6, np.uint16))
        writer.close()
        source = make_video(self.path / "a.mkv", seconds=1)
        for suffix in (".mkv", ".mp4"):
            output = self.path / f"out{suffix}"
            media.join([(path, 7)] * count, rate, self.path / "list.txt", output, source, title="t", comment="c")
            shown = media.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                               "-of", "csv=p=0", output])  # fmt: skip
            times = np.sort([float(line.strip(",")) for line in shown.split()])
            self.assertEqual(len(times), 7 * count)
            self.assertLess(np.abs(times - np.arange(7 * count) / float(rate)).max(), 0.002)

    def test_errors_say_what_happened(self):
        (self.path / "bad.mkv").write_bytes(b"not a video")
        for name in ("missing.mkv", "bad.mkv"):
            with self.assertRaises(media.MediaError):
                media.probe(self.path / name)


if __name__ == "__main__":
    unittest.main()
