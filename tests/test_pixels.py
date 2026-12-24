import subprocess
import unittest

import numpy as np
import torch
from support import needs_ffmpeg

from stereo import pixels


class P010(unittest.TestCase):
    def test_known_colors(self):
        def convert(color):
            frame = pixels.to_p010(torch.tensor(color).view(3, 1, 1).expand(3, 4, 6))
            self.assertEqual((frame.shape, frame.dtype), ((6, 6), np.uint16))
            return int(frame[0, 0]) >> 6, int(frame[4, 0]) >> 6, int(frame[4, 1]) >> 6

        self.assertEqual(convert([0.0, 0.0, 0.0]), (64, 512, 512))
        self.assertEqual(convert([1.0, 1.0, 1.0]), (940, 512, 512))
        self.assertEqual(convert([1.0, 0.0, 0.0])[2], 960)
        self.assertEqual(convert([0.0, 0.0, 1.0])[1], 960)

    @needs_ffmpeg
    def test_ffmpeg_reads_the_same_picture_back(self):
        ramp = torch.linspace(0, 1, 64)
        picture = torch.stack(
            [ramp.expand(32, 64), ramp.flip(0).expand(32, 64), torch.linspace(0, 1, 32)[:, None].expand(32, 64)]
        )
        command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "p010le", "-s", "64x32", "-i", "-",
                   "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=bicubic+accurate_rnd+full_chroma_int",
                   "-pix_fmt", "rgb48le", "-f", "rawvideo", "-"]  # fmt: skip
        data = subprocess.run(command, input=pixels.to_p010(picture).tobytes(), capture_output=True, check=True).stdout
        back = np.frombuffer(data, "<u2").reshape(32, 64, 3) / 65535
        error = np.abs(back - picture.permute(1, 2, 0).numpy())
        self.assertLess(error[:, 4:-4].max(), 0.02)


if __name__ == "__main__":
    unittest.main()
