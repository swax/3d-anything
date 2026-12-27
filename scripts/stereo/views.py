"""Make the two eyes' views from a picture and its depth.

Both views are new: each is the picture shifted by half the parallax, so neither eye
gets all the damage. Moving something near uncovers what was behind it. iw3's warp
marks those holes, and its video inpainting model fills them from the surrounding
picture and the neighbouring frames.
"""

from collections import deque

from . import paths

WINDOW = 12  # frames the inpainting model takes at once
CONTEXT = 2  # of those, frames at each end that only give context
GRID = 64  # its attention windows; work that starts on this grid matches a full-frame run
MARGIN = 64
TILE = 384
HOLE = 0.15  # iw3's threshold for its hole mask
DILATE = 2  # iw3's default: grows near objects a little, so their edges move with them


def move(picture, grid, delta, scale):
    """Sample the picture where the warp says. iw3's own version is bilinear, which loses twice as much fine detail."""
    import torch.nn.functional as F

    place = grid + delta * scale
    if place.shape[-2:] != picture.shape[-2:]:
        place = F.interpolate(place, size=picture.shape[-2:], mode="bilinear", align_corners=True)
    place = place.permute(0, 2, 3, 1)
    return F.grid_sample(picture, place, mode="bicubic", padding_mode="border", align_corners=True).clamp(0, 1)


class Views:
    def __init__(self, fill=True):
        paths.use_iw3()
        import iw3.models  # noqa: F401  (registers the models that the loaders look up by name)
        from iw3 import backward_warp
        from iw3.inpaint_utils import load_mask_mlbw, load_video_inpaint_model

        backward_warp.backward_warp = move
        self.warp = load_mask_mlbw(0)
        self.model = load_video_inpaint_model(None, 0) if fill else None
        self.tiled = False

    def run(self, pairs, *, strength, screen, sink, still=True):
        """Call `sink(left, right)` for each (picture, depth) pair of one shot, in order.

        `picture` is a (3, height, width) tensor in 0 to 1 and `depth` a small (height, width)
        tensor from 0 (far) to 1 (near). `strength` is the parallax between far and near in
        percent of the width. `screen` is the depth that lands on the screen. `still` fades the
        parallax out at the sides, where only one eye could see the picture.
        """
        import torch

        with torch.inference_mode(), torch.autocast("cuda"):
            waiting = deque()  # views and holes, starting with CONTEXT frames that are already out
            for picture, depth in pairs:
                left, right, left_hole, right_hole = self._shift(picture, depth, strength, screen, still)
                if not self.model:
                    sink(left, right)
                    continue
                entry = (left.half(), right.half(), left_hole, right_hole)
                waiting.extend([entry] * (1 if waiting else CONTEXT + 1))
                if len(waiting) == WINDOW:
                    self._fill(waiting, WINDOW - CONTEXT, sink)
                    for _ in range(WINDOW - 2 * CONTEXT):
                        waiting.popleft()
            if len(waiting) > CONTEXT:
                real = len(waiting)
                waiting.extend([waiting[-1]] * (WINDOW - real))
                self._fill(waiting, real, sink)

    def _shift(self, picture, depth, strength, screen, still):
        from iw3.dilation import dilate_edge
        from iw3.mlbw_inpaint import apply_divergence_mlbw, postprocess_hole_mask

        left, right, left_hole, right_hole = apply_divergence_mlbw(
            self.warp, picture[None], dilate_edge(depth[None, None], DILATE),
            divergence=strength, convergence=screen, synthetic_view="both",
            preserve_screen_border=still,
        )  # fmt: skip
        holes = [None, None]
        if self.model:
            holes = [postprocess_hole_mask(h, left.shape[-2:], HOLE)[0] for h in (left_hole, right_hole)]
        return left[0], right[0], *holes

    def _fill(self, waiting, stop, sink):
        """Fill one window of frames and hand over those from CONTEXT to `stop`."""
        import torch

        eyes = []
        for eye, flip in ((0, True), (1, False)):  # the model only knows holes on a right eye's side
            views = torch.stack([entry[eye] for entry in waiting])
            holes = torch.stack([entry[eye + 2] for entry in waiting])
            if flip:
                views, holes = views.flip(-1), holes.flip(-1)
            views = self._inpaint(views, holes)[CONTEXT:stop]
            eyes.append(views.flip(-1) if flip else views)
        for left, right in zip(*eyes):
            sink(left, right)

    def _inpaint(self, views, holes):
        import torch

        if not self.tiled:
            try:
                return self._patch(views, holes, regions(holes, None))
            except torch.OutOfMemoryError:
                print("  Not enough GPU memory to fill whole frames: working in tiles", flush=True)
                self.tiled = True
            torch.cuda.empty_cache()
        return self._patch(views, holes, regions(holes, TILE))

    def _patch(self, views, holes, areas):
        out = views.clone()
        for (left, top, right, bottom), (x0, y0, x1, y1) in areas:
            filled = self.model.infer(views[..., y0:y1, x0:x1].float(), holes[..., y0:y1, x0:x1])
            out[..., top:bottom, left:right] = filled[..., top - y0 : bottom - y0, left - x0 : right - x0]
        return out


def regions(holes, tile):
    """The parts of the frame that need filling: (part, part with context) boxes.

    Without `tile` that is one box around every hole. Boxes start on the model's grid.
    """
    height, width = holes.shape[-2:]
    any_hole = holes.flatten(0, -3).any(0)
    if not any_hole.any():
        return []
    if tile:
        cells = [(x, y, min(width, x + tile), min(height, y + tile))
                 for y in range(0, height, tile) for x in range(0, width, tile)]  # fmt: skip
        cells = [c for c in cells if any_hole[c[1] : c[3], c[0] : c[2]].any()]
    else:
        columns, rows = any_hole.any(0).nonzero().flatten(), any_hole.any(1).nonzero().flatten()
        cells = [(int(columns[0]) // GRID * GRID, int(rows[0]) // GRID * GRID, int(columns[-1]) + 1, int(rows[-1]) + 1)]
    return [
        (cell, (max(0, cell[0] - MARGIN), max(0, cell[1] - MARGIN),
                min(width, cell[2] + MARGIN), min(height, cell[3] + MARGIN)))
        for cell in cells
    ]  # fmt: skip
