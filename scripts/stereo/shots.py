"""Find where the picture cuts, and where its black bars are.

Depth is scaled per shot, so a cut must never fall inside one. Bars and thin black
borders are left out: a depth model takes them for the nearest thing in the room.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np

from . import media

CUT = 0.5  # TransNetV2's own threshold
SHORTEST = 6  # frames; anything shorter joins its neighbour
BLACK = 20  # brightest 8-bit value a bar may average to over a ninth of the picture
SOFT = 0.003  # share of the width that a bar's edge fades over


@dataclass(frozen=True)
class Shot:
    start: int
    stop: int
    box: tuple  # left, top, right, bottom of the picture inside the bars, in square pixels

    @property
    def frames(self):
        return self.stop - self.start

    def to_json(self):
        return asdict(self)

    @classmethod
    def from_json(cls, data):
        return cls(data["start"], data["stop"], tuple(data["box"]))


def cut_scores(frames):
    """How likely each frame is to be the last before a cut."""
    import torch
    from transnetv2_pytorch import TransNetV2

    # It finds and loads the weights in its own package.
    model = TransNetV2(device="cuda" if torch.cuda.is_available() else "cpu").eval()
    if not any(p.abs().sum() for p in model.parameters()):
        raise RuntimeError("TransNetV2 has no weights")
    tensor = torch.from_numpy(frames).to(next(model.parameters()).device)
    single, _ = model.predict_frames(tensor, quiet=True)
    return single.float().cpu().numpy()


def spans(scores, total):
    """Turn cut scores into (start, stop) pairs that cover every frame once."""
    cuts, index = [], 0
    while index < len(scores):
        if scores[index] > CUT:
            end = index
            while end + 1 < len(scores) and scores[end + 1] > CUT:
                end += 1
            # A run of high scores is one dissolve or wipe: cut at its strongest frame.
            cuts.append(index + int(np.argmax(scores[index : end + 1])) + 1)
            index = end
        index += 1
    edges = [0]
    for cut in cuts:
        if cut - edges[-1] >= SHORTEST and total - cut >= SHORTEST:
            edges.append(cut)
    return list(zip(edges, [*edges[1:], total]))


def content_box(columns, rows):
    """The part of a shot that is ever brighter than black, or None if the shot is dark."""
    # A high percentile instead of the maximum ignores one-frame glitches in a bar.
    lit_x = np.flatnonzero(np.percentile(columns, 98, axis=0) > BLACK)
    lit_y = np.flatnonzero(np.percentile(rows, 98, axis=0) > BLACK)
    if not len(lit_x) or not len(lit_y):
        return None
    return int(lit_x[0]), int(lit_y[0]), int(lit_x[-1]) + 1, int(lit_y[-1]) + 1


def choose_boxes(boxes, lengths, width, height):
    """Give each shot the video's usual bars, or the whole frame if it reaches into them.

    A dark shot's own box says nothing: its edges are black because the scene is. Only
    bars that recur through the video are trusted.
    """
    whole = (0, 0, width, height)
    grain = max(8, width // 160)
    votes = Counter()
    for box, length in zip(boxes, lengths):
        if box:
            votes[tuple(round(v / grain) for v in box)] += length
    if not votes:
        return [whole] * len(boxes)
    key, count = votes.most_common(1)[0]
    if count < 0.3 * sum(lengths):
        return [whole] * len(boxes)
    # Neighbouring buckets are the same bars measured a pixel or two apart.
    same = [b for b in boxes if b and all(abs(v / grain - k) <= 1.5 for v, k in zip(b, key))]
    usual = (min(b[0] for b in same), min(b[1] for b in same), max(b[2] for b in same), max(b[3] for b in same))
    if usual == whole:
        return [whole] * len(boxes)
    # Step inside the soft edge of each bar.
    soft = max(2, round(width * SOFT))
    inner = (
        usual[0] and -(-(usual[0] + soft) // 2) * 2,
        usual[1] and -(-(usual[1] + soft) // 2) * 2,
        width if usual[2] == width else (usual[2] - soft) // 2 * 2,
        height if usual[3] == height else (usual[3] - soft) // 2 * 2,
    )
    slack = 2
    return [
        inner
        if box is None
        or (box[0] >= usual[0] - slack and box[1] >= usual[1] - slack
            and box[2] <= usual[2] + slack and box[3] <= usual[3] + slack)
        else whole
        for box in boxes
    ]  # fmt: skip


def analyze(video):
    """Return every shot, in order."""
    width, height = video.square

    def read(size):
        return np.stack(list(media.read_frames(video, size=size)))

    with ThreadPoolExecutor(3) as pool:
        small = pool.submit(read, (48, 27))
        # Nine bands, so a caption or a face that touches a bar still counts as picture.
        columns = pool.submit(lambda: read((width, 9)).max(axis=(1, 3)))
        rows = pool.submit(lambda: read((9, height)).max(axis=(2, 3)))
        small, columns, rows = small.result(), columns.result(), rows.result()
    total = len(small)
    if not total or not total == len(columns) == len(rows):
        raise media.MediaError(f"Decoding {video.path.name} gave {total}, {len(columns)} and {len(rows)} frames")
    pairs = spans(cut_scores(small), total)
    boxes = [content_box(columns[a:b], rows[a:b]) for a, b in pairs]
    boxes = choose_boxes(boxes, [b - a for a, b in pairs], width, height)
    return [Shot(a, b, box) for (a, b), box in zip(pairs, boxes)]
