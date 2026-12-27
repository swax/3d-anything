"""Find where the picture cuts, and where its black bars are.

Depth is scaled per shot, so a cut must never fall inside one. Bars and thin black
borders are left out: a depth model takes them for the nearest thing in the room.

Bars are looked for second by second, not shot by shot. They can end within a shot,
because the card at the end of a site's video slides in over the last one.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np

from . import media, motion

CUT = 0.5  # TransNetV2's own threshold
SHORTEST = 6  # frames; anything shorter joins its neighbour
PIECE = 24  # frames that are checked for bars together
ENOUGH = 500  # frames that tell how bright a long shot gets
BLACK = 20  # brightest 8-bit value a bar may average to over a ninth of the picture
STRICT = (4, 8, BLACK)  # tried in this order, because bars are blacker than a dark scene
USUAL = 0.3  # share of the video that must have the same bars
FEW = 0.1  # share of the pieces that can't move a bar
UNEVEN = 0.03  # share of the frame by which bars at opposite sides may differ
CAPTION = 0.01  # share of the width that captions may stick out into a bar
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


def brightest(lines):
    """How bright each column or row gets. A high percentile ignores a glitch that a maximum would not."""
    return np.percentile(lines[:: len(lines) // ENOUGH + 1], 98, axis=0)


def lit(columns, rows, black):
    """The box around everything brighter than black, or None in the dark."""
    x, y = np.flatnonzero(columns > black), np.flatnonzero(rows > black)
    return (int(x[0]), int(y[0]), int(x[-1]) + 1, int(y[-1]) + 1) if len(x) and len(y) else None


def outline(boxes):
    """The box that holds nearly all of these boxes."""
    last = int(FEW * len(boxes))
    return tuple(sorted((box[side] for box in boxes), reverse=side > 1)[last] for side in range(4))


def find_bars(columns, rows):
    """The box between the bars that recur through the video, and how black they are. None if it has none."""
    width, height = columns.shape[1], rows.shape[1]
    grain, uneven = max(8, width // 160), [round(size * UNEVEN) for size in (width, height)]
    starts = range(0, len(columns), PIECE)
    pieces = [(brightest(columns[a : a + PIECE]), brightest(rows[a : a + PIECE])) for a in starts]
    for black in STRICT:
        boxes = [lit(*piece, black) for piece in pieces]
        for key, _ in Counter(tuple(round(v / grain) for v in box) for box in boxes if box).most_common(3):
            # Neighbouring buckets are the same bars measured a pixel or two apart.
            same = [
                i for i, box in enumerate(boxes) if box and all(abs(v / grain - k) <= 1.5 for v, k in zip(box, key))
            ]
            box = outline([boxes[i] for i in same])
            if len(same) < USUAL * len(pieces) or box == (0, 0, width, height):
                continue
            # Bars have about the same width on both sides. The dark parts of a stage don't.
            if abs(box[0] - (width - box[2])) > uneven[0] or abs(box[1] - (height - box[3])) > uneven[1]:
                continue
            # A thin border may be noisier than the bars beside it.
            dim = outline([lit(*pieces[i], BLACK) or boxes[i] for i in same])
            return tuple(b if abs(a - b) <= uneven[i % 2] else a for i, (a, b) in enumerate(zip(box, dim))), black
    return None


def runs(flags):
    """(start, stop, flag) for every stretch of equal flags."""
    edges = [0, *(np.flatnonzero(flags[1:] != flags[:-1]) + 1).tolist(), len(flags)]
    return [(a, b, bool(flags[a])) for a, b in zip(edges, edges[1:])]


def without_bars(columns, rows, box, black):
    """For every frame: does the picture reach into the usual bars?"""
    left, top, right, bottom = box
    width, height = columns.shape[1], rows.shape[1]
    slack, grain = round(width * CAPTION), max(8, width // 160)
    beside = [columns[:, : max(left - slack, 0)], columns[:, right + slack :]]
    beside += [rows[:, : max(top - slack, 0)], rows[:, bottom + slack :]]
    wide = np.any([(lines > BLACK).any(axis=1) for lines in beside], axis=0)
    for start, stop, flag in runs(wide):
        if flag and stop - start < SHORTEST:
            wide[start:stop] = False  # a glitch
    barred = [side for side, end in enumerate((0, 0, width, height)) if box[side] != end]

    def touches(start, stop):
        """Does the picture end where the bars begin?"""
        high = brightest(columns[start:stop]), brightest(rows[start:stop])
        found = [own for own in (lit(*high, black), lit(*high, BLACK)) if own]  # some bars are noisy
        return any(all(abs(own[side] - box[side]) <= max(slack, grain) for side in barred) for own in found)

    for start, stop, flag in runs(wide):
        # A dark moment says nothing about bars. It belongs to the picture around it.
        wide[start:stop] = flag or stop - start < PIECE or not touches(start, stop)
    return wide


def divide(pairs, wide):
    """Split shots where the bars come or go. A cut close to that place is the same event."""
    changes = [start for start, _, _ in runs(wide)[1:]]
    cuts = [start for start, _ in pairs if all(abs(start - change) >= PIECE / 2 for change in changes)]
    edges = sorted({0, *cuts, *changes})
    return list(zip(edges, [*edges[1:], len(wide)]))


def inside(box, width, height):
    """Step inside the soft edge of each bar."""
    (left, top, right, bottom), soft = box, max(2, round(width * SOFT))
    return (
        left and -(-(left + soft) // 2) * 2,
        top and -(-(top + soft) // 2) * 2,
        width if right == width else (right - soft) // 2 * 2,
        height if bottom == height else (bottom - soft) // 2 * 2,
    )


def own_bars(columns, rows):
    """The box between bars that only this shot has, like those beside an old photo. The whole frame without them."""
    width, height = columns.shape[1], rows.shape[1]
    whole = (0, 0, width, height)
    box = lit(brightest(columns), brightest(rows), STRICT[0]) or whole
    left, top, right, bottom = box[0], box[1], width - box[2], height - box[3]
    beside = not top and not bottom and left and right and abs(left - right) <= width * CAPTION
    above = not left and not right and top and bottom and abs(top - bottom) <= width * CAPTION
    return box if beside or above else whole


def frame(pairs, columns, rows):
    """Turn (start, stop) pairs into shots without their bars."""
    size, bars, shots = (columns.shape[1], rows.shape[1]), find_bars(columns, rows), []
    wide = without_bars(columns, rows, *bars) if bars else np.ones(len(columns), bool)
    for start, stop in divide(pairs, wide):
        box = own_bars(columns[start:stop], rows[start:stop]) if wide[start] else bars[0]
        shots.append(Shot(start, stop, inside(box, *size)))
    return shots


def analyze(video):
    """Return every shot, in order, and how far the scene moves on between pictures (see motion.py)."""
    width, height = video.square

    def read(size, keep=lambda frame: frame):
        return np.stack([keep(frame) for frame in media.read_frames(video, size=size)])

    with ThreadPoolExecutor(3) as pool:
        small = pool.submit(read, (48, 27))
        # Nine bands, so a caption or a face that touches a bar still counts as picture.
        columns = pool.submit(read, (width, 9), lambda frame: frame.max(axis=(0, 2)))
        rows = pool.submit(read, (9, height), lambda frame: frame.max(axis=(1, 2)))
        small, columns, rows = small.result(), columns.result(), rows.result()
    total = len(small)
    if not total or not total == len(columns) == len(rows):
        raise media.MediaError(f"Decoding {video.path.name} gave {total}, {len(columns)} and {len(rows)} frames")
    return frame(spans(cut_scores(small), total), columns, rows), motion.find_steps(small, video.rate)
