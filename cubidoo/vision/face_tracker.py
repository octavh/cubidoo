"""Follow several cube faces from frame to frame.

Each detected face is matched to the track whose face was closest in the previous
frames, so every face keeps its own color votes and its own display slot (1, 2, 3)
even when faces appear, disappear or change order.
"""
from collections import Counter, deque

import numpy as np

from cubidoo.vision.face_detector import MAX_FACES

HISTORY_FRAMES = 7     # recent detections that vote on each sticker's color
LOST_GRACE_FRAMES = 8  # keep showing a face as "detected" this many frames after losing it
FORGET_FRAMES = 15     # drop a face after this many frames without seeing it
MAX_JUMP = 1.5         # max movement between frames, in sticker spacings, to count as the same face


def vote(history):
    """Most common color per sticker position across recent detections."""
    return [Counter(colors[k] for colors in history).most_common(1)[0][0] for k in range(9)]


class Track:
    def __init__(self, face, slot):
        self.slot = slot
        self.history = deque(maxlen=HISTORY_FRAMES)
        self.missed = 0
        self.see(face)

    def see(self, face):
        self.face = face
        self.history.append(face.colors)
        self.colors = vote(self.history)
        self.missed = 0

    @property
    def visible(self):
        return self.missed <= LOST_GRACE_FRAMES

    @property
    def center(self):
        return self.face.points[4]


class FaceTracker:
    def __init__(self):
        self.tracks = []

    def update(self, faces):
        """Feed this frame's faces. Returns the tracks that are still shown, by slot."""
        # Greedy matching: closest (track, face) pairs first.
        pairs = sorted(
            (np.linalg.norm(t.center - f.points[4]) / f.spacing, ti, fi)
            for ti, t in enumerate(self.tracks) for fi, f in enumerate(faces)
        )
        used_tracks, used_faces = set(), set()
        for dist, ti, fi in pairs:
            if dist > MAX_JUMP or ti in used_tracks or fi in used_faces:
                continue
            self.tracks[ti].see(faces[fi])
            used_tracks.add(ti)
            used_faces.add(fi)

        for ti, track in enumerate(self.tracks):
            if ti not in used_tracks:
                track.missed += 1
        self.tracks = [t for t in self.tracks if t.missed < FORGET_FRAMES]

        for fi, face in enumerate(faces):
            if fi in used_faces:
                continue
            free = sorted(set(range(MAX_FACES)) - {t.slot for t in self.tracks})
            if not free:
                # All slots taken: reuse the slot of the face that has been gone longest, if any is gone.
                lost = [t for t in self.tracks if t.missed > 0]
                if not lost:
                    continue
                oldest = max(lost, key=lambda t: t.missed)
                self.tracks.remove(oldest)
                free = [oldest.slot]
            self.tracks.append(Track(face, free[0]))
        return sorted(self.tracks, key=lambda t: t.slot)

    def clear_votes(self):
        for track in self.tracks:
            track.history.clear()
            track.history.append(track.face.colors)
            track.colors = vote(track.history)
