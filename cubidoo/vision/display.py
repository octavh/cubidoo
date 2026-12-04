import cv2
import numpy as np

from cubidoo.vision.cube_reader import side_outline
from cubidoo.vision.face_detector import MAX_FACES

DISPLAY_BGR = {
    "white": (255, 255, 255),
    "yellow": (0, 220, 255),
    "red": (0, 0, 220),
    "orange": (0, 130, 255),
    "green": (0, 180, 0),
    "blue": (220, 80, 0),
    None: (128, 128, 128),
}

# One outline color per display slot, so a face on camera matches its grid.
SLOT_BGR = [(0, 255, 0), (255, 200, 0), (255, 0, 255)]
JOINED_BGR = (255, 255, 255)  # edges where two faces of the cube meet, and stickers fixed from their piece


def face_corners(face):
    points = face.points
    corners = np.array([points[0], points[2], points[8], points[6]])
    center = points[4]
    return center + (corners - center) * 1.5  # expand from sticker centers to face edges


def draw_detection(frame, tracks, candidates):
    """Outline and sticker dots for every face seen in this frame (drawn before mirroring).
    Edges shared with another face of the cube are drawn white, and so is the ring around a
    sticker whose color was fixed to fit its piece (see cube_reader)."""
    for c in candidates:
        cv2.drawContours(frame, [c[3]], -1, (90, 90, 90), 1)
    for track in tracks:
        if track.missed:
            continue
        face = track.face
        cv2.polylines(frame, [face_corners(face).astype(np.int32)], True, SLOT_BGR[track.slot], 2)
        for side, _ in face.joined:
            start, _, end = side_outline(face.points, side).astype(np.int32)
            cv2.line(frame, tuple(start), tuple(end), JOINED_BGR, 3, cv2.LINE_AA)
        r = max(4, int(face.spacing * 0.2))
        for k, (p, name) in enumerate(zip(face.points, face.colors)):
            xy = tuple(int(x) for x in p)
            cv2.circle(frame, xy, r, DISPLAY_BGR[name], -1)
            cv2.circle(frame, xy, r, JOINED_BGR if k in face.fixed else (0, 0, 0), 2)


def draw_slot_numbers(frame, tracks, mirrored):
    """Slot number next to each face (drawn after mirroring so the text reads normally)."""
    w = frame.shape[1]
    for track in tracks:
        if track.missed:
            continue
        x, y = face_corners(track.face).min(axis=0)
        if mirrored:
            x = w - 1 - face_corners(track.face)[:, 0].max()
        org = (int(max(x, 5)), int(max(y - 8, 20)))
        cv2.putText(frame, str(track.slot + 1), org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(frame, str(track.slot + 1), org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, SLOT_BGR[track.slot], 2,
                    cv2.LINE_AA)


def render_grid(colors, title, status, status_color, slot_color, size=240, fixed=()):
    """One 3x3 grid. colors: 9 color names (or None), row-major. fixed: stickers to mark as
    fixed to fit their piece."""
    img = np.full((size + 80, size, 3), 40, np.uint8)
    cv2.rectangle(img, (0, 0), (size - 1, 30), slot_color, -1)
    cv2.putText(img, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    cell = size // 3
    pad = 5
    for k, name in enumerate(colors):
        r, c = divmod(k, 3)
        x, y = c * cell, 36 + r * cell
        cv2.rectangle(img, (x + pad, y + pad), (x + cell - pad, y + cell - pad), DISPLAY_BGR[name], -1)
        cv2.rectangle(img, (x + pad, y + pad), (x + cell - pad, y + cell - pad), (0, 0, 0), 2)
        if k in fixed:
            cv2.circle(img, (x + cell // 2, y + cell // 2), cell // 6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.circle(img, (x + cell // 2, y + cell // 2), cell // 6, JOINED_BGR, 2, cv2.LINE_AA)
    cv2.putText(img, status, (10, size + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2, cv2.LINE_AA)
    return img


def render_grids(tracks):
    """All faces side by side, one fixed slot each (so the window doesn't jump around)."""
    by_slot = {t.slot: t for t in tracks}
    slot_of = {id(t.face): t.slot for t in tracks if not t.missed}
    panels = []
    for slot in range(MAX_FACES):
        track = by_slot.get(slot)
        if track is None:
            panel = render_grid([None] * 9, f"{slot + 1}", "No face", (160, 160, 160), (90, 90, 90))
        else:
            title = f"{slot + 1}: {track.colors[4]} center"
            if not track.missed:
                joined = sorted(slot_of[id(f)] + 1 for _, f in track.face.joined if id(f) in slot_of)
                status = f"Same cube as {', '.join(map(str, joined))}" if joined else "Face detected"
                # Ring the stickers fixed in this frame, while the vote still shows the fixed color.
                fixed = [k for k in track.face.fixed if track.colors[k] == track.face.colors[k]]
                panel = render_grid(track.colors, title, status, (120, 255, 120), SLOT_BGR[slot], fixed=fixed)
            elif track.visible:
                panel = render_grid(track.colors, title, "Face detected", (120, 255, 120), SLOT_BGR[slot])
            else:
                panel = render_grid(track.colors, title, "Lost - showing last", (160, 160, 160), (90, 90, 90))
        panels.append(panel)
        panels.append(np.full((panel.shape[0], 8, 3), 20, np.uint8))
    return np.hstack(panels[:-1])
