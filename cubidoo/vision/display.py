import cv2
import numpy as np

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


def face_corners(face):
    points = face.points
    corners = np.array([points[0], points[2], points[8], points[6]])
    center = points[4]
    return center + (corners - center) * 1.5  # expand from sticker centers to face edges


def draw_detection(frame, tracks, candidates):
    """Outline and sticker dots for every face seen in this frame (drawn before mirroring)."""
    for c in candidates:
        cv2.drawContours(frame, [c[3]], -1, (90, 90, 90), 1)
    for track in tracks:
        if track.missed:
            continue
        face = track.face
        cv2.polylines(frame, [face_corners(face).astype(np.int32)], True, SLOT_BGR[track.slot], 2)
        r = max(4, int(face.spacing * 0.2))
        for p, name in zip(face.points, face.colors):
            xy = tuple(int(x) for x in p)
            cv2.circle(frame, xy, r, DISPLAY_BGR[name], -1)
            cv2.circle(frame, xy, r, (0, 0, 0), 2)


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


def render_grid(colors, title, status, status_color, slot_color, size=240):
    """One 3x3 grid. colors: 9 color names (or None), row-major."""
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
    cv2.putText(img, status, (10, size + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2, cv2.LINE_AA)
    return img


def render_grids(tracks):
    """All faces side by side, one fixed slot each (so the window doesn't jump around)."""
    by_slot = {t.slot: t for t in tracks}
    panels = []
    for slot in range(MAX_FACES):
        track = by_slot.get(slot)
        if track is None:
            panel = render_grid([None] * 9, f"{slot + 1}", "No face", (160, 160, 160), (90, 90, 90))
        else:
            title = f"{slot + 1}: {track.colors[4]} center"
            if track.visible:
                panel = render_grid(track.colors, title, "Face detected", (120, 255, 120), SLOT_BGR[slot])
            else:
                panel = render_grid(track.colors, title, "Lost - showing last", (160, 160, 160), (90, 90, 90))
        panels.append(panel)
        panels.append(np.full((panel.shape[0], 8, 3), 20, np.uint8))
    return np.hstack(panels[:-1])
