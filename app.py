import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from filters import FILTERS

ROOT = Path(__file__).parent
PHOTO_DIR = ROOT / "assets" / "photos"
OUTPUT_DIR = ROOT / "output"

PHOTO_INTERVAL = 0.3
FILTER_INTERVAL = 0.35   # jangan terlalu kecil: kedipan cepat berisiko
MOTION_COOLDOWN = 0.35
MOTION_THRESHOLD = 0.8   # dalam satuan lebar telapak
GRACE = 0.2
SMOOTH = 0.5             # 1 = tanpa smoothing
REC_FPS = 20
OPACITY = 0.55           # 0.65 = lebih tembus, 1.0 = solid
TRIGGERS = ["TIMER", "MOTION", "HYBRID"]
BUTTONS = [("p", "PLAY/PAUSE"), ("t", "TRIGGER"), ("l", "FOTO"), ("k", "KERANGKA"), ("f", "FILTER"),
           ("h", "HUD"), ("r", "REC"), ("s", "SNAP"), ("q", "EXIT")]


def load_photos():
    photos = []
    for path in sorted(PHOTO_DIR.glob("*")):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        try:
            img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        except (OSError, cv2.error):
            img = None
        if img is None:
            print("Dilewati (rusak):", path.name)
            continue
        scale = min(1.0, 480 / max(img.shape[:2]))
        photos.append(cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    return photos


N = 4  # kehalusan lengkungan foto
# urutan: kelingking -> jempol; (ujung, sendi pembanding, pangkal)
FINGERS = [(20, 18, 17), (16, 14, 13), (12, 10, 9), (8, 6, 5), (4, 3, 2)]
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
         (18, 19), (19, 20), (0, 17)]


def open_fingers(pts):
    """Jari yang terbuka/lurus. Jempol diukur dari pangkal kelingking."""
    result = []
    for tip, joint, base in FINGERS:
        ref = pts[17] if tip == 4 else pts[0]
        if np.linalg.norm(pts[tip] - ref) > 1.15 * np.linalg.norm(pts[joint] - ref):
            result.append((tip, base))
    return result


def resample(line):
    pos = np.linspace(0, len(line) - 1, N + 1)
    i = np.arange(len(line))
    return np.stack([np.interp(pos, i, line[:, k]) for k in (0, 1)], axis=1)


def build_grid(hands):
    """Titik-titik permukaan foto (N+1, N+1, 2), atau None kalau jarinya kurang."""
    shown = [(pts, open_fingers(pts)) for pts in hands]
    shown = [(pts, f) for pts, f in shown if f]
    t = np.linspace(0, 1, N + 1)
    if len(shown) == 2:  # tepi kiri dari satu tangan, tepi kanan dari tangan lain
        left, right = [resample(pts[[tip for tip, _ in f]]) for pts, f in shown]
        return left[:, None] * (1 - t)[None, :, None] + right[:, None] * t[None, :, None]
    if len(shown) == 1 and len(shown[0][1]) >= 2:  # satu tangan: ujung ke pangkal jari
        pts, f = shown[0]
        f = sorted(f, key=lambda item: pts[item[0], 0])
        top = resample(pts[[tip for tip, _ in f]])
        bottom = resample(pts[[base for _, base in f]])
        return top[None] * (1 - t)[:, None, None] + bottom[None] * t[:, None, None]
    return None


def photo_layer(photo, grid, box):
    """Foto utuh di tengah bentuk (ikut miring), diulang untuk mengisi sisanya."""
    x, y, bw, bh = box
    across = (grid[:, -1] - grid[:, 0]).mean(axis=0)
    angle = np.arctan2(across[1], across[0])
    c, s = np.cos(angle), np.sin(angle)
    axes = np.float32([[c, -s], [s, c]])
    local = grid.reshape(-1, 2) @ axes
    low, high = local.min(axis=0), local.max(axis=0)
    center = axes @ ((low + high) / 2) - (x, y)
    h, w = photo.shape[:2]
    scale = max(min((high - low) / (w, h)), 80 / max(w, h))
    m = np.float32(np.hstack([axes * scale, (center - axes @ (w / 2, h / 2) * scale)[:, None]]))
    return cv2.warpAffine(photo, m, (bw, bh), borderMode=cv2.BORDER_WRAP)


def draw_shape(frame, grid, photo, effect):
    """Bentuk jari jadi jendela foto; isinya difilter lalu dibuat tembus pandang."""
    grid = grid.astype(np.float32)
    mask = np.zeros(frame.shape[:2], np.uint8)
    for v in range(N):
        for u in range(N):
            for cells in (((v, u), (v, u + 1), (v + 1, u + 1)), ((v, u), (v + 1, u + 1), (v + 1, u))):
                tri = np.int32([grid[a, b] for a, b in cells])
                if cv2.contourArea(tri) >= 1:
                    cv2.fillConvexPoly(mask, tri, 255)
    x, y, bw, bh = cv2.boundingRect(mask)
    if bw < 2 or bh < 2:
        return
    roi = frame[y:y + bh, x:x + bw]
    if photo is None:
        result = effect(roi)
    else:
        result = effect(photo_layer(photo, grid, (x, y, bw, bh)))
        result = cv2.addWeighted(result, OPACITY, roi, 1 - OPACITY, 0)
    cv2.copyTo(result, mask[y:y + bh, x:x + bw], roi)
    for line in (grid[0], grid[-1], grid[:, 0], grid[:, -1]):
        cv2.polylines(frame, [line.astype(np.int32)], False, (255, 255, 255), 2, cv2.LINE_AA)


def draw_skeleton(frame, hands):
    """Hijau = jari terbaca terbuka, merah = tertutup."""
    for pts in hands:
        p = pts.astype(int).tolist()
        for a, b in BONES:
            cv2.line(frame, p[a], p[b], (200, 200, 200), 1, cv2.LINE_AA)
        for point in p:
            cv2.circle(frame, point, 3, (0, 255, 255), -1)
        shown = {tip for tip, _ in open_fingers(pts)}
        for tip, _, _ in FINGERS:
            cv2.circle(frame, p[tip], 8, (0, 255, 0) if tip in shown else (0, 0, 255), 2)


def button_rects(w, h):
    bw = w // len(BUTTONS)
    return [(i * bw, h - 36, (i + 1) * bw, h) for i in range(len(BUTTONS))]


def text(img, msg, pos, color=(255, 255, 255), scale=0.5):
    cv2.putText(img, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_hud(img, lines, recording):
    h, w = img.shape[:2]
    for i, line in enumerate(lines):
        text(img, line, (10, 24 + i * 22))
    bar = img[h - 36:]
    bar[:] = (bar * 0.4).astype(np.uint8)
    for (key, label), (x0, y0, x1, _) in zip(BUTTONS, button_rects(w, h)):
        red = key == "r" and recording
        text(img, label, (x0 + 6, y0 + 23), (0, 0, 255) if red else (255, 255, 255), 0.42)


def main():
    import mediapipe as mp

    OUTPUT_DIR.mkdir(exist_ok=True)
    photos = load_photos()
    print(f"{len(photos)} foto dimuat")

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    if not cap.isOpened():
        raise SystemExit("Kamera tidak bisa dibuka.")

    clicks, size = [], [0, 0]

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and size[0]:
            for (key, _label), (x0, y0, x1, y1) in zip(BUTTONS, button_rects(*size)):
                if x0 <= x < x1 and y0 <= y < y1:
                    clicks.append(key)

    win = "Handpose"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    playing = hud = show_photo = bones = True
    locked = False
    trigger = photo_i = filter_i = 0
    photo_t = filter_t = seen_t = 0.0
    anchor, smooth, writer = None, [], None
    prev = time.perf_counter()

    with mp.solutions.hands.Hands(model_complexity=0, max_num_hands=2) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            size[:] = w, h
            dark = frame.mean() < 15
            result = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            now = time.perf_counter()

            found = [np.float32([(p.x * w, p.y * h) for p in hand.landmark])
                     for hand in result.multi_hand_landmarks or []]
            found.sort(key=lambda pts: pts[0, 0])
            if found:
                if len(found) == len(smooth):
                    found = [SMOOTH * new + (1 - SMOOTH) * old for new, old in zip(found, smooth)]
                smooth, seen_t = found, now
            elif now - seen_t > GRACE:
                smooth, anchor = [], None

            if smooth:
                if playing and photos and now - photo_t >= PHOTO_INTERVAL:
                    photo_i, photo_t = (photo_i + 1) % len(photos), now
                palm = smooth[0][9]
                width = max(np.linalg.norm(palm - smooth[0][0]), 1)
                if anchor is None:
                    anchor = palm.copy()
                mode = TRIGGERS[trigger]
                by_time = mode != "MOTION" and now - filter_t >= FILTER_INTERVAL
                by_move = (mode != "TIMER" and now - filter_t >= MOTION_COOLDOWN
                           and np.linalg.norm(palm - anchor) / width >= MOTION_THRESHOLD)
                if not locked and (by_time or by_move):
                    filter_i = (filter_i + 1) % len(FILTERS)
                    filter_t, anchor = now, palm.copy()
                grid = build_grid(smooth)
                if grid is not None:
                    photo = photos[photo_i] if photos and show_photo else None
                    draw_shape(frame, grid, photo, FILTERS[filter_i][1])
                if bones:
                    draw_skeleton(frame, smooth)

            if writer:
                due = int((now - rec_start) * REC_FPS)
                for _ in range(due - written):
                    writer.write(frame)
                written = max(written, due)

            view = frame.copy()
            fps, prev = 1 / max(now - prev, 1e-6), now
            if hud:
                lines = [f"FPS {fps:.0f} | {'TRACKED' if smooth else 'IDLE'}",
                         f"{FILTERS[filter_i][0]}{' (kunci)' if locked else ''} | {TRIGGERS[trigger]}",
                         f"Jari terbuka {sum(len(open_fingers(p)) for p in smooth)} | Foto {photo_i + 1 if photos else 0:02d}/{len(photos):02d}"]
                if dark:
                    lines.append("Kamera gelap: cek penutup kamera / lampu")
                draw_hud(view, lines, writer is not None)
            cv2.imshow(win, view)

            code = cv2.waitKey(1) & 0xFF
            key = clicks.pop(0) if clicks else chr(code).lower() if code != 255 else ""
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if key == "q" or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif key == "p":
                playing = not playing
            elif key == "t":
                trigger = (trigger + 1) % len(TRIGGERS)
            elif key == "l":
                show_photo = not show_photo
            elif key == "k":
                bones = not bones
            elif key == "f":
                locked = not locked
            elif key == "h":
                hud = not hud
            elif key == "s":
                cv2.imwrite(str(OUTPUT_DIR / f"snap_{stamp}.png"), frame)
            elif key == "r":
                if writer:
                    writer.release()
                    writer = None
                else:
                    writer = cv2.VideoWriter(str(OUTPUT_DIR / f"rec_{stamp}.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), REC_FPS, (w, h))
                    rec_start, written = now, 0

    if writer:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()