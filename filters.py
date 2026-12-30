import cv2
import numpy as np


def _gray3(img):
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def normal(img):
    return img


def dual_tone(img):
    t = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None] / 255
    cyan, magenta = np.float32([255, 255, 0]), np.float32([200, 0, 200])
    return (magenta * (1 - t) + cyan * t).astype(np.uint8)


def thermal(img):
    return cv2.applyColorMap(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_INFERNO)


def invert(img):
    return cv2.bitwise_not(img)


def pixelate(img):
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // 14), max(1, h // 14)))
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def sketch(img):
    edges = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 60, 140)
    return cv2.cvtColor(255 - edges, cv2.COLOR_GRAY2BGR)


def glitch(img):
    out = img.copy()
    out[..., 2] = np.roll(img[..., 2], 12, axis=1)
    out[..., 0] = np.roll(img[..., 0], -12, axis=1)
    return out


def retro(img):
    return cv2.addWeighted(_gray3(img), 0.6, np.full_like(img, (40, 90, 190)), 0.4, 0)


FILTERS = [("Normal", normal), ("Dual-Tone", dual_tone), ("Thermal", thermal),
           ("Invert", invert), ("Pixelate", pixelate), ("Sketch", sketch),
           ("Glitch", glitch), ("Retro", retro)]