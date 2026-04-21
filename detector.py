from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import cv2
import numpy as np

CURRENCIES = frozenset({"INR", "EUR"})

# Euro warped canvas (≈ Europa 127×67 aspect)
_EUR_WARP_W = 430
_EUR_WARP_H = 225
_DIGIT_MIN_STRONG = 0.28
_DIGIT_MIN_WEAK = 0.175
_WARP_TEXTURE_MIN = 95.0


@dataclass
class DetectionResult:
    denomination: str | None
    confidence: float
    legitimacy_score: float
    metrics: dict[str, Any] = field(default_factory=dict)
    overlay_bgr: np.ndarray | None = None
    freeze_subtitle: str | None = None


def _largest_quad_mask(gray: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray | None, float]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_area = 0.0
    h, w = gray.shape[:2]
    frame_area = float(h * w)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < frame_area * 0.02 or area > frame_area * 0.95:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) >= 4 and area > best_area:
            best = approx
            best_area = area
    return best, best_area


def _eur_quad_from_mask(gray: np.ndarray, mask: np.ndarray) -> list[tuple[np.ndarray, float, float]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape[:2]
    frame_area = float(h * w)
    out: list[tuple[np.ndarray, float, float]] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < frame_area * 0.045 or area > frame_area * 0.86:
            continue
        hull = cv2.convexHull(cnt)
        ha = float(cv2.contourArea(hull))
        if ha < 1.0:
            continue
        solidity = float(area) / ha
        if solidity < 0.74:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.018 * peri, True)
        if len(approx) < 4:
            continue
        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        if rw <= 0 or rh <= 0:
            continue
        aspect = max(rw, rh) / min(rw, rh)
        if aspect < 1.52 or aspect > 2.22:
            continue
        out.append((approx, float(area), solidity))
    return out


def _eur_quad_from_edges(gray: np.ndarray) -> list[tuple[np.ndarray, float, float]]:
    """Closed bill outline from edges (works when colour mask floods the frame)."""
    h, w = gray.shape[:2]
    frame_area = float(h * w)
    e = cv2.Canny(gray, 35, 120)
    e = cv2.dilate(e, np.ones((5, 5), np.uint8), iterations=2)
    e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    contours, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out: list[tuple[np.ndarray, float, float]] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < frame_area * 0.034 or area > frame_area * 0.82:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.022 * peri, True)
        if len(approx) < 4 or len(approx) > 10:
            continue
        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        if rw <= 0 or rh <= 0:
            continue
        aspect = max(rw, rh) / min(rw, rh)
        if aspect < 1.48 or aspect > 2.35:
            continue
        hull = cv2.convexHull(cnt)
        ha = max(1.0, float(cv2.contourArea(hull)))
        solidity = float(area) / ha
        if solidity < 0.5:
            continue
        out.append((approx, float(area), solidity))
    return out


def _best_eur_note_quad(gray: np.ndarray, mask_union: np.ndarray) -> tuple[np.ndarray | None, float, float]:
    """
    Prefer colour-mask quads; fall back to edge quads. Rejects near-full-frame blobs.
    """
    cands = _eur_quad_from_mask(gray, mask_union) + _eur_quad_from_edges(gray)
    if not cands:
        return None, 0.0, 0.0
    cands.sort(key=lambda x: x[1], reverse=True)
    approx, area, sol = cands[0]
    return approx, area, sol


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1).flatten()
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _warp_quad(bgr: np.ndarray, quad: np.ndarray, out_w: int, out_h: int) -> np.ndarray | None:
    if quad is None or len(quad) < 4:
        return None
    rect = _order_quad_points(quad)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(bgr, m, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


@lru_cache(maxsize=1)
def _euro_digit_templates() -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Synthetic '5' / '50' stroke templates (edges) at several scales for NCC on bill edges."""
    t5: list[np.ndarray] = []
    t50: list[np.ndarray] = []
    for th, fs in [(72, 1.35), (88, 1.65), (104, 1.95), (120, 2.25)]:
        tw = int(th * 0.72)
        canvas = np.zeros((th, max(tw, 50)), dtype=np.uint8)
        txt = "5"
        (fw, fh), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, fs, int(2 + fs))
        x = max(2, (canvas.shape[1] - fw) // 2)
        y = (th + fh) // 2
        cv2.putText(canvas, txt, (x, y), cv2.FONT_HERSHEY_DUPLEX, fs, 255, int(2 + fs), cv2.LINE_AA)
        t5.append(cv2.Canny(canvas, 40, 120).astype(np.float32))

    for th, fs in [(72, 0.95), (90, 1.15), (108, 1.38), (126, 1.62)]:
        tw = int(th * 1.35)
        canvas = np.zeros((th, max(tw, 90)), dtype=np.uint8)
        txt = "50"
        (fw, fh), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, fs, int(2 + fs))
        x = max(2, (canvas.shape[1] - fw) // 2)
        y = (th + fh) // 2
        cv2.putText(canvas, txt, (x, y), cv2.FONT_HERSHEY_DUPLEX, fs, 255, int(2 + fs), cv2.LINE_AA)
        t50.append(cv2.Canny(canvas, 40, 120).astype(np.float32))

    return t5, t50


def _max_template_ncc(edge_map: np.ndarray, templates: list[np.ndarray]) -> float:
    em = edge_map.astype(np.float32)
    best = 0.0
    for tmpl in templates:
        th, tw = tmpl.shape[:2]
        eh, ew = em.shape[:2]
        if th >= eh or tw >= ew:
            sc = min((eh - 1) / th, (ew - 1) / tw, 1.0) * 0.98
            if sc < 0.35:
                continue
            nt = (max(8, int(tw * sc)), max(8, int(th * sc)))
            t = cv2.resize(tmpl, nt, interpolation=cv2.INTER_AREA)
            th, tw = t.shape[:2]
        else:
            t = tmpl
            th, tw = t.shape[:2]
        if th >= eh or tw >= ew:
            continue
        res = cv2.matchTemplate(em, t, cv2.TM_CCOEFF_NORMED)
        _, mv, _, _ = cv2.minMaxLoc(res)
        best = max(best, float(mv))
    return best


def _euro_digit_evidence(warp_bgr: np.ndarray) -> tuple[float, float, float, float]:
    """
    Returns (score_5, score_50, warp_lap_var, max_raw_used).
    Runs NCC on denomination-heavy strips (Europa large numerals), not the whole warp,
    to cut false positives on uniform skin/orange fills.
    """
    g = cv2.cvtColor(warp_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(g)
    lap_v = float(cv2.Laplacian(g, cv2.CV_64F).var())

    h, w = g.shape[:2]
    strips: list[np.ndarray] = []
    x1 = max(8, int(w * 0.52))
    strips.append(g[:, :x1])
    strips.append(g[:, int(w * 0.12) : int(w * 0.62)])

    t5_list, t50_list = _euro_digit_templates()
    best5, best50 = 0.0, 0.0

    for crop in strips:
        for flip in (False, True):
            gg = cv2.flip(crop, 1) if flip else crop
            for thr_lo, thr_hi in ((30, 100), (45, 130)):
                edges = cv2.Canny(gg, thr_lo, thr_hi).astype(np.float32)
                best5 = max(best5, _max_template_ncc(edges, t5_list))
                best50 = max(best50, _max_template_ncc(edges, t50_list))
                inv = (255 - gg).astype(np.uint8)
                edges_i = cv2.Canny(inv, thr_lo, thr_hi).astype(np.float32)
                best5 = max(best5, _max_template_ncc(edges_i, t5_list))
                best50 = max(best50, _max_template_ncc(edges_i, t50_list))

    return best5, best50, lap_v, max(best5, best50)


def _roi_from_contour(bgr: np.ndarray, contour: np.ndarray) -> np.ndarray:
    x, y, rw, rh = cv2.boundingRect(contour)
    pad = 8
    h, w = bgr.shape[:2]
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(w, x + rw + pad)
    y1 = min(h, y + rh + pad)
    return bgr[y0:y1, x0:x1]


def _aspect_from_quad(quad: np.ndarray | None) -> tuple[float, bool, float, float]:
    """Returns aspect, aspect_ok, quad_area / frame for INR (tall note ~2.15)."""
    if quad is None:
        return 0.0, False, 0.0
    rect = cv2.minAreaRect(quad)
    rw, rh = rect[1]
    if rw <= 0 or rh <= 0:
        return 0.0, False, 0.0
    aspect = max(rw, rh) / min(rw, rh)
    ok = 1.75 <= aspect <= 2.55
    return aspect, ok, cv2.contourArea(quad)


def _aspect_eur(quad: np.ndarray | None) -> tuple[float, bool, float]:
    if quad is None:
        return 0.0, False, 0.0
    rect = cv2.minAreaRect(quad)
    rw, rh = rect[1]
    if rw <= 0 or rh <= 0:
        return 0.0, False, 0.0
    aspect = max(rw, rh) / min(rw, rh)
    ok = 1.52 <= aspect <= 2.22
    return aspect, ok, cv2.contourArea(quad)


def _legitimacy(
    hsv: np.ndarray,
    roi_lap: float,
    roi_edges: float,
    lap_var: float,
    edge_density: float,
    denom: str | None,
    quad: np.ndarray | None,
) -> float:
    roi_lap = roi_lap if quad is not None else float(lap_var)
    roi_edges = roi_edges if quad is not None else float(edge_density)
    sharp_norm = min(1.0, roi_lap / 420.0)
    edge_norm = min(1.0, roi_edges / 0.12)
    sat = float(hsv[:, :, 1].mean()) / 255.0
    legit = 22.0 + 38.0 * sharp_norm + 28.0 * edge_norm + 12.0 * min(1.0, sat * 1.2)
    legit = float(max(0.0, min(100.0, legit)))
    if denom is None:
        legit *= 0.35
    return legit


def _freeze_line(currency: str, denom: str) -> str:
    lines = {
        ("INR", "₹20"): "Twenty Indian Rupees — frame saved from your camera",
        ("EUR", "€5"): "Five Euros — frame saved from your camera",
        ("EUR", "€50"): "Fifty Euros — frame saved from your camera",
    }
    return lines.get((currency, denom), "Note captured from your camera")


def _analyze_inr(small: np.ndarray, hsv: np.ndarray, gray: np.ndarray, sh: int, sw: int, ow: int, oh: int) -> DetectionResult:
    t0 = time.perf_counter()
    lower = np.array([32, 35, 45], dtype=np.uint8)
    upper = np.array([98, 255, 255], dtype=np.uint8)
    note_color = cv2.inRange(hsv, lower, upper)
    note_color = cv2.morphologyEx(note_color, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    note_color = cv2.morphologyEx(note_color, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    green_ratio = float(np.count_nonzero(note_color)) / float(note_color.size)
    quad, quad_area = _largest_quad_mask(gray, note_color)

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(lap.var())
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.count_nonzero(edges)) / float(edges.size)

    aspect, aspect_ok, _ = _aspect_from_quad(quad)

    denom: str | None = None
    confidence = 0.0
    s_green = min(1.0, green_ratio / 0.14)
    s_quad = min(1.0, (quad_area / (sh * sw)) / 0.12) if quad is not None else 0.0
    s_aspect = 1.0 if aspect_ok else max(0.0, 1.0 - abs(aspect - 2.15) / 3.0) if aspect > 0 else 0.3
    score_20 = 0.45 * s_green + 0.35 * s_quad + 0.20 * s_aspect
    if score_20 > 0.42 and green_ratio > 0.045:
        denom = "₹20"
        confidence = float(min(0.99, 0.35 + score_20 * 0.55))

    roi_lap = lap_var
    roi_edges = edge_density
    if quad is not None:
        roi = _roi_from_contour(small, quad)
        if roi.size > 0:
            g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            roi_lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
            roi_edges = float(np.count_nonzero(cv2.Canny(g, 40, 120))) / float(g.size)

    legit = _legitimacy(hsv, roi_lap, roi_edges, lap_var, edge_density, denom, quad)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    overlay = small.copy()
    status = "NO NOTE LOCK"
    if denom:
        status = "NOTE LOCKED"
        if quad is not None:
            cv2.drawContours(overlay, [quad], -1, (0, 255, 120), 2)
    cv2.putText(
        overlay,
        status,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (40, 220, 40) if denom else (60, 60, 220),
        2,
        cv2.LINE_AA,
    )

    freeze_sub = _freeze_line("INR", denom) if denom else None
    metrics = {
        "processing_ms": round(elapsed_ms, 2),
        "currency": "INR",
        "green_pixel_ratio": round(green_ratio, 4),
        "laplacian_variance": round(roi_lap, 2),
        "edge_density": round(roi_edges, 4),
        "texture_clarity": round(100.0 * min(1.0, roi_lap / 420.0), 1),
        "aspect_ratio": round(aspect, 3) if aspect > 0 else None,
        "aspect_in_note_range": aspect_ok,
        "frame_width": ow,
        "frame_height": oh,
        "status": status,
        "model": "INR: HSV green + geometry (demo)",
    }

    return DetectionResult(denom, confidence, legit, metrics, overlay, freeze_sub)


def _analyze_eur(small: np.ndarray, hsv: np.ndarray, gray: np.ndarray, sh: int, sw: int, ow: int, oh: int) -> DetectionResult:
    t0 = time.perf_counter()
    lo_o = np.array([4, 50, 50], dtype=np.uint8)
    hi_o = np.array([28, 255, 255], dtype=np.uint8)
    mask_o = cv2.inRange(hsv, lo_o, hi_o)
    mask_o = cv2.morphologyEx(mask_o, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    mask_o = cv2.morphologyEx(mask_o, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    lo_c = np.array([35, 22, 38], dtype=np.uint8)
    hi_c = np.array([100, 255, 255], dtype=np.uint8)
    mask_c = cv2.inRange(hsv, lo_c, hi_c)
    mask_c = cv2.morphologyEx(mask_c, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    mask_c = cv2.morphologyEx(mask_c, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    mask_union = cv2.bitwise_or(mask_o, mask_c)
    mask_union = cv2.morphologyEx(mask_union, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))

    orange_ratio = float(np.count_nonzero(mask_o)) / float(mask_o.size)
    cool_ratio = float(np.count_nonzero(mask_c)) / float(mask_c.size)

    quad, quad_area, quad_solidity = _best_eur_note_quad(gray, mask_union)
    asp, asp_ok, _ = _aspect_eur(quad)

    warp = _warp_quad(small, quad, _EUR_WARP_W, _EUR_WARP_H) if quad is not None else None
    digit5 = digit50 = warp_lap = digit_max = 0.0
    digit_pass = False
    texture_pass = False
    if warp is not None and warp.size > 0:
        digit5, digit50, warp_lap, digit_max = _euro_digit_evidence(warp)
        texture_pass = warp_lap >= _WARP_TEXTURE_MIN
        digit_pass = digit_max >= _DIGIT_MIN_WEAK and texture_pass

    # Warm unless cool is clearly ahead (stops a warm-biased €50 from flipping to €5 on mild WB noise).
    if orange_ratio >= cool_ratio - 0.03:
        hue_mode = "cool" if cool_ratio > orange_ratio + 0.03 else "warm"
    elif cool_ratio >= orange_ratio - 0.03:
        hue_mode = "cool"
    else:
        hue_mode = "none"
    warm_50 = hue_mode == "warm"
    cool_5 = hue_mode == "cool"

    denom: str | None = None
    confidence = 0.0
    winner: str | None = None

    orange_cool_gap = float(orange_ratio - cool_ratio)
    cool_orange_gap = float(cool_ratio - orange_ratio)

    if quad is not None and warp is not None and texture_pass and digit_max >= _DIGIT_MIN_WEAK:
        # Colour margin kills face/orange-fill false positives; digits must match in note strips.
        if warm_50 and not cool_5:
            if digit50 >= _DIGIT_MIN_STRONG and digit50 >= digit5 * 0.92:
                winner = "50"
            elif (
                orange_cool_gap >= 0.01
                and digit_max >= 0.195
                and digit50 >= 0.162
                and digit5 <= digit50 * 1.06
            ):
                winner = "50"
            elif (
                orange_cool_gap >= -0.03
                and digit_max >= 0.195
                and digit50 >= 0.145
                and digit5 <= digit50 * 1.28
                and digit5 - digit50 <= 0.092
                and digit5 <= digit50 + 0.055
                and digit50 + digit5 >= 0.348
            ):
                winner = "50"
        elif cool_5 and not warm_50 and orange_ratio < 0.24:
            if digit5 >= _DIGIT_MIN_STRONG and digit5 > digit50 * 1.05:
                winner = "5"
            elif (
                cool_orange_gap >= 0.01
                and digit_max >= 0.195
                and digit5 >= 0.162
                and digit50 <= digit5 * 1.06
            ):
                winner = "5"
            elif (
                cool_orange_gap >= -0.03
                and digit_max >= 0.195
                and digit5 >= 0.145
                and digit50 <= digit5 * 1.28
                and digit50 - digit5 <= 0.092
                and digit50 <= digit5 + 0.055
                and digit50 + digit5 >= 0.348
            ):
                winner = "5"

    s_quad = min(1.0, (quad_area / (sh * sw)) / 0.11) if quad is not None else 0.0
    s_asp = 1.0 if asp_ok else max(0.0, 1.0 - abs(asp - 1.9) / 2.2) if asp > 0 else 0.0

    if winner == "50":
        denom = "€50"
        color_s = min(1.0, orange_ratio / 0.09)
        conf_raw = 0.34 + 0.32 * min(1.0, max(digit50, digit5 * 0.85) / 0.48) + 0.18 * color_s + 0.16 * s_quad
        confidence = float(min(0.97, max(0.42, conf_raw)))
    elif winner == "5":
        denom = "€5"
        color_s = min(1.0, cool_ratio / 0.10)
        conf_raw = 0.34 + 0.32 * min(1.0, max(digit5, digit50 * 0.85) / 0.48) + 0.18 * color_s + 0.16 * s_quad
        confidence = float(min(0.97, max(0.42, conf_raw)))

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(lap.var())
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.count_nonzero(edges)) / float(edges.size)

    roi_lap = lap_var
    roi_edges = edge_density
    if quad is not None:
        roi = _roi_from_contour(small, quad)
        if roi.size > 0:
            g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            roi_lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
            roi_edges = float(np.count_nonzero(cv2.Canny(g, 40, 120))) / float(g.size)

    legit = _legitimacy(hsv, roi_lap, roi_edges, lap_var, edge_density, denom, quad)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    overlay = small.copy()
    status = "NO NOTE LOCK"
    if denom:
        status = "NOTE LOCKED"
        if quad is not None:
            col = (60, 180, 255) if denom == "€50" else (180, 255, 120)
            cv2.drawContours(overlay, [quad], -1, col, 2)
    hint = "SHOW NUMERAL"
    if quad is None:
        hint = "NO FLAT NOTE"
    elif not texture_pass:
        hint = "MORE TEXTURE"
    elif digit_max < _DIGIT_MIN_WEAK:
        hint = "NUMERAL UNCLEAR"
    cv2.putText(overlay, hint, (12, overlay.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 255), 1, cv2.LINE_AA)

    cv2.putText(
        overlay,
        status,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (40, 220, 40) if denom else (60, 60, 220),
        2,
        cv2.LINE_AA,
    )

    freeze_sub = _freeze_line("EUR", denom) if denom else None
    metrics = {
        "processing_ms": round(elapsed_ms, 2),
        "currency": "EUR",
        "euro_orange_ratio": round(orange_ratio, 4),
        "euro_cool_ratio": round(cool_ratio, 4),
        "orange_minus_cool": round(orange_cool_gap, 4),
        "cool_minus_orange": round(cool_orange_gap, 4),
        "digit_score_5": round(digit5, 3),
        "digit_score_50": round(digit50, 3),
        "digit_max": round(digit_max, 3),
        "warp_texture": round(warp_lap, 1),
        "digit_gate_ok": bool(digit_pass),
        "quad_solidity": round(quad_solidity, 3) if quad is not None else None,
        "laplacian_variance": round(roi_lap, 2),
        "edge_density": round(roi_edges, 4),
        "texture_clarity": round(100.0 * min(1.0, roi_lap / 420.0), 1),
        "aspect_ratio": round(asp, 3) if asp > 0 else None,
        "aspect_in_note_range": asp_ok,
        "frame_width": ow,
        "frame_height": oh,
        "status": status,
        "model": "EUR: strict quad + warp strips + digit NCC + hue margin (demo)",
    }

    return DetectionResult(denom, confidence, legit, metrics, overlay, freeze_sub)


def analyze_frame(bgr: np.ndarray, currency: str = "INR") -> DetectionResult:
    if bgr is None or bgr.size == 0:
        return DetectionResult(None, 0.0, 0.0, {"error": "empty_frame"})

    cur = (currency or "INR").upper()
    if cur not in CURRENCIES:
        cur = "INR"

    h, w = bgr.shape[:2]
    scale = min(1.0, 720.0 / max(h, w))
    if scale < 1.0:
        small = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = bgr
    sh, sw = small.shape[:2]
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    if cur == "EUR":
        return _analyze_eur(small, hsv, gray, sh, sw, w, h)
    return _analyze_inr(small, hsv, gray, sh, sw, w, h)


def overlay_to_jpeg_bytes(overlay_bgr: np.ndarray, quality: int = 82) -> bytes:
    ok, buf = cv2.imencode(".jpg", overlay_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return buf.tobytes()
