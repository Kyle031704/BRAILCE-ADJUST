"""
Braille grid reader: reads the aimed line on pages with handwriting, dirt or holes.

Two ideas make it tolerant of a messy page:
- A dot candidate must look like an embossed dot (bright cap with a shadow, all shadows
  on the same side) or, for printed Braille, like an isolated round dark spot. Pen
  strokes have neither shape. Thresholds follow the page noise, so dim light works.
- The whole line is fitted at once to the Braille lattice (three rows, pairs of columns).
  Marks that are off the lattice are ignored. Row slope and column lean are fitted
  separately because a tilted page shears the lattice; one rotation cannot describe it.

It answers only when the fit is convincing; otherwise it returns None and OBREngine's
older detectors decide.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

Cands = Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]  # (N,2) positions, strengths, [shadow depth, cap/shadow ratio]

MAX_CANDIDATES = 80
CENTER_BAND = 0.17  # the line's middle row lies within this share of the frame centre
LETTERS = {
    "100000", "110000", "100100", "100110", "100010", "110100", "110110", "110010", "010100",
    "010110", "101000", "111000", "101100", "101110", "101010", "111100", "111110", "111010",
    "011100", "011110", "101001", "111001", "010111", "101101", "101111", "101011",
}
RATIOS = np.arange(2.15, 3.01, 0.05)  # cell pitch / dot pitch
SIGNS = {"001111", "000001"}  # number sign, capital sign
_VALID_CODE = np.array([("".join("1" if c >> i & 1 else "0" for i in range(6)) in LETTERS | SIGNS)
                        for c in range(64)])
INK_PAGE_DARKNESS = 75.0
QUICK_RMS = 0.06
MIN_INLIERS = 0.35


def _peaks(resp: np.ndarray, thr: float, radius: int) -> Tuple[np.ndarray, np.ndarray]:
    k = 2 * radius + 1
    top = cv2.dilate(resp, np.ones((k, k), np.uint8))
    ys, xs = np.nonzero((resp >= top) & (resp > thr))
    s = resp[ys, xs]
    order = np.argsort(-s)[:MAX_CANDIDATES]
    return np.stack([xs[order], ys[order]], axis=1).astype(np.float64), s[order].astype(np.float64)


def _background_diff(gray: np.ndarray) -> np.ndarray:
    """Page-relative brightness (light falloff removed), mean level scaled to 128."""
    k = max(31, (min(gray.shape[:2]) // 8) | 1)
    bg = np.maximum(cv2.medianBlur(gray, k).astype(np.float32), 12.0)
    return (gray.astype(np.float32) - bg) * (128.0 / bg)


def _noise(m: np.ndarray) -> float:
    return 1.4826 * float(np.median(np.abs(m - np.median(m))))


def _shift(m: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """m sampled at (x+dx, y+dy)."""
    h, w = m.shape
    return cv2.warpAffine(m, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def embossed_candidates(diff: np.ndarray, sigma: float) -> List[Cands]:
    """Bright cap + dark shadow at a fixed offset, for the most likely light directions."""
    m = cv2.GaussianBlur(diff, (0, 0), sigma)
    thr = max(1.2, 3.0 * _noise(m))
    wide = cv2.GaussianBlur(diff, (0, 0), 1.4 * sigma)
    found = []
    for i in range(8):
        a = i * math.pi / 4.0
        dark = -_shift(m, 2.4 * sigma * math.cos(a), 2.4 * sigma * math.sin(a))
        resp = np.where((m > 0) & (dark > 0), np.sqrt(np.maximum(m, 0) * np.maximum(dark, 0)), 0).astype(np.float32)
        pts, s = _peaks(resp, thr, max(2, int(round(1.8 * sigma))))
        if len(s) >= 4:
            depth = -_shift(wide, 3.36 * sigma * math.cos(a), 3.36 * sigma * math.sin(a))
            at = pts[:, 1].astype(int), pts[:, 0].astype(int)
            depth = np.stack([depth[at], m[at] / np.maximum(dark[at], 1e-3)], 1)
            found.append((float(np.sort(s)[::-1][:20].sum()), (pts, s, depth)))
    found.sort(key=lambda t: -t[0])
    return [c for _, c in found[:2]]


def ink_candidates(diff: np.ndarray, sigma: float) -> Cands:
    """Round dark spots: darker than the surroundings in EVERY direction (a stroke is not)."""
    m = cv2.GaussianBlur(diff, (0, 0), sigma)
    r = 3.4 * sigma
    worst = None
    for i in range(8):
        a = i * math.pi / 4.0
        step = _shift(m, r * math.cos(a), r * math.sin(a)) - m
        worst = step if worst is None else np.minimum(worst, step)
    pts, s = _peaks(worst.astype(np.float32), max(12.0, 6.0 * _noise(m)), max(2, int(round(1.8 * sigma))))
    return pts, s, None


def ink_blob_candidates(diff: np.ndarray, h: int) -> Tuple[Cands, float]:
    """
    Solid round dark dots (printed / swell-paper Braille), and the sigma that suits them.

    ink_candidates() wants a dot darker than the paper all around it; swell-paper dots are
    so large (about 0.8 of the dot pitch) that a neighbouring dot sits inside that ring, so
    only isolated dots were found and no letter could be built. Here the dark areas are
    taken whole and every dot is found as a centre of thickness (distance-transform peak)
    of the common dot radius, so dots that touch ("r", "t", "v") are still separate dots.
    Pen strokes are thinner than a dot and a printed "o" is hollow, so neither has such
    a centre.
    """
    empty = (np.zeros((0, 2)), np.zeros(0), None)
    m = cv2.GaussianBlur(diff, (0, 0), 1.0)
    thr = max(18.0, 5.0 * _noise(m))
    mask = (m < -thr).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return empty, 2.0
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    # Typical dot radius from the round, solid, single-dot components
    radii = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < 6 or bw < 3 or bh < 3:
            continue
        if max(bw, bh) <= 1.4 * min(bw, bh) and area >= 0.6 * bw * bh:
            radii.append(float(dt[y:y + bh, x:x + bw].max()))
    if len(radii) < 5:
        return empty, 2.0
    r = float(np.median(radii))
    if r < 1.5:
        return empty, 2.0
    k = max(3, int(round(1.2 * r)) | 1)
    top = cv2.dilate(dt, np.ones((k, k), np.uint8))
    ys, xs = np.nonzero((dt >= top) & (dt >= 0.65 * r) & (dt <= 1.6 * r))
    if len(xs) < 5:
        return empty, 2.0
    # Merge plateau pixels of one dot (a flat top gives several equal maxima): touching
    # maxima are one peak. A long ridge of maxima is the middle of a drawn line (box
    # border, number line), not a dot; thousands of ridge pixels also made this slow.
    peak = ((dt >= top) & (dt >= 0.65 * r) & (dt <= 1.6 * r)).astype(np.uint8)
    pn, _, pstats, pcent = cv2.connectedComponentsWithStats(peak, connectivity=8)
    cand = [(float(pcent[i][0]), float(pcent[i][1])) for i in range(1, pn)
            if max(int(pstats[i][2]), int(pstats[i][3])) <= 2.0 * r + 2]
    if len(cand) < 5:
        return empty, 2.0
    q = np.round(np.array(cand)).astype(int)
    q = q[np.argsort(-dt[q[:, 1], q[:, 0]], kind="stable")]
    alive = np.ones(len(q), bool)
    for i in range(len(q)):  # strongest first; drop weaker peaks of the same dot
        if alive[i]:
            near = ((q[i + 1:, 0] - q[i, 0]) ** 2 + (q[i + 1:, 1] - q[i, 1]) ** 2) <= (1.2 * r) ** 2
            alive[i + 1:] &= ~near
    p = q[alive].astype(np.float64)
    if len(p) < 5:
        return empty, 2.0
    s = np.array([float(-m[int(y), int(x)]) * float(dt[int(y), int(x)]) for x, y in p])
    # Keep the dots nearest the aimed line when the page is crowded
    order = np.argsort(np.abs(p[:, 1] - h / 2.0))[:4 * MAX_CANDIDATES]
    return (p[order], s[order], None), max(1.0, 4.0 * r / 10.5)


def is_ink_page(gray: np.ndarray) -> bool:
    """
    Solid black dots (printed / swell-paper Braille) rather than embossed ones?
    Black dots are far darker than the page (about -90 of 128); the shadow of an embossed
    dot or a pencil mark is not (-40 to -65). Takes about 0.1 s, so the scanner can start
    with the right reader instead of spending its time limit on the wrong one.
    """
    if cv2 is None or gray is None or min(gray.shape[:2]) < 120:
        return False
    scale = min(1.0, 640.0 / max(gray.shape[:2]))
    g = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    diff = _background_diff(g)
    (pts, s, _), _ = ink_blob_candidates(diff, g.shape[0])
    if len(s) < 8:
        return False
    m = cv2.GaussianBlur(diff, (0, 0), 1.0)
    dark = np.array([-m[int(y), int(x)] for x, y in pts])
    return float(np.median(dark)) >= INK_PAGE_DARKNESS


def _fit_rows(pts: np.ndarray, w: np.ndarray, h: int, cx: float,
              pitch_range: Optional[Tuple[float, float]] = None) -> List[Tuple[float, float, float, float]]:
    """Best (score, pitch, slope, y0) hypotheses for three parallel dot rows near the centre.
    pitch_range limits the dot pitch when the dot size is known (solid ink blobs)."""
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.hypot(diff[..., 0], diff[..., 1])
    axis = np.minimum(np.abs(diff[..., 0]), np.abs(diff[..., 1])) < 0.3 * dist
    near = dist[axis & (dist > 7) & (dist < 60)]
    if len(near) < 4:
        return []
    pitches = np.array([7.5 * 1.05 ** i for i in range(42)])
    if pitch_range is not None:
        pitches = pitches[(pitches >= pitch_range[0]) & (pitches <= pitch_range[1])]
        if not len(pitches):
            return []
    votes = np.array([np.sum(np.abs(near - p) < 0.07 * p) / math.sqrt(p) for p in pitches])
    pitches = pitches[np.argsort(-votes)[:8]]
    out = []
    for slope in np.tan(np.radians(np.arange(-14, 14.1, 1.75))):
        v = pts[:, 1] - slope * (pts[:, 0] - cx)
        for p in pitches:
            sel = np.abs(v - h / 2.0) < CENTER_BAND * h + 2.2 * p
            if sel.sum() < 4:
                continue
            vs, ws = v[sel], w[sel]
            y0 = np.concatenate([vs, vs - p, vs - 2 * p])
            y0 = np.unique(np.round(y0[np.abs(y0 + p - h / 2.0) <= CENTER_BAND * h] * 2) / 2)
            if not len(y0):
                continue
            t = (vs[None, :] - y0[:, None]) / p
            r = np.abs(t - np.clip(np.round(t), 0, 2))
            fit = np.clip(1.0 - (r / 0.27) ** 2, 0, None)
            band = (t > -0.8) & (t < 2.8)
            sc = (fit * ws).sum(1) - 0.5 * (((fit <= 0) & band) * ws).sum(1)
            for j in np.argsort(-sc)[:2]:
                if sc[j] > 2.0:
                    out.append((float(sc[j]), float(p), float(slope), float(y0[j])))
    out.sort(reverse=True)
    keep: List[Tuple[float, float, float, float]] = []
    for c in out:
        if all(abs(c[1] / k[1] - 1) > 0.04 or abs(c[2] - k[2]) > 0.02 or abs(c[3] - k[3]) > 0.3 * c[1] for k in keep):
            keep.append(c)
        if len(keep) >= 24:
            break
    return keep


def _read_cells(u, v, p, y0, x0, pc, pcol):
    k = np.floor((u - x0 + 0.5 * (pc - pcol)) / pc).astype(int)
    rem = u - x0 - k * pc
    col = (rem > 0.5 * pcol).astype(int)
    row = np.clip(np.round((v - y0) / p), 0, 2).astype(int)
    ex = (rem - col * pcol) / p
    ey = (v - y0 - row * p) / p
    return k, col, row, ex, ey


def _runs(ks: List[int], gap: int) -> List[List[int]]:
    runs: List[List[int]] = []
    for c in ks:
        if runs and c - runs[-1][-1] <= gap:
            runs[-1].append(c)
        else:
            runs.append([c])
    return runs


def _refine_curved(x, y, w, cx, par):
    """
    Let the fitted line bend (paper that is not flat, perspective): y and the cell spacing
    get a quadratic term. Starts from the middle of the matched dots and grows outward, so
    each new cell is predicted from its neighbours.
    """
    sl, lean, pp, yy, x0, pc, pcol = par
    u = x + lean * (y - sl * (x - cx) - yy - pp)
    _, _, _, ex, ey = _read_cells(u, y - sl * (x - cx), pp, yy, x0, pc, pcol)
    inl = np.hypot(ex, ey) < 0.27
    qx = qy = 0.0
    if inl.sum() < 5:
        return par, (qx, qy, cx)
    mid = float(np.median(x[inl]))
    limit = 1.0 / (60.0 * pp)  # bend at 10 cells from the middle stays below ~10 dot pitches
    last = None
    for _ in range(10):
        dx = x - mid
        v = y - sl * (x - cx) - qy * dx * dx
        u = x + lean * (v - yy - pp) - qx * dx * dx
        k, col, row, ex, ey = _read_cells(u, v, pp, yy, x0, pc, pcol)
        ok = np.hypot(ex, ey) < 0.30
        if ok.sum() < 5:
            break
        # grow only from dots connected to the middle by gaps of at most 1.7 cells
        xs = np.sort(x[ok])
        c = int(np.argmin(np.abs(xs - mid)))
        lo = hi = c
        while lo > 0 and xs[lo] - xs[lo - 1] < 1.7 * pc:
            lo -= 1
        while hi < len(xs) - 1 and xs[hi + 1] - xs[hi] < 1.7 * pc:
            hi += 1
        ok &= (x >= xs[lo]) & (x <= xs[hi])
        key = ok.tobytes() + k[ok].tobytes()
        if ok.sum() < 5 or key == last:
            break
        last = key
        sw = np.sqrt(w[ok])
        one, d2 = np.ones(int(ok.sum())), dx[ok] ** 2
        unit = limit * 0.5
        a = np.stack([one, k[ok], col[ok], -(row[ok] - 1.0), d2 * unit], 1) * sw[:, None]
        a = np.vstack([a, [[0, 0.5, 0, 0, 0], [0, 0, 1.0, 0, 0], [0, 0, 0, 1.0, 0], [0, 0, 0, 0, 0.4 * pp]]])
        b = np.linalg.lstsq(a, np.concatenate([x[ok] * sw, [0.5 * pc, pcol, lean * pp, 0.0]]), rcond=None)[0]
        a = np.stack([one, row[ok], x[ok] - cx, d2 * unit], 1) * sw[:, None]
        a = np.vstack([a, [[0, 1.0, 0, 0], [0, 0, 5.0, 0], [0, 0, 0, 0.2 * pp]]])
        e = np.linalg.lstsq(a, np.concatenate([y[ok] * sw, [pp, 5.0 * sl, 0.0]]), rcond=None)[0]
        if not (0.8 * pp < b[2] < 1.2 * pp and 1.9 * pp < b[1] < 3.3 * pp and 0.85 * pp < e[1] < 1.15 * pp):
            break
        x0, pc, pcol = float(b[0]), float(b[1]), float(b[2])
        yy, pp, sl = float(e[0]), float(e[1]), float(e[2])
        lean = float(np.clip(b[3] / pp, -0.25, 0.25))
        qx, qy = float(np.clip(b[4] * unit, -limit, limit)), float(np.clip(e[3] * unit, -limit, limit))
    return (sl, lean, pp, yy, x0, pc, pcol), (qx, qy, mid)


def _rephase_groups(u, v, w, pp, yy, x0, pc, pcol, read):
    """
    Let every group of cells (a word, or a label in its own box on a diagram) find its own
    cell phase. On a page written line by line all words share one lattice, but labels
    placed one by one (number line, map legend) are not a whole number of cells apart, so
    one lattice reads the second box shifted by a column ("#c" -> "la").
    Groups are split at gaps wider than any gap inside a word.
    """
    k, col, row, ex, ey = read
    t = (v - yy) / pp
    on_row = (np.abs(t - np.clip(np.round(t), 0, 2)) < 0.30) & (t > -0.8) & (t < 2.8)
    idx = np.nonzero(on_row)[0]
    if len(idx) < 2:
        return None
    # Quick exit (most pages): the shared lattice already explains the line well
    err0 = np.hypot(ex[idx], ey[idx])
    inl0 = err0 < 0.27
    if inl0.mean() < MIN_INLIERS:
        return None  # a wrong pitch / lean guess: re-phasing its groups only costs time
    if inl0.mean() >= 0.9 and float(np.sqrt(np.mean(err0[inl0] ** 2))) < QUICK_RMS:
        cells0: Dict[int, List[int]] = {}
        for a, b, c in zip(k[idx][inl0], col[idx][inl0], row[idx][inl0]):
            cells0.setdefault(int(a), [0] * 6)[int(b) * 3 + int(c)] = 1
        if all("".join(map(str, c)) in LETTERS or "".join(map(str, c)) in SIGNS for c in cells0.values()):
            return None
    idx = idx[np.argsort(u[idx])]
    split = (2.0 * pc - pcol) - 0.35 * pp  # narrowest blank cell between two words
    groups = [[idx[0]]]
    for a, b in zip(idx[:-1], idx[1:]):
        if u[b] - u[a] > split:
            groups.append([])
        groups[-1].append(b)
    if len(groups) < 2:
        return None
    k, col, row, ex, ey = (np.array(a, copy=True) for a in (k, col, row, ex, ey))
    medw = float(np.median(w[idx]))
    changed = False
    for g in groups:
        g = np.array(g)
        # Every candidate phase at once: each dot as a left or a right column
        ds = np.array(sorted({0.0} | {float(((u[j] - c * pcol - x0 + 0.5 * pc) % pc) - 0.5 * pc)
                                      for j in g for c in (0, 1)}, key=abs))
        ug, vg, wg = u[g][None, :], v[g][None, :], w[g][None, :]
        org = x0 + ds[:, None]
        kk = np.floor((ug - org + 0.5 * (pc - pcol)) / pc).astype(int)
        rem = ug - org - kk * pc
        cc = (rem > 0.5 * pcol).astype(int)
        rr = np.broadcast_to(np.clip(np.round((vg - yy) / pp), 0, 2).astype(int), kk.shape)
        xx = (rem - cc * pcol) / pp
        yy2 = np.broadcast_to((vg - yy - rr * pp) / pp, kk.shape)
        err = np.hypot(xx, yy2)
        ok = err < 0.27
        sc = (np.clip(1.0 - (err / 0.27) ** 2, 0, None) * wg).sum(1)
        code = np.where(ok, 1 << (cc * 3 + rr), 0)
        kidx = kk - kk.min()
        acc = np.zeros((len(ds), int(kidx.max()) + 1), dtype=np.int64)
        np.bitwise_or.at(acc, (np.repeat(np.arange(len(ds)), kk.shape[1]), kidx.ravel()), code.ravel())
        bad = ((acc > 0) & ~_VALID_CODE[acc]).sum(1)
        sc = sc - bad * medw - 0.05 * medw * np.abs(ds) / pc
        i = int(np.argmax(sc > sc.max() - 1e-9))  # first (smallest shift) of the best
        best = (float(sc[i]), float(ds[i]), kk[i], cc[i], np.array(rr[i]), xx[i], np.array(yy2[i]), int(bad[i]))
        # Only a phase that makes every cell of the group a real cell is trusted; a group
        # cut by the frame edge stays as it was (and is dropped as dirt later).
        if best is None or best[7] > 0:
            continue
        best = best[:7]
        # A label placed on its own also sits a little higher or lower than its neighbours:
        # centre the group on its own dots (at most a third of a dot pitch).
        _, d, kk, cc, rr, xx, yy2 = best
        ok = np.hypot(xx, yy2) < 0.27
        if ok.sum() >= 2:
            d2 = d + float(np.clip(np.median(xx[ok]), -0.2, 0.2)) * pp
            dy = float(np.clip(np.median(yy2[ok]), -0.35, 0.35)) * pp
            r2 = _read_cells(u[g], v[g], pp, yy + dy, x0 + d2, pc, pcol)
            if (np.hypot(r2[3], r2[4]) < 0.27).sum() >= ok.sum():
                d, (kk, cc, rr, xx, yy2) = d2, r2
                if abs(dy) > 0.03 * pp:
                    changed = True
        if d != 0.0:
            changed = True
        k[g], col[g], row[g], ex[g], ey[g] = kk, cc, rr, xx, yy2
    return (k, col, row, ex, ey) if changed else None


def _fit_line(pts, w, shadow, cx, hyp, h) -> List[Dict[str, Any]]:
    _, p, slope, y0 = hyp
    v_all = pts[:, 1] - slope * (pts[:, 0] - cx)
    t = (v_all - y0) / p
    band = (t > -0.8) & (t < 2.8)
    rows = band & (np.abs(t - np.clip(np.round(t), 0, 2)) < 0.30)
    if rows.sum() < 4:
        return []
    x, v, ws = pts[rows, 0], v_all[rows], w[rows]
    best = []
    for lean in np.tan(np.radians(np.arange(-12, 12.1, 4.0))):
        u = x + lean * (v - y0 - p)
        anchors = np.concatenate([u, u - p])
        pcs = RATIOS * p
        ph = (u[None, None, :] - anchors[None, :, None]) % pcs[:, None, None]
        d = np.minimum(np.minimum(ph, np.abs(ph - p)), pcs[:, None, None] - ph) / p
        sc = np.clip(1 - (d / 0.28) ** 2, 0, None) @ ws
        top = np.argmax(sc, axis=1)
        for i, j in enumerate(top):
            best.append((float(sc[i, j]) - 0.15 * abs(RATIOS[i] - 2.5), float(lean), float(pcs[i]), float(anchors[j])))
    best.sort(reverse=True)
    results: Dict[bool, Optional[Dict[str, Any]]] = {False: None, True: None}
    wide = (t > -2.6) & (t < 4.6)  # a curved line leaves the straight band at its ends
    nx, ny, nw = pts[wide, 0], pts[wide, 1], w[wide]
    bx, by, bw = nx, ny, nw
    core = band[wide]
    for _, lean, pc, x0 in best[:5]:
        pcol = p
        par = None
        sl, yy, pp = slope, y0, p
        for _ in range(3):  # refine every lattice parameter on the inliers
            v2 = by - sl * (bx - cx)
            u2 = bx + lean * (v2 - yy - pp)
            k, col, row, ex, ey = _read_cells(u2, v2, pp, yy, x0, pc, pcol)
            inl = core & (np.hypot(ex, ey) < 0.30)
            if inl.sum() < 4:
                break
            par = (sl, lean, pp, yy, x0, pc, pcol)
            one = np.ones(int(inl.sum()))
            sw = np.sqrt(bw[inl])
            # x = x0 + k*pc + col*pcol - lean*(row-1)*p ; y = y0 + row*p + slope*(x-cx)
            # Weak priors hold parameters the line does not determine (e.g. no right column).
            a = np.stack([one, k[inl], col[inl], -(row[inl] - 1.0)], 1) * sw[:, None]
            a = np.vstack([a, [[0, 0.5, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]])
            b = np.concatenate([bx[inl] * sw, [0.5 * pc, pcol, lean * pp]])
            c = np.linalg.lstsq(a, b, rcond=None)[0]
            a = np.stack([one, row[inl], bx[inl] - cx], 1) * sw[:, None]
            a = np.vstack([a, [[0, 1.0, 0], [0, 0, 20.0]]])
            e = np.linalg.lstsq(a, np.concatenate([by[inl] * sw, [pp, 20.0 * sl]]), rcond=None)[0]
            if not (0.8 * p < c[2] < 1.2 * p and 2.0 * p < c[1] < 3.2 * p and 0.85 * p < e[1] < 1.15 * p):
                break
            x0, pc, pcol = float(c[0]), float(c[1]), float(c[2])
            yy, pp, sl = float(e[0]), float(e[1]), float(e[2])
            lean = float(np.clip(c[3] / pp, -0.25, 0.25))
        if par is None:
            continue
        curved = _refine_curved(nx, ny, nw, cx, par)
        fits = [(par, (0.0, 0.0, cx))]
        if abs(curved[1][1]) + abs(curved[1][0]) > 0:
            fits.append(curved)
        for par, (qx, qy, mid) in fits:
            sl, lean, pp, yy, x0, pc, pcol = par
            dx = bx - mid
            v2 = by - sl * (bx - cx) - qy * dx * dx
            u2 = bx + lean * (v2 - yy - pp) - qx * dx * dx
            read = _read_cells(u2, v2, pp, yy, x0, pc, pcol)
            reads = [read]
            rp = _rephase_groups(u2, v2, bw, pp, yy, x0, pc, pcol, read)
            if rp is not None:
                reads.append(rp)
            for ri, (k, col, row, ex, ey) in enumerate(reads):
                err = np.hypot(ex, ey)
                inl = err < 0.27
                if inl.sum() < 4:
                    continue
                med = float(np.median(bw[inl]))
                solid = bw >= 0.40 * med
                if shadow is not None:  # a paper speck may look like a cap but casts a shallow shadow
                    bs = shadow[wide][:, 0]
                    solid &= bs >= 0.50 * float(np.median(bs[inl]))
                inl &= solid
                cells: Dict[int, List[int]] = {}
                strength: Dict[int, float] = {}
                for kk, cc, rr, s in zip(k[inl], col[inl], row[inl], bw[inl]):
                    cells.setdefault(int(kk), [0] * 6)[int(cc) * 3 + int(rr)] = 1
                    strength[int(kk)] = strength.get(int(kk), 0.0) + float(s)
                bits = {kk: "".join(map(str, c)) for kk, c in cells.items()}
                if not bits:
                    continue
                # Keep the main run of cells: marks further than 3 blank cells away are dirt
                main = max(_runs(sorted(bits), 4), key=lambda r: sum(strength[c] for c in r))
                # Isolated non-letter cells at either end (a speck on the grid) are dirt too
                words = _runs(main, 1)
                while len(words) > 1 and not any(bits[c] in LETTERS for c in words[0]):
                    words.pop(0)
                while len(words) > 1 and not any(bits[c] in LETTERS for c in words[-1]):
                    words.pop()
                main = [c for wd in words for c in wd]
                inside = inl & np.isin(k, main)
                outliers = ~inside & (k >= main[0]) & (k <= main[-1]) & solid
                if inside.sum() < 4:
                    continue
                # Rows the fit does not reach belong to neighbouring lines, not to this one
                t2 = (v2 - yy) / pp
                outliers &= (t2 > -0.8) & (t2 < 2.8)
                # Solid unexplained dots right beside the run: the word goes on there, so reading
                # only this part would silently drop letters ("EPEKTO" -> "EKTO").
                beside = ((u2 > x0 + (main[0] - 2.3) * pc) & (u2 < x0 + main[0] * pc - 0.4 * pp)) | (
                    (u2 < x0 + (main[-1] + 3.0) * pc) & (u2 > x0 + main[-1] * pc + pcol + 0.4 * pp))
                cut = int((beside & ~inside & (bw >= 0.6 * med) & (t2 > -1.3) & (t2 < 3.3)).sum())
                good = sum(1 for c in main if bits[c] in LETTERS or bits[c] in SIGNS)
                bad = len(main) - good
                rms = float(np.sqrt(np.mean(err[inside] ** 2)))
                win, wout = float(bw[inside].sum()), float(bw[outliers].sum())
                score = win - wout - 0.8 * cut * med - 1.2 * bad * med - 5.0 * rms * win - 0.02 * abs(yy + pp - h / 2.0) / pp
                score -= 0.25 * med * (len(words) - 1)
                # The plain reading and the per-group reading are kept apart: a higher-scoring
                # per-group reading that then fails the checks must not hide a good plain one.
                if results[ri > 0] is None or score > results[ri > 0]["score"]:
                    results[ri > 0] = {"score": score, "good": good, "bad": bad, "rms": rms, "support": win / (win + wout),
                              "n": int(inside.sum()), "cells": {c: cells[c] for c in main}, "pitch": pp,
                              "words": len(words), "cut": cut,
                              "cap": float(np.median(shadow[wide][inside, 1])) if shadow is not None else 1.0, "curve": (qx, qy, mid), "params": par, "cx": cx, "dots": np.stack([bx[inside], by[inside]], 1)}
    return [r for r in (results[False], results[True]) if r is not None]


def _convincing(r: Dict[str, Any], ink: bool) -> bool:
    if r["n"] < (8 if ink else 5) or r["good"] < 2 or r["bad"] > 0.15 * (r["good"] + r["bad"]):
        return False
    if r["cap"] < 0.25:
        return False  # dark marks without a lit side: ink or handwriting, not embossed dots
    if r["cut"] > (1 if r["n"] >= 8 else 0):
        return False
    if not ink and r["n"] < 10 and (r["support"] < 0.85 or r["rms"] > 0.10 or r["misfit"] > 0.5):
        return False  # few dots: a chance alignment in handwriting must not pass
    return r["rms"] < (0.10 if ink else 0.13) and r["support"] > (0.85 if ink else 0.70)


def _excellent(r: Dict[str, Any]) -> bool:
    """Good enough to stop searching other dot sizes."""
    return r["bad"] == 0 and r["cut"] == 0 and r["n"] >= 6 and r["rms"] < 0.10 and r["support"] > 0.93


def read_center_line(gray: np.ndarray, deadline: Optional[float] = None, ink: bool = False) -> Optional[Dict[str, Any]]:
    """Best convincing lattice fit of the line nearest the frame centre, or None."""
    if cv2 is None or gray is None or min(gray.shape[:2]) < 120:
        return None
    scale = min(1.0, 640.0 / max(gray.shape[:2]))
    g = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    h, w = g.shape[:2]
    diff = _background_diff(g)
    best = None
    sets: List[Tuple[Cands, bool, float]] = []
    pitch_ranges: Dict[int, Tuple[float, float]] = {}
    if ink:
        blobs, blob_sigma = ink_blob_candidates(diff, h)
        sets = [(blobs, True, blob_sigma)] + [(ink_candidates(diff, s), True, s) for s in (1.8, 3.0)]
        # A dot is 0.4-0.9 of the dot pitch wide: bounds the pitch for the blob set
        blob_d = blob_sigma * 10.5 / 2.0
        pitch_ranges = {id(blobs): (blob_d * 1.05, blob_d * 2.8)}
    else:
        for sigma in (1.8, 2.5, 1.3, 3.6):
            sets += [(c, False, sigma) for c in embossed_candidates(diff, sigma)]
    for cand, is_ink, sigma in sets:
        pts, s, shadow = cand
        if len(s) < 5:
            continue
        if deadline is not None and time.monotonic() > deadline:
            break
        ref = float(np.median(np.sort(s)[::-1][:24]))
        wts = np.clip(s / max(ref, 1e-6), 0.0, 1.2)
        for hyp in _fit_rows(pts, wts, h, w / 2.0, pitch_ranges.get(id(cand)))[:5]:
            for r in _fit_line(pts, wts, shadow, w / 2.0, hyp, h):
                # The cap size must suit the pitch (a dot is about half a pitch wide)
                r["misfit"] = abs(math.log(r["pitch"] / sigma / 10.5))
                if not (3.5 <= r["pitch"] / sigma <= 16.0) or not _convincing(r, is_ink):
                    continue
                r["score"] *= 1.0 - 0.3 * min(1.0, r["misfit"])
                if best is None or r["score"] > best["score"]:
                    r["kind"] = "ink" if is_ink else "embossed"
                    r["scale"] = scale
                    best = r
        if best is not None and not is_ink and best["misfit"] < 0.28 and _excellent(best):
            break
    return best
