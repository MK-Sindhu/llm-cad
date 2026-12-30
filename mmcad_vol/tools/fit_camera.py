"""Recover the MM-CAD render camera for a model by silhouette fitting (feasibility probe).

Mesh from the STEP (OpenCascade tessellation), orthographic projection for a view direction (azimuth, elevation),
scale + shift fitted by matching silhouette bounding boxes, scored by silhouette IoU against the render
(background = near-white pixels). Grid search over azimuth/elevation, then local refinement.

Usage: python tools/fit_camera.py --uids 84 1012 --view renders_iso1 --images data/raw/mm_views/mmcad_b/ex
"""
import argparse, math, os, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_engine"))
from removal_volumes import load
from feature_volumes import face_mesh

W = 512


def rot(az, el):
    """Camera basis for a view from direction (az, el) in degrees, Z up: rows = right, up, towards-camera."""
    a, e = math.radians(az), math.radians(el)
    d = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])      # towards camera
    r = np.cross([0, 0, 1], d); r /= np.linalg.norm(r); u = np.cross(d, r)
    return np.stack([r, u, d])


def project(V, R, c, dist):
    """Camera looking at c from c + dist * d (d = R[2]); dist = inf -> orthographic. Returns image-plane x, y, depth."""
    P = (V - c) @ R.T
    if not np.isfinite(dist):
        return P[:, 0], P[:, 1], P[:, 2]
    w = dist - P[:, 2]                      # distance along the view axis
    return P[:, 0] * dist / w, P[:, 1] * dist / w, -w


def raster(V, F, R, s, t, c=None, dist=np.inf):
    """Silhouette + per-pixel triangle id (z-buffer) at 512x512; t = pixel shift, s = px per unit."""
    c = V.mean(0) if c is None else c
    X, Y, z = project(V, R, c, dist)
    x = X * s + t[0]; y = -Y * s + t[1]
    ids = -np.ones((W, W), int); zb = np.full((W, W), -np.inf)
    for k, (i, j, l) in enumerate(F):
        xs, ys = np.array([x[i], x[j], x[l]]), np.array([y[i], y[j], y[l]])
        x0, x1 = max(int(xs.min()), 0), min(int(xs.max()) + 1, W - 1)
        y0, y1 = max(int(ys.min()), 0), min(int(ys.max()) + 1, W - 1)
        if x0 > x1 or y0 > y1:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(d) < 1e-12:
            continue
        w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / d
        w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / d
        w2 = 1 - w0 - w1
        m = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not m.any():
            continue
        zz = w0 * z[i] + w1 * z[j] + w2 * z[l]
        sub = zb[y0:y1 + 1, x0:x1 + 1]; si = ids[y0:y1 + 1, x0:x1 + 1]
        upd = m & (zz > sub)
        sub[upd] = zz[upd]; si[upd] = k
    return ids


def silhouette_fit(V, F, mask, az, el, coarse=True, dist=np.inf):
    R = rot(az, el)
    c = 0.5 * (V.min(0) + V.max(0))
    X, Y, _ = project(V, R, c, dist)
    P = np.stack([X, Y], 1)
    ys, xs = np.where(mask)
    bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    pw, ph = np.ptp(P[:, 0]), np.ptp(P[:, 1])
    s = 0.5 * (bw / pw + bh / ph)
    t = np.array([xs.min() - P[:, 0].min() * s, ys.min() + P[:, 1].max() * s])
    if coarse:   # cheap: projected vertices splatted as a proxy silhouette
        return s, t, None
    ids = raster(V, F, R, s, t, c, dist)
    sil = ids >= 0
    return s, t, float((sil & mask).sum() / max((sil | mask).sum(), 1)), ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uids", nargs="+")
    ap.add_argument("--view", default="renders_iso1")
    ap.add_argument("--images", default="data/raw/mm_views/mmcad_b/ex")
    ap.add_argument("--step", default="data/step")
    a = ap.parse_args()
    for u in a.uids:
        img = np.asarray(Image.open(os.path.join(a.images, f"{a.view}_{u}.png")).convert("RGB")).astype(int)
        mask = img.min(axis=2) < 245
        shape, faces, solids, diag = load(os.path.join(a.step, f"{u}.step"))
        m, fid = face_mesh(faces)
        V, F = np.asarray(m.vertices), np.asarray(m.faces)
        best = []
        for az in range(0, 360, 15):
            for el in (15, 20, 25, 30, 35.26, 40, 45, 60):
                s, t, iou, _ = silhouette_fit(V, F, mask, az, el, coarse=False)
                best.append((iou, az, el))
        best.sort(reverse=True)
        iou, az, el = best[0]
        for step in (5, 2, 1, 0.5):          # local refinement
            cand = [(az + da, el + de) for da in (-step, 0, step) for de in (-step, 0, step)]
            sc = [(silhouette_fit(V, F, mask, x, y, coarse=False)[2], x, y) for x, y in cand]
            iou, az, el = max(sc)
        diag = float(np.linalg.norm(V.max(0) - V.min(0)))
        # perspective: camera distance in units of the bbox diagonal, refined jointly with az / el
        from scipy.optimize import minimize
        f = lambda x: 1 - silhouette_fit(V, F, mask, x[0], x[1], coarse=False, dist=x[2] * diag)[2]
        res = min((minimize(f, [az, el, d0], method="Nelder-Mead",
                            options=dict(xatol=0.05, fatol=1e-4, maxiter=120, initial_simplex=[[az, el, d0], [az + 3, el, d0],
                                                                                              [az, el + 3, d0], [az, el, d0 * 1.5]]))
                   for d0 in (1.5, 3.0)), key=lambda r: r.fun)
        az, el, dd = res.x
        s, t, iou, ids = silhouette_fit(V, F, mask, az, el, coarse=False, dist=dd * diag)
        print(f"   perspective: distance = {dd:.2f} x bbox diagonal")
        print(f"{u} {a.view}: az={az:.1f} el={el:.2f} scale={s:.2f}px/unit shift=({t[0]:.1f},{t[1]:.1f}) IoU={iou:.4f}"
              f"  top-3 coarse: {[(round(b[0], 3), b[1], b[2]) for b in best[:3]]}")
        lab = np.where(ids >= 0, fid[np.clip(ids, 0, None)], -1)
        rng = np.random.default_rng(0); pal = rng.integers(40, 230, (lab.max() + 2, 3))
        over = (0.5 * img + 0.5 * np.where(lab[..., None] >= 0, pal[lab], 255)).astype(np.uint8)
        Image.fromarray(over).save(f"/tmp/claude-1000/s/008710346656/scratchpad/cam_{a.view}_{u}.png")


if __name__ == "__main__":
    main()
