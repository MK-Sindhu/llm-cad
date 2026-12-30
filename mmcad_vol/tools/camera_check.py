"""Per-model check that MM-CAD's render camera is the recovered one: fixed iso direction (az 45, el 35.26), perspective,
camera distance searched over a few multiples of the bbox diagonal, framing from the silhouette bbox. Writes
uid, iou, dist per model; IoU >= 0.98 means face-id images (pixel masks per feature) can be produced for that render.

Usage: python tools/camera_check.py --uid-file out/sample/uids.txt --out out/sample/camera.csv [--jobs 16]
"""
import argparse, csv, os, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_engine"))
from guard import cap, guarded
from fit_camera import silhouette_fit
from removal_volumes import load
from feature_volumes import face_mesh

AZ, EL = 45.0, 35.26
DISTS = (1.6, 1.75, 1.9, 2.05, 2.25)


def one(args):
    uid, step, img = args
    r = dict(uid=uid, iou="", dist="", error="")
    try:
        im = np.asarray(Image.open(img).convert("RGB")).astype(int)
        mask = im.min(axis=2) < 245
        _, faces, _, _ = load(step)
        m, _ = face_mesh(faces)
        V, F = np.asarray(m.vertices), np.asarray(m.faces)
        diag = float(np.linalg.norm(V.max(0) - V.min(0)))
        best = max((silhouette_fit(V, F, mask, AZ, EL, coarse=False, dist=d * diag)[2], d) for d in DISTS)
        r.update(iou=round(best[0], 4), dist=best[1])
    except Exception as e:
        r["error"] = f"{type(e).__name__}: {e}"[:200]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uid-file", required=True)
    ap.add_argument("--step", default="data/step")
    ap.add_argument("--images", default="data/raw/mm_views/renders_iso1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    uids = [l.strip() for l in open(a.uid_file) if l.strip()]
    todo = [(u, os.path.join(a.step, f"{u}.step"), os.path.join(a.images, f"{u}.png")) for u in uids
            if os.path.exists(os.path.join(a.images, f"{u}.png"))]
    print(f"{len(uids)} models, {len(todo)} with an iso1 render", flush=True)
    with Pool(a.jobs, maxtasksperchild=50, initializer=cap) as p, open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["uid", "iou", "dist", "error"]); w.writeheader()
        for i, r in enumerate(guarded(p, one, todo, 600 + 300), 1):
            w.writerow(r); f.flush()
            if i % 250 == 0:
                print(f"  {i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
