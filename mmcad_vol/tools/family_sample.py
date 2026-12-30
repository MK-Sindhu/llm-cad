"""Stratified per-family sample for the expensive checks, and the per-family table that combines them.

  python tools/family_sample.py pick   [--n 100 --top 40]   -> out/sample/uids.txt, out/sample/families.csv
  (then run the engines on out/sample/uids.txt: see tools/run_family_sample.sh)
  python tools/family_sample.py report                       -> out/sample/per_family_volumes.csv (+ printed table)

Per family: hole volumes passing all checks; parametric volumes ok (slots/pockets/pads/bosses); modifier volumes ok
(fillets/chamfers, split by fillet/chamfer); pattern units ok; render camera IoU >= 0.98.
"""
import argparse, collections, csv, glob, json, os
import pandas as pd

S = "out/sample"
EXTRA = ["gear", "sprocket", "pulley", "wheel", "impeller", "fan", "spline"]


def pick(a):
    pm = pd.read_parquet("out/family_report/per_model.parquet")
    pm = pm[pm.quiddity == "ok"]
    top = pm[pm.family != "other"].family.value_counts().head(a.top).index.tolist()
    fams = top + [f for f in EXTRA if f in set(pm.family) and f not in top]
    sel = pd.concat([pm[pm.family == f].sample(min(a.n, (pm.family == f).sum()), random_state=0) for f in fams])
    os.makedirs(S, exist_ok=True)
    sel[["uid"]].to_csv(f"{S}/uids.txt", index=False, header=False)
    sel[["uid", "family", "super"]].to_csv(f"{S}/families.csv", index=False)
    print(f"{len(sel)} models from {len(fams)} families -> {S}/uids.txt")


def load_dir(d, key, ok_field="status"):
    """{uid: (n_ok, n_total)} over a list field in per-model JSONs."""
    out = {}
    for p in glob.glob(f"{d}/*.json"):
        x = json.load(open(p))
        items = x.get(key) or []
        out[int(x["uid"])] = (sum(i.get(ok_field) == "ok" for i in items), len(items))
    return out


def report(a):
    fam = pd.read_csv(f"{S}/families.csv")
    rows = []
    holes = load_dir(f"{S}/volumes", "holes")
    par = load_dir(f"{S}/param", "features")
    pats = load_dir(f"{S}/patterns", "patterns")
    mods = {}
    for p in glob.glob(f"{S}/modifiers/*.json"):
        x = json.load(open(p)); c = collections.Counter()
        for m in x["modifiers"]:
            c[(m["cls"], m["status"] == "ok")] += 1
        mods[int(x["uid"])] = c
    cam = {int(r["uid"]): float(r["iou"]) for r in csv.DictReader(open(f"{S}/camera.csv")) if r["iou"]} \
        if os.path.exists(f"{S}/camera.csv") else {}
    for _, r in fam.iterrows():
        u = int(r.uid); m = mods.get(u, collections.Counter())
        rows.append(dict(uid=u, family=r.family, super=r["super"],
                         hole_ok=holes.get(u, (0, 0))[0], hole_n=holes.get(u, (0, 0))[1],
                         par_ok=par.get(u, (0, 0))[0], par_n=par.get(u, (0, 0))[1],
                         fil_ok=m[("fillet", True)], fil_n=m[("fillet", True)] + m[("fillet", False)],
                         cha_ok=m[("chamfer", True)], cha_n=m[("chamfer", True)] + m[("chamfer", False)],
                         pat_ok=pats.get(u, (0, 0))[0], pat_n=pats.get(u, (0, 0))[1],
                         cam_iou=cam.get(u)))
    d = pd.DataFrame(rows)
    rate = lambda g, k: g[f"{k}_ok"].sum() / max(g[f"{k}_n"].sum(), 1)
    t = d.groupby("family").apply(lambda g: pd.Series(dict(
        models=len(g), holes=g.hole_n.sum(), hole_ok=rate(g, "hole"), param=g.par_n.sum(), param_ok=rate(g, "par"),
        fillets=g.fil_n.sum(), fillet_ok=rate(g, "fil"), chamfers=g.cha_n.sum(), chamfer_ok=rate(g, "cha"),
        patterns=g.pat_n.sum(), pattern_ok=rate(g, "pat"),
        camera_ok=(g.cam_iou.dropna() >= 0.98).mean() if g.cam_iou.notna().any() else float("nan"))))
    allv = lambda g: (g.hole_ok.sum() + g.par_ok.sum() + g.fil_ok.sum() + g.cha_ok.sum() + g.pat_ok.sum()) / \
        max(g.hole_n.sum() + g.par_n.sum() + g.fil_n.sum() + g.cha_n.sum() + g.pat_n.sum(), 1)
    t["volume_ok_all"] = d.groupby("family").apply(allv)
    t = t.sort_values("volume_ok_all", ascending=False)
    t.round(3).to_csv(f"{S}/per_family_volumes.csv")
    d.to_csv(f"{S}/per_model_volumes.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pick", "report"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args()
    pick(a) if a.cmd == "pick" else report(a)
