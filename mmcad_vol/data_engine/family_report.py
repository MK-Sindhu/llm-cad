"""Per part family: how well the engine explains the B-rep faces and links them to the caption.

Per model (from Quiddity JSON + records.resolve + caption_links):
  quiddity        ok / timeout / refused / crash (from runs.csv)
  unexplained     share of faces Quiddity leaves unexplained or refused
  vol_cover       share of faces inside a volumetric instance (removed, added or modifier = fillet / chamfer)
  cover_rem/add/mod  the same per sign
  n_rem, n_add, n_mod   instance counts
  pattern         has a rotational face pattern (circular_face_patterns / repeating_radial_profiles): gear-tooth candidates
  phrases, linked caption feature phrases found / linked to instances (linked + linked_group + repeat + linked_qualified)
Per family: means, model counts, and a readiness score = vol_cover x (1 - unexplained) x caption link rate.

Usage: python data_engine/family_report.py [--jobs 16] [--min 100]
       -> out/family_report/per_model.parquet, per_family.csv, per_super.csv, report.md
"""
import argparse, collections, csv, json, os, sys
from multiprocessing import Pool
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from records import resolve
from caption_links import parse, link

LINKED = {"linked", "linked_group", "repeat", "linked_qualified"}
G = dict(qdir="out/quiddity/json", meta=None)


def init(qdir, text):
    G["qdir"], G["text"] = qdir, text


def one(uid):
    p = os.path.join(G["qdir"], f"{uid}.json")
    r = dict(uid=int(uid))
    try:
        doc = json.load(open(p))["document"]
    except Exception as e:
        r["error"] = f"{type(e).__name__}"
        return r
    acc = doc.get("face_accounting") or []
    n = max(len(acc), 1)
    grp = collections.Counter(a["group"] for a in acc)
    insts, _ = resolve(doc)
    cov = {s: set() for s in ("removed", "added", "modifier")}
    cnt = collections.Counter()
    for i in insts:
        if i["sign"] in cov:
            cov[i["sign"]] |= i["faces"]; cnt[i["sign"]] += 1
    allf = cov["removed"] | cov["added"] | cov["modifier"]
    fams = collections.Counter(x["family"] for x in doc["records"])
    pats = [x for x in doc["records"] if x["family"] in ("circular_face_patterns", "repeating_radial_profiles")]
    pc = max([x["parameters"].get("count") or x["parameters"].get("repeat_count") or 0 for x in pats] or [0])
    L = link(parse(G["text"].get(int(uid), "")), insts)
    r.update(n_faces=len(acc), unexplained=(grp["unexplained"] + grp["refused"]) / n,
             vol_cover=len(allf) / n, cover_rem=len(cov["removed"]) / n, cover_add=len(cov["added"]) / n,
             cover_mod=len(cov["modifier"]) / n, n_rem=cnt["removed"], n_add=cnt["added"], n_mod=cnt["modifier"],
             n_fillet=fams["fillets"] + fams["blends"], n_hole=fams["holes"], pattern=bool(pats), pattern_count=pc,
             phrases=len(L), linked=sum(l["status"] in LINKED for l in L))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiddity", default="out/quiddity")
    ap.add_argument("--families", default="out/part_families.parquet")
    ap.add_argument("--meta", default="data/mmcad_meta/mmcad_b/metadata.parquet")
    ap.add_argument("--out", default="out/family_report")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--min", type=int, default=100, help="min models with Quiddity output per family")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fam = pd.read_parquet(a.families)
    meta = pd.read_parquet(a.meta, columns=["uid", "title", "description"])
    text = dict(zip(meta.uid, meta.title.fillna("") + ". " + meta.description.fillna("")))
    runs = {int(r["uid"]): r["status"] for r in csv.DictReader(open(os.path.join(a.quiddity, "runs.csv")))}
    qdir = os.path.join(a.quiddity, "json")
    uids = [f[:-5] for f in os.listdir(qdir) if f.endswith(".json") and not f.startswith(".")]
    with Pool(a.jobs, initializer=init, initargs=(qdir, text)) as p:
        rows = list(p.imap_unordered(one, uids, chunksize=64))
    pm = pd.DataFrame(rows)
    st = pd.DataFrame(dict(uid=list(runs), quiddity=list(runs.values())))
    pm = fam[["uid", "family", "subfamily", "super", "title"]].merge(st, on="uid", how="inner").merge(pm, on="uid", how="left")
    pm.loc[pm.quiddity.isna(), "quiddity"] = "ok"
    pm.to_parquet(os.path.join(a.out, "per_model.parquet"), index=False)

    def agg(df, key):
        g = df.groupby(key)
        t = pd.DataFrame(dict(
            models=g.size(), ok=g.quiddity.apply(lambda s: (s == "ok").mean()),
            faces=g.n_faces.median(), unexplained=g.unexplained.mean(), vol_cover=g.vol_cover.mean(),
            cover_rem=g.cover_rem.mean(), cover_add=g.cover_add.mean(), cover_mod=g.cover_mod.mean(),
            inst_per_model=g.apply(lambda d: (d.n_rem + d.n_add + d.n_mod).mean()),
            with_fillet=g.n_fillet.apply(lambda s: (s > 0).mean()), with_pattern=g.pattern.mean(),
            phrases_per_model=g.phrases.mean(),
            link_rate=g.apply(lambda d: d.linked.sum() / max(d.phrases.sum(), 1)),
        ))
        t["readiness"] = t.vol_cover * (1 - t.unexplained) * t.link_rate
        return t.sort_values("readiness", ascending=False)

    ok = pm[pm.quiddity == "ok"]
    pf = agg(ok, "family"); pf = pf[pf.models >= a.min]
    ps = agg(ok, "super")
    pf.round(3).to_csv(os.path.join(a.out, "per_family.csv")); ps.round(3).to_csv(os.path.join(a.out, "per_super.csv"))
    fmt = lambda t: t.round(3).to_markdown()
    with open(os.path.join(a.out, "report.md"), "w") as f:
        f.write(f"# Engine readiness per part family\n\n{len(pm)} models with a Quiddity run "
                f"({(pm.quiddity == 'ok').mean():.1%} ok).\n\n## Super-families\n\n{fmt(ps)}\n\n## Families (>= {a.min} models)\n\n{fmt(pf)}\n")
    pd.set_option("display.width", 250)
    print(ps.round(3).to_string()); print(); print(pf.round(3).head(40).to_string())


if __name__ == "__main__":
    main()
