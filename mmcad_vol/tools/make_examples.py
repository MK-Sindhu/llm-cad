"""Build worked examples for the task spec: one Markdown block per model, straight from the data engine.

Per model: MM-CAD caption (title + description), every resolved feature instance (class, sign, L3 parametric
description, removed volume and check status for holes), congruence groups inside the model (same class + same
parameters), and the caption-link check (does the caption's count for a class match the instances?).

Usage: python tools/make_examples.py --uids 1238 1012 ... --out out/examples.md
"""
import argparse, collections, json, os, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "data_engine"))
from records import resolve, congruence_key
from descriptions import describe, num
from caption_features import scan
from taxonomy import L1

CAPTION_CLASS = {"hole": "hole", "countersink": "hole", "ring_groove": "groove", "slot": "slot", "blind_slot": "slot",
                 "pocket": "pocket", "recess": "pocket", "step": "step", "turned_step": "step", "groove": "groove",
                 "notch": "groove", "boss": "boss", "pad": "pad", "rib": "rib", "fillet": "fillet", "chamfer": "chamfer"}


def example(uid, meta, qdir, vdir):
    doc = json.load(open(os.path.join(qdir, f"{uid}.json")))["document"]
    vp = os.path.join(vdir, f"{uid}.json")
    vol = {h["record"]: h for h in json.load(open(vp))["holes"]} if os.path.exists(vp) else {}
    insts, abstain = resolve(doc, {k: h["checks"] for k, h in vol.items()})
    n_faces = len(doc.get("face_accounting") or [])
    title, desc = meta.loc[uid, "title"], meta.loc[uid, "description"]
    L = [f"### Model {uid}: {title}", "", f"> {desc}", "",
         f"{n_faces} B-rep faces; {len(insts)} feature instances; {len(abstain)} faces left unexplained (ignored).", "",
         "| # | class | sign | description (L3) | removed volume | check |", "|---|---|---|---|---|---|"]
    groups = collections.defaultdict(list)
    mods = collections.Counter(i["cls"] for i in insts if i["sign"] == "modifier")
    insts = [i for i in insts if i["sign"] != "modifier"]
    for k, i in enumerate(insts, 1):
        d = describe(dict(family=i["family"], parameters=i["params"]))
        text = d["l3"] if d else L1.get(i["cls"], i["cls"])
        if i["cls"] == "ring_groove" and d:
            text = text.replace("hole", "annular groove", 1)
        v = vol.get(i["id"])
        vtxt = f"{num(v['volume']['volume_mm3'])} mm³" if v and v.get("volume") else ("pending" if i["sign"] == "removed" else "n/a")
        ctxt = (v["status"] if v else "")
        L.append(f"| {k} | {i['cls']} | {i['sign']} | {text} | {vtxt} | {ctxt} |")
        key = congruence_key(i)
        if key:
            groups[key].append(k)
    if mods:
        L.append(f"| – | {', '.join(f'{c} ×{n}' for c, n in mods.items())} | modifier | edge treatments (surface labels only) | n/a | |")
    rep = [f"#{', #'.join(map(str, ks))}" for ks in groups.values() if len(ks) > 1]
    L += ["", "Congruence classes inside this model (identical spec): " + ("; ".join(rep) if rep else "none (all different)")]
    cap = scan(title + ". " + desc)
    have = collections.Counter(CAPTION_CLASS.get(i["cls"]) for i in insts if CAPTION_CLASS.get(i["cls"]))
    have.update({CAPTION_CLASS[c]: n for c, n in mods.items() if c in CAPTION_CLASS})
    links = []
    for c, n in sorted(cap.items()):
        got = have.get(c, 0)
        status = "match" if n == got else ("mentioned (no count)" if n == -1 and got else ("caption only" if not got else f"count differs ({n} vs {got})"))
        links.append(f"{c}: caption {'?' if n == -1 else n} / engine {got} → {status}")
    L += ["", "Caption links: " + ("; ".join(links) if links else "caption names no features"), ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uids", nargs="+", type=int, required=True)
    ap.add_argument("--quiddity", default=os.path.join(ROOT, "out/quiddity/json"))
    ap.add_argument("--volumes", default=os.path.join(ROOT, "out/volumes"))
    ap.add_argument("--meta", default=os.path.join(ROOT, "data/mmcad_meta/mmcad_b/metadata.parquet"))
    ap.add_argument("--out", default=os.path.join(ROOT, "out/examples.md"))
    a = ap.parse_args()
    meta = pd.read_parquet(a.meta, columns=["uid", "title", "description"]).set_index("uid")
    txt = "\n".join(example(u, meta, a.quiddity, a.volumes) for u in a.uids)
    open(a.out, "w").write(txt); print(txt)


if __name__ == "__main__":
    main()
