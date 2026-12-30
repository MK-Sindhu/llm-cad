"""Link feature phrases in MM-CAD captions to engine feature instances (grounded free text per volume).

1. Parse phrases: "<count> <up to 4 modifiers> <feature noun>", e.g. "four countersunk mounting holes",
   "a central through-hole", "two rectangular slots". Count words: a/an/single = 1, two..twelve, digits.
2. Qualifiers from the modifiers: through / blind / counterbored / countersunk (holes); used to filter candidates.
3. Candidates: engine instances of the phrase's class whose qualifiers are compatible
   (holes: counterbored -> has cbore; countersunk -> has csink; through -> bottom == through; blind -> not through).
4. Link only if unambiguous: number of compatible, still-unlinked instances == count. Most specific phrases first.
   Otherwise the phrase is recorded as unlinked with the reason (count differs / no candidates / ambiguous).

Usage: python data_engine/caption_links.py --uids 1012 1657 ... [--quiddity out/quiddity/json --holes out/volumes]
       python data_engine/caption_links.py --all --out out/caption_links.jsonl      (whole folder, summary at the end)
"""
import argparse, collections, json, os, re, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from records import resolve, congruence_key

NOUNS = {  # caption noun -> engine class(es)
    "hole": ["hole"], "holes": ["hole"], "through-hole": ["hole"], "through-holes": ["hole"], "bore": ["hole"],
    "bores": ["hole"], "through-bore": ["hole"], "slot": ["slot", "blind_slot"], "slots": ["slot", "blind_slot"],
    "pocket": ["pocket", "recess"], "pockets": ["pocket", "recess"], "recess": ["pocket", "recess"],
    "recesses": ["pocket", "recess"], "cutout": ["pocket", "recess", "passage"], "cutouts": ["pocket", "recess", "passage"],
    "cut-out": ["pocket", "recess", "passage"], "cut-outs": ["pocket", "recess", "passage"],
    "groove": ["groove", "ring_groove"], "grooves": ["groove", "ring_groove"], "channel": ["groove"], "channels": ["groove"],
    "notch": ["notch", "groove"], "notches": ["notch", "groove"], "step": ["step", "turned_step"], "steps": ["step", "turned_step"],
    "boss": ["boss"], "bosses": ["boss"], "standoff": ["boss"], "standoffs": ["boss"],
    "pad": ["pad"], "pads": ["pad"], "tab": ["pad"], "tabs": ["pad"], "lug": ["pad", "boss"], "lugs": ["pad", "boss"],
    "rib": ["rib"], "ribs": ["rib"],
}
COUNT = {"a": 1, "an": 1, "single": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
         "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "pair of": 2, "a pair of": 2}
CNT_RE = r"(a pair of|pair of|\d+|a|an|single|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
NOUN_RE = "|".join(sorted(map(re.escape, NOUNS), key=len, reverse=True))
PHRASE = re.compile(rf"\b{CNT_RE}\s+((?:[a-z][a-z\-]*\s+){{0,4}}?)({NOUN_RE})\b")
STOP = {"by", "of", "with", "and", "or", "in", "on", "at", "to", "from", "into", "for", "the", "its", "that", "which",
        "sets", "set", "pairs", "groups", "rows", "patterns", "pattern", "array", "arrays"} | set(COUNT)
QUALS = {"through": ["through", "through-hole", "through-holes", "through-bore", "thru"], "blind": ["blind"],
         "counterbored": ["counterbored", "counter-bored", "counterbore"], "countersunk": ["countersunk", "counter-sunk"]}


def qualifiers(mods, noun):
    words = set(re.split(r"[\s]+", (mods + " " + noun).strip()))
    return {q for q, ws in QUALS.items() if words & set(ws) or any(w.startswith(q) for w in words if q != "through") }


def parse(text):
    out = []
    for m in PHRASE.finditer(text.lower()):
        c, mods, noun = m.group(1), m.group(2).strip(), m.group(3)
        if set(mods.split()) & STOP:      # count belongs to another noun ("three compartments by two ribs") or a group ("two sets of holes")
            continue
        n = int(c) if c.isdigit() else COUNT[c]
        out.append(dict(text=m.group(0), count=n, classes=NOUNS[noun], quals=sorted(qualifiers(mods, noun)),
                        mods=mods.split()))
    return out


def inst_quals(i):
    q = set()
    if i["family"] == "holes":
        p = i["params"]
        q.add("through" if p.get("bottom") == "through" else "blind")
        if p.get("cbore"): q.add("counterbored")
        if p.get("csink"): q.add("countersunk")
    return q


SIZE_BIG = {"large", "larger", "largest", "big", "bigger", "main", "major", "primary"}
SIZE_SMALL = {"small", "smaller", "smallest", "minor", "tiny"}
CENTRAL = {"central", "centre", "center", "centered", "centred", "concentric", "axial", "middle"}
VERT, HORIZ = {"vertical"}, {"horizontal", "transverse", "lateral", "radial", "cross"}
UP = 2                     # index of the 'up' axis used by the captions (checked by --check-up)


def geom(i):
    p = i["params"]
    a, loc = p.get("axis"), p.get("location")
    vec = lambda x: np.array(x, float) if isinstance(x, list) and len(x) == 3 and all(isinstance(c, (int, float)) for c in x) else None
    d = p.get("diameter")
    return vec(a), vec(loc), float(d) if isinstance(d, (int, float)) else 0.0


def select(options, insts, mods, bbox):
    """Narrow a list of candidate instance sets with size / position / direction words; None if not unique."""
    w = set(mods)
    G = [[geom(insts[k]) for k in o] for o in options]
    if w & VERT or w & HORIZ:
        keep = []
        for o, g in zip(options, G):
            if all(a is not None for a, _, _ in g):
                up = np.mean([abs(a[UP]) for a, _, _ in g])
                if (w & VERT and up > 0.95) or (w & HORIZ and up < 0.05):
                    keep.append((o, g))
        options, G = [x[0] for x in keep], [x[1] for x in keep]
    if w & CENTRAL and bbox is not None and options:
        c = np.mean(bbox, axis=0); diag = float(np.linalg.norm(np.subtract(bbox[1], bbox[0])))
        def off(g):   # mean distance from the bbox centre to each axis line
            ds = [np.linalg.norm((c - l) - np.dot(c - l, a) * a) for a, l, _ in g if a is not None and l is not None]
            return np.mean(ds) / diag if ds else 1.0
        d = sorted((off(g), j) for j, g in enumerate(G))
        if d[0][0] < 0.05 and (len(d) == 1 or d[1][0] > max(2 * d[0][0], 0.02)):
            options, G = [options[d[0][1]]], [G[d[0][1]]]
        else:
            return None
    if (w & SIZE_BIG or w & SIZE_SMALL) and len(options) > 1:
        dia = sorted((np.mean([x for _, _, x in g]), j) for j, g in enumerate(G))
        if w & SIZE_BIG and dia[-1][0] > dia[-2][0] * 1.05:
            options = [options[dia[-1][1]]]
        elif w & SIZE_SMALL and dia[0][0] * 1.05 < dia[1][0]:
            options = [options[dia[0][1]]]
        else:
            return None
    return options[0] if len(options) == 1 else None


def link(phrases, insts, bbox=None):
    """A phrase links to the compatible instances when their number equals its count. Instances may be named by
    several phrases (title and description often repeat a feature); a phrase whose instances were all linked
    before is marked 'repeat'. Exact duplicate phrases are kept once."""
    vol = [k for k, i in enumerate(insts) if i["sign"] in ("removed", "added")]
    linked, links, seen = set(), [], set()
    for ph in sorted(phrases, key=lambda p: -len(p["quals"])):        # most specific first
        if ph["text"] in seen:
            continue
        seen.add(ph["text"])
        cand = [k for k in vol if insts[k]["cls"] in ph["classes"] and set(ph["quals"]) <= inst_quals(insts[k])]
        if not cand:
            links.append(dict(ph, status="no_candidates", instances=[]))
        elif len(cand) == ph["count"]:
            st = "repeat" if set(cand) <= linked else "linked"
            links.append(dict(ph, status=st, instances=[insts[k]["id"] for k in sorted(cand)])); linked |= set(cand)
        else:   # the caption may name one group of identical features ("four mounting holes" among 6 holes)
            groups = collections.defaultdict(list)
            for k in cand:
                groups[congruence_key(insts[k]) or ("solo", k)].append(k)
            hit = [g for g in groups.values() if len(g) == ph["count"]]
            if ph["count"] == 1:
                hit = [[k] for k in cand]
            if len(hit) > 1:
                sel = select(hit, insts, ph["mods"], bbox)
                if sel is not None:
                    st = "repeat" if set(sel) <= linked else "linked_qualified"
                    links.append(dict(ph, status=st, instances=[insts[k]["id"] for k in sorted(sel)])); linked |= set(sel)
                    continue
            if len(hit) == 1:
                st = "repeat" if set(hit[0]) <= linked else "linked_group"
                links.append(dict(ph, status=st, instances=[insts[k]["id"] for k in sorted(hit[0])])); linked |= set(hit[0])
            else:
                why = "ambiguous_groups" if hit else "count_differs"
                links.append(dict(ph, status=f"{why} ({ph['count']} vs {len(cand)})", instances=[]))
    return links


def model_links(uid, meta, qdir, hdir):
    doc = json.load(open(os.path.join(qdir, f"{uid}.json")))["document"]
    hp = os.path.join(hdir, f"{uid}.json")
    hc = {h["record"]: h["checks"] for h in json.load(open(hp))["holes"]} if os.path.exists(hp) else None
    insts, _ = resolve(doc, hc)
    bbox = json.load(open(hp)).get("bbox") if os.path.exists(hp) else None
    text = f"{meta.loc[int(uid), 'title']}. {meta.loc[int(uid), 'description']}"
    return link(parse(text), insts, bbox)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uids", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--quiddity", default="out/quiddity/json")
    ap.add_argument("--holes", default="out/volumes")
    ap.add_argument("--meta", default="data/mmcad_meta/mmcad_b/metadata.parquet")
    ap.add_argument("--out", default="out/caption_links.jsonl")
    a = ap.parse_args()
    meta = pd.read_parquet(a.meta, columns=["uid", "title", "description"]).set_index("uid")
    uids = a.uids if a.uids else sorted(f[:-5] for f in os.listdir(a.quiddity) if f.endswith(".json"))
    st = collections.Counter(); models_with_link = 0
    with open(a.out, "w") as f:
        for u in uids:
            L = model_links(u, meta, a.quiddity, a.holes)
            f.write(json.dumps(dict(uid=u, links=L)) + "\n")
            models_with_link += any(l["status"] == "linked" for l in L)
            for l in L:
                st[l["status"].split(" ")[0]] += 1
            if a.uids:
                for l in L:
                    print(u, f"{l['text']!r:45s} {l['status']:22s} {l['instances']}")
    tot = sum(st.values())
    print(f"\n{len(uids)} models; {tot} feature phrases; " + ", ".join(f"{k} {v} ({v/tot:.0%})" for k, v in st.most_common()))
    print(f"models with at least one linked phrase: {models_with_link} ({models_with_link/len(uids):.0%})")


if __name__ == "__main__":
    main()
