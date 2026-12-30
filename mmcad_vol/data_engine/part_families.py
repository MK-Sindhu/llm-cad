"""Part family per MM-CAD:B model, from the caption title, plus the application groups from MM-CAD's taxonomy.

MM-CAD's own classification (mmcad_b/taxonomy/application_tree*.json) is an application tree: each model sits in
~5.4 leaves and 99.9% of models are shared between leaves, so it says what a part is used for, not what it is.
The title names the part type ("Spur Gear with Hub", "Circular Flange"), so:
  family    = head noun of the title (last word before 'with' / 'for' / 'featuring' / ',' ...), singular
  subfamily = the last two words of that phrase ("spur gear", "mounting bracket")
  app_l1    = the top-level application groups the model is listed under (multi-label, ';'-joined)
Families with fewer than --min models become 'other'.

Usage: python data_engine/part_families.py      -> out/part_families.parquet, out/part_families_summary.csv
"""
import argparse, collections, json, re
import pandas as pd

CUT = re.compile(r"\s+(?:with|for|featuring|having|including|incorporating|containing|and|of|on|in|using|via)\s+|[,;:(\[]|\s[-–—]\s")
DROP = {"assembly", "component", "part", "design", "model", "unit", "element", "piece", "variant", "type", "set",
        "profile", "system", "body", "section", "segment", "insert", "base", "module", "structure", "feature"}


ADJ = {"cylindrical", "rectangular", "circular", "solid", "hollow", "mounting", "square", "hexagonal", "curved",
       "conical", "spherical", "tubular", "triangular", "cubic", "flat", "stepped", "annular", "angled", "l-shaped",
       "u-shaped", "t-shaped", "octagonal", "cuboid", "trapezoidal", "rounded", "tapered", "slotted", "flanged", "lofted",
       "symmetrical", "symmetric", "irregular", "elongated", "polygonal", "pentagonal", "oval", "elliptical", "thin",
       "modular", "custom", "decorative", "structural", "mechanical", "industrial", "compact", "simple", "complex"}
SUPER = {  # super-family -> title families
    "gears & sprockets": "gear sprocket pinion rack worm cog gearwheel",
    "fasteners": "screw bolt nut washer rivet stud fastener anchor dowel threaded",
    "turned / rotational": "shaft pin bushing sleeve collar spacer ring disc hub cylinder rod axle roller spindle bearing "
                           "pulley wheel knob cap plug bush coupling",
    "plates & panels": "plate panel sheet lid cover tile board",
    "brackets & mounts": "bracket mount support stand holder clamp clip hanger hook brace gusset",
    "blocks & prisms": "block prism cube body solid wedge",
    "profiles & bars": "bar beam rail channel u-channel extrusion profile tube pipe post frame strut track",
    "housings & enclosures": "housing enclosure casing case box container tray shell bin cabinet",
    "links & arms": "arm link lever handle linkage crank",
    "connectors & fittings": "connector fitting adapter flange nozzle valve manifold duct elbow tee joint",
}
FAM2SUPER = {f: k for k, v in SUPER.items() for f in v.split()}


def singular(w):
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and re.search(r"(ss|x|ch|sh)es$", w):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not re.search(r"(ss|us|is)$", w):
        return w[:-1]
    return w


def head(title):
    t = re.sub(r"[^a-z0-9\s\-,;:()\[\]–—/]", " ", (title or "").lower())
    words = [w for w in CUT.split(t, 1)[0].replace("/", " ").split() if not w.isdigit()]
    words = [singular(w.strip("-")) for w in words if w.strip("-")]
    while len(words) > 1 and words[-1] in DROP and words[-2] not in ADJ:   # "Gear Assembly" -> gear, keep "cylindrical body"
        words = words[:-1]
    if not words:
        return "unknown", "unknown"
    if words[-1] in ADJ:                             # title is only adjectives ("Solid Rectangular ...")
        words = words + ["body"]
    return words[-1], " ".join(words[-2:])


def app_groups(tree_path):
    t = json.load(open(tree_path))
    out = collections.defaultdict(set)
    def walk(n, l1):
        for u in n.get("model_uids", []):
            out[int(u)].add(l1)
        for c in n.get("children", []):
            walk(c, l1)
    for c in t["children"]:
        walk(c, c["name"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/mmcad_meta/mmcad_b/metadata.parquet")
    ap.add_argument("--tree", default="data/mmcad_meta/taxonomy/application_tree_uids.json")
    ap.add_argument("--min", type=int, default=200)
    ap.add_argument("--out", default="out/part_families.parquet")
    a = ap.parse_args()
    m = pd.read_parquet(a.meta, columns=["uid", "title", "split", "has_step"])
    m = m[m.has_step].copy()
    hs = m.title.map(head)
    m["family_raw"], m["subfamily"] = hs.str[0], hs.str[1]
    cnt = m.family_raw.value_counts()
    m["family"] = m.family_raw.where(m.family_raw.map(cnt) >= a.min, "other")
    apps = app_groups(a.tree)
    m["super"] = m.family_raw.map(FAM2SUPER).fillna("other")
    m["app_l1"] = m.uid.map(lambda u: ";".join(sorted(apps.get(int(u), []))))
    m.to_parquet(a.out, index=False)
    s = m.groupby("family").agg(models=("uid", "size"), example=("title", "first")).sort_values("models", ascending=False)
    s["share"] = (s.models / len(m)).round(4)
    s.to_csv(a.out.replace(".parquet", "_summary.csv"))
    print(f"{len(m)} models, {m.family.nunique()} families (>= {a.min} models), 'other' = {(m.family == 'other').mean():.1%}")
    print(s.head(45).to_string())
    print(m.super.value_counts().to_string())


if __name__ == "__main__":
    main()
