"""Count feature mentions in MM-CAD:B captions (title + description).

Sizes the "grounded free text" part of the plan: how many models' captions name features that our volumes can be
linked to (holes, slots, pockets, bosses, ...), and how often a count ("four holes") is given, which makes a link
checkable against the geometry.

Usage: python data_engine/caption_features.py [--meta data/mmcad_meta/mmcad_b/metadata.parquet] [--out out/caption_features]
Writes <out>/per_model.parquet (one row per uid: class -> mentioned count or -1 if mentioned without a number) and
<out>/summary.md.
"""
import argparse, os, re
import pandas as pd

# feature class -> regex for the noun (singular/plural). Kept in step with the taxonomy in PLAN_ICCV2027.md §5.2.
LEXICON = {
    "counterbore": r"counter-?bor(?:e|es|ed)",
    "countersink": r"counter-?sunk|counter-?sinks?",
    "hole": r"(?:through-?|thru-?|blind |bolt |mounting |screw |pilot |clearance |tapped |threaded )?holes?|bores?",
    "slot": r"slots?|slotted",
    "pocket": r"pockets?|recess(?:es)?|cavit(?:y|ies)|cut-?outs?",
    "step": r"steps?|shoulders?|stepped",
    "groove": r"grooves?|channels?|notch(?:es)?|keyways?",
    "boss": r"boss(?:es)?|standoffs?",
    "rib": r"ribs?|gussets?|webs?|fins?",
    "pad": r"pads?|tabs?|lugs?|flanges?",
    "fillet": r"fillets?|filleted|rounded (?:edges?|corners?)",
    "chamfer": r"chamfers?|chamfered|bevell?ed",
    "dimple": r"dimples?",
    "thread": r"threads?|threaded",
}
NUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
NUM.update({"a pair of": 2, "pair of": 2, "dozen": 12, "single": 1, "a": 1, "an": 1})
NUMRE = r"(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|a pair of|pair of|single|dozen|a|an)"
ADJ = r"(?:[a-z\-]+ ){0,3}"   # up to 3 adjectives between number and noun: "four countersunk mounting holes"


def scan(text):
    """Return {class: count}; count -1 means mentioned without a usable number. Highest count kept per class."""
    t = " " + text.lower() + " "
    out = {}
    for cls, noun in LEXICON.items():
        hits = list(re.finditer(rf"\b(?:{noun})\b", t))
        if not hits:
            continue
        best = -1
        for m in re.finditer(rf"\b{NUMRE} {ADJ}(?:{noun})\b", t):
            w = m.group(1)
            n = int(w) if w.isdigit() else NUM.get(w, -1)
            best = max(best, n)
        out[cls] = best
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/mmcad_meta/mmcad_b/metadata.parquet")
    ap.add_argument("--out", default="out/caption_features")
    a = ap.parse_args()
    df = pd.read_parquet(a.meta, columns=["uid", "title", "description", "split", "has_step"])
    df = df[df.has_step]
    rows = []
    for uid, ti, de, sp in zip(df.uid, df.title.fillna(""), df.description.fillna(""), df.split):
        r = scan(ti + ". " + de)
        r.update(uid=uid, split=sp, n_classes=len([k for k in r]), desc_words=len(de.split()))
        rows.append(r)
    res = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    res.to_parquet(os.path.join(a.out, "per_model.parquet"))

    n = len(res)
    cls = list(LEXICON)
    any_feat = res[cls].notna().any(axis=1)
    removal = ["counterbore", "countersink", "hole", "slot", "pocket", "step", "groove"]
    counted = (res[cls] > 0).any(axis=1)
    lines = [f"# Feature mentions in MM-CAD:B captions (title + description)", "",
             f"Models with STEP: **{n:,}**. Description length: median {int(res.desc_words.median())} words.", "",
             f"- caption names at least one feature class: **{any_feat.sum():,} ({any_feat.mean():.1%})**",
             f"- names a removed-volume feature (hole/slot/pocket/step/groove/cbore/csink): "
             f"**{res[removal].notna().any(axis=1).sum():,} ({res[removal].notna().any(axis=1).mean():.1%})**",
             f"- gives a count for at least one class (checkable link): **{counted.sum():,} ({counted.mean():.1%})**",
             f"- mean classes named per model: {res.n_classes.mean():.2f}", "",
             "| class | models mentioning | with a count | median count |", "|---|---|---|---|"]
    for c in cls:
        m = res[c].notna(); k = res[c] > 0
        med = int(res.loc[k, c].median()) if k.any() else "-"
        lines.append(f"| {c} | {m.sum():,} ({m.mean():.1%}) | {k.sum():,} ({k.mean():.1%}) | {med} |")
    lines += ["", "Regex lexicon, so these are estimates: 'step' and 'web' also match non-feature uses; "
              "'a'/'an' counts as 1. Check a sample by hand before relying on a class."]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
