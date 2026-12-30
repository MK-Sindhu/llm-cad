"""Download all MM-CAD:B STEP shards from Hugging Face and unpack them into one flat folder (resumable).

Each shard (~1 GB tar) is downloaded, its .step members are extracted (flat, no paths from the archive), and the tar
is deleted. A shard is skipped when a marker file data/step/.done/<shard> exists.

Usage: python data_engine/fetch_step.py [--out data/step] [--shards 0-54]
"""
import argparse, os, tarfile, time
from huggingface_hub import HfApi, hf_hub_download

REPO = "exanos/MMCAD"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/step")
    ap.add_argument("--tmp", default="data/raw/step_shards")
    ap.add_argument("--shards", default="", help="e.g. 0-9 (default: all)")
    a = ap.parse_args()
    shards = sorted(x.path for x in HfApi().list_repo_tree(REPO, repo_type="dataset", path_in_repo="mmcad_b/step/shards"))
    if a.shards:
        lo, hi = map(int, a.shards.split("-"))
        shards = shards[lo:hi + 1]
    os.makedirs(os.path.join(a.out, ".done"), exist_ok=True)
    for k, s in enumerate(shards, 1):
        name = os.path.basename(s)
        if os.path.exists(os.path.join(a.out, ".done", name)):
            continue
        t0 = time.time()
        p = hf_hub_download(REPO, s, repo_type="dataset", local_dir=a.tmp)
        n = 0
        with tarfile.open(p) as t:
            for m in t.getmembers():
                if m.isfile() and m.name.endswith(".step"):
                    m.name = os.path.basename(m.name)
                    t.extract(m, a.out, filter="data"); n += 1
        os.remove(p)
        open(os.path.join(a.out, ".done", name), "w").write(f"{n}\n")
        print(f"[{k}/{len(shards)}] {name}: {n} STEP files, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
