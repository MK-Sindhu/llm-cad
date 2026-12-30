"""Run the Quiddity CLI over a folder of STEP files (one subprocess per file, hard timeout, resumable).

Usage: python data_engine/run_quiddity.py --step data/dev_step --out out/quiddity [--jobs 30] [--timeout 120]
Writes <out>/json/<uid>.json (Quiddity output) and <out>/runs.csv (uid, status, runtime_ms, n_faces, n_records, error).
Files already in <out>/json are skipped, so rerunning the same line continues after a crash.
"""
import argparse, csv, glob, json, os, shutil, subprocess, sys, time
from multiprocessing import Pool


def one(args):
    uid, step, out, timeout, exe = args
    t0 = time.time()
    r = dict(uid=uid, status="ok", runtime_ms=0, n_faces="", n_records="", error="")
    try:
        p = subprocess.run([exe, step], capture_output=True, text=True, timeout=timeout)
        r["runtime_ms"] = round((time.time() - t0) * 1000)
        if p.returncode != 0:
            r.update(status="refused", error=(p.stderr.strip().splitlines() or [f"exit {p.returncode}"])[-1][:300])
            return r
        d = json.loads(p.stdout)
        doc = d.get("document", {})
        r["n_faces"] = len(doc.get("face_accounting") or [])
        r["n_records"] = len(doc.get("records") or [])
        tmp = os.path.join(out, "json", f".{uid}.tmp")
        with open(tmp, "w") as f:
            json.dump(d, f)
        os.replace(tmp, os.path.join(out, "json", f"{uid}.json"))   # atomic: a half-written file never looks done
    except subprocess.TimeoutExpired:
        r.update(status="timeout", error=f"> {timeout} s", runtime_ms=round((time.time() - t0) * 1000))
    except Exception as e:
        r.update(status="crash", error=f"{type(e).__name__}: {e}"[:300], runtime_ms=round((time.time() - t0) * 1000))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--exe", default=shutil.which("quiddity") or os.path.join(os.path.dirname(sys.executable), "quiddity"))
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "json"), exist_ok=True)
    steps = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(a.step, "*.step"))}
    done = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(a.out, "json")) if f.endswith(".json")}
    log = os.path.join(a.out, "runs.csv")
    logged = set()
    if os.path.exists(log):
        logged = {r["uid"] for r in csv.DictReader(open(log))}
    todo = [(u, p, a.out, a.timeout, a.exe) for u, p in sorted(steps.items()) if u not in done and u not in logged]
    print(f"{len(steps)} STEP files, {len(done)} done, {len(todo)} to run, {a.jobs} jobs, timeout {a.timeout:g} s", flush=True)
    new = not os.path.exists(log)
    t0 = time.time()
    with open(log, "a", newline="") as f, Pool(a.jobs) as pool:
        w = csv.DictWriter(f, fieldnames=["uid", "status", "runtime_ms", "n_faces", "n_records", "error"])
        if new:
            w.writeheader()
        for i, r in enumerate(pool.imap_unordered(one, todo), 1):
            w.writerow(r); f.flush()
            if i % 250 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
