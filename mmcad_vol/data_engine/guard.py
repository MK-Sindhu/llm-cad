"""Keep batch runs from taking the machine down.

cap():     Pool initializer; limits each worker's address space (env MMCAD_WORKER_GB, default 12 GB), so a runaway
           model (OpenCascade defeaturing / booleans can explode) fails in its own worker instead of triggering the
           kernel OOM killer, which also takes down whatever launched the job (VS Code, the terminal).
guarded(): imap_unordered that survives workers dying outright (std::bad_alloc, segfault): if no result arrives for
           `stall` seconds, the models still outstanding are reported as {"uid": u, "error": "worker lost ..."} and
           the run ends; the summary then records them, so a rerun skips them.
Run long jobs in their own scope as well, e.g.
  systemd-run --user --scope -p MemoryMax=64G -p MemorySwapMax=0 .venv/bin/python data_engine/modifier_volumes.py ...
"""
import multiprocessing as mp
import os
import resource


def cap():
    gb = float(os.environ.get("MMCAD_WORKER_GB", "12"))
    lim = int(gb * 2 ** 30)
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (lim, hard if hard != resource.RLIM_INFINITY and hard < lim else lim))


def guarded(pool, fn, todo, stall):
    uids = {str(t[0]) for t in todo}
    it = pool.imap_unordered(fn, todo)
    for _ in range(len(todo)):
        try:
            r = it.next(timeout=stall)
        except mp.TimeoutError:
            for u in sorted(uids):
                yield {"uid": u, "error": f"worker lost (no result for {stall:.0f} s: crash or memory cap)"}
            return
        uids.discard(str(r.get("uid")))
        yield r
