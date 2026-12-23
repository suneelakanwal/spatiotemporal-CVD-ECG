"""Run a command unchanged; record wall time, exit code and peak memory of the whole process tree.

    python scripts/gate3_monitor.py monitor.json log.txt -- python scripts/run_framingham.py pilot ...
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

report, log, cmd = sys.argv[1], sys.argv[2], sys.argv[sys.argv.index("--") + 1:]
PAGE = os.sysconf("SC_PAGE_SIZE")


def tree_memory(root):
    """Resident memory of root and its descendants. Shared pages are counted once per process, so this is an upper bound."""
    parent, rss = {}, {}
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            parent[int(p)] = int(open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[1])
            rss[int(p)] = int(open(f"/proc/{p}/statm").read().split()[1]) * PAGE
        except (OSError, IndexError):
            continue
    todo, total, largest = [root], 0, 0
    while todo:
        q = todo.pop()
        total, largest = total + rss.get(q, 0), max(largest, rss.get(q, 0))
        todo += [c for c, up in parent.items() if up == q]
    return total, largest


start, t0, peak, one = datetime.now(timezone.utc).isoformat(timespec="seconds"), time.time(), 0, 0
with open(log, "w") as f:
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    while p.poll() is None:
        total, largest = tree_memory(p.pid)
        peak, one = max(peak, total), max(one, largest)
        time.sleep(0.5)
json.dump({"started_utc": start, "wall_seconds": round(time.time() - t0, 1), "exit_code": p.returncode,
           "peak_memory_all_processes_mb": round(peak / 2**20), "peak_memory_one_process_mb": round(one / 2**20)}, open(report, "w"), indent=1)
sys.exit(p.returncode)
