"""Pre-flight checks before the ONE-SHOT test run.  python tools/preflight.py   (exit code 0 = all clear)"""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sh = lambda *c: subprocess.run(c, cwd=ROOT, capture_output=True, text=True).stdout.strip()
bad = []
def chk(ok, msg):
    print(("[ ok ] " if ok else "[FAIL] ") + msg)
    if not ok:
        bad.append(msg)
chk(not sh("git", "status", "--porcelain"), "git working tree clean (commit + push everything, incl. PROTOCOL.md)")
chk(bool(sh("git", "rev-parse", "--abbrev-ref", "@{u}")) and not sh("git", "log", "@{u}..HEAD", "--oneline"), "all commits pushed (pre-registration timestamp is public)")
pr = ROOT / "PROTOCOL.md"
chk(pr.exists() and "Amendment 1" in pr.read_text(encoding="utf-8", errors="ignore"), "PROTOCOL.md contains Amendment 1")
add = ROOT / "PROTOCOL_amendment1_addendum.md"
first = next((l.strip() for l in add.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()), "") if add.exists() else ""
chk(bool(first) and pr.exists() and first in pr.read_text(encoding="utf-8", errors="ignore"), "PROTOCOL.md contains the addendum text (first line of PROTOCOL_amendment1_addendum.md)")
chk((ROOT / "results" / "test_lock.json").exists(), "results/test_lock.json exists")
sw = ROOT / "results" / "stack_weights.json"
if sw.exists():
    names = json.loads(sw.read_text())["names"]
    tags = {n.split(":")[0] for n in names if n != "persistence"}
    chk(all((ROOT / "results" / "cv" / t).exists() for t in tags), f"stack tags have CV runs: {sorted(tags)}")
    mt = sw.stat().st_mtime
    newest = max((f.stat().st_mtime for t in tags for f in (ROOT / "results" / "cv" / t).glob("*.npz")), default=0)
    chk(mt >= newest, "stack_weights.json is newer than every stack-member CV file (re-run tools/stack.py if not)")
else:
    chk(False, "results/stack_weights.json missing (run tools/stack.py)")
chk((ROOT / "results" / "conformal_state.json").exists(), "results/conformal_state.json exists (run tools/run_conformal.py)")
chk((ROOT / "results" / "dryrun" / "test_report.json").exists(), "dry run completed (python tools/evaluate_test.py --dry-run)")
log = ROOT / "results" / "test_access_log.csv"
chk(not (log.exists() and "fit_complete" in log.read_text()), "test fit not already completed")
chk(not (ROOT / "results" / "test" / "test_preds.npz").exists(), "no earlier results/test/test_preds.npz")
try:
    import torch; chk(True, f"torch {torch.__version__}, cuda={torch.cuda.is_available()}")
except Exception as e:
    chk(False, f"torch import failed: {e}")
print("\nALL CLEAR: run  python tools/evaluate_test.py" if not bad else f"\n{len(bad)} problem(s): fix before the one-shot run")
sys.exit(1 if bad else 0)
