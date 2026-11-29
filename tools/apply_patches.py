"""One-off, idempotent source patches (exact-text replacements; aborts without touching a file whose text differs).  python tools/apply_patches.py
 1. nn/data.py   : Dev(root, include_locked=False)  (only tools/evaluate_test.py passes True; default behaviour unchanged)
 2. nn/models.py : UDE mode 'zero' = pure recovery (no future driver; known lags kept, pressure frozen)
 3. run_cv.py    : saves p_ude_zero for every UDE run; new flag --zero-only (physics modes only, skips the coupled driver model)
 4. event_metrics.py : hides ude_zero from the event tables"""
from pathlib import Path
R = Path(__file__).resolve().parents[1]
P = [
 ("src/stormtime/nn/data.py", "include_locked", [
  ("    def __init__(self, root):\n        root = Path(root)", "    def __init__(self, root, include_locked=False):\n        root = Path(root)\n        self.include_locked = include_locked"),
  ("        df = df[yr <= 2020].reset_index(drop=True)", "        if not include_locked:                                  # ONLY tools/evaluate_test.py passes True\n            df = df[yr <= 2020].reset_index(drop=True)")]),
 ("src/stormtime/nn/models.py", 'mode == "zero"', [
  ('        elif mode == "learned":\n            fut = self.driver(b)', '        elif mode == "zero":\n            fut = v0.new_zeros(v0.shape[0], H)                 # pure recovery: no future driving\n        elif mode == "learned":\n            fut = self.driver(b)')]),
 ("tools/run_cv.py", "zero_only", [
  ('    p.add_argument("--summarize", action="store_true")', '    p.add_argument("--zero-only", action="store_true", help="UDE: physics modes only (oracle/frozen/damped/zero); skip coupled model. Use with --tag ude_zero")\n    p.add_argument("--summarize", action="store_true")'),
  ('        res["ude_damped"] = T.predict(ude, tens, ev_idx, mode="damped", T=Tdamp)', '        res["ude_damped"] = T.predict(ude, tens, ev_idx, mode="damped", T=Tdamp)\n        res["ude_zero"] = T.predict(ude, tens, ev_idx, mode="zero")'),
  ('        meta["kernel"] = torch.softmax(phys.kw.detach().cpu(), 0).tolist()\n', '        meta["kernel"] = torch.softmax(phys.kw.detach().cpu(), 0).tolist()\n        if getattr(a, "zero_only", False):\n            return res, meta\n')]),
 ("tools/event_metrics.py", '"ude_damped", "ude_zero"', [
  ('"ude_oracle", "ude_frozen", "ude_damped"', '"ude_oracle", "ude_frozen", "ude_damped", "ude_zero"')]),
]
for rel, marker, reps in P:
    f = R / rel
    if not f.exists():
        print("MISSING", rel); continue
    s = f.read_text()
    if marker in s:
        print("already patched:", rel); continue
    bad = [o[:50] for o, _ in reps if o not in s]
    if bad:
        print("NOT PATCHED (text differs):", rel, bad); continue
    for o, n in reps:
        s = s.replace(o, n)
    f.write_text(s); print("patched:", rel)
