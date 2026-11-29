"""Information-gap coefficient GC = (RMSE_ref - RMSE_x)/(RMSE_ref - RMSE_oracle) with BOTH references: frozen driver and zero driver
(zero needs the 'ude_zero' OOF prediction; shown only if present).  python tools/gc_report.py"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stormtime import oof

d = oof.build(ROOT)
P, obs, mid = d["P"], d["obs"], d["mid"]
B = oof.boot(P, obs, mid, B=300)
rm = lambda p: np.sqrt(((p - obs) ** 2).mean(0))
out = {}
for ref_name in ("ude_frozen", "ude_zero"):
    refs = [k for k in P if k.endswith(":" + ref_name)]
    if not refs:
        print(f"[skip] no '{ref_name}' predictions in results/cv"); continue
    for ref in refs:
        tag = ref.split(":")[0]
        ora = f"{tag}:ude_oracle"
        if ora not in P:
            continue
        print(f"\nGC vs {ref} (oracle {ora}); point [95% month-cluster CI]")
        for k in P:
            if k in (ref, ora) or k.endswith(("ude_frozen", "ude_zero", "ude_oracle")) or k in ("avg_learned", "stack_unweighted"):
                continue
            g = (B[ref] - B[k]) / (B[ref] - B[ora])
            pt = (rm(P[ref]) - rm(P[k])) / (rm(P[ref]) - rm(P[ora]))
            lo, hi = np.nanpercentile(g, [2.5, 97.5], 0)
            out[f"{k}|{ref}"] = dict(point=pt.tolist(), lo=lo.tolist(), hi=hi.tolist())
            print(f"  {k:22s}", "  ".join(f"h{h}: {pt[h-1]:.2f} [{lo[h-1]:.2f},{hi[h-1]:.2f}]" for h in (1, 3, 6, 12)))
(ROOT / "results" / "gc_report.json").write_text(json.dumps(out, indent=1))
print("\nsaved results/gc_report.json")
