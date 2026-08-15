"""Evaluate the Whittle index + MPI variant on the COMPLEX scenario (same 100
held-out episodes as eval_complex.py) and merge the rows into the existing
complex_comparison.json."""
import os, sys, json, math
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.environment.complex_env import make_complex_env
from src.agents.complex_whittle import sched_whittle_c, sched_whittle_mpi_c

N, EP = 8, 100
SEEDS = list(range(6000, 6000 + EP))


def run(fn):
    held, err, lost = [], [], []
    for s in SEEDS:
        env = make_complex_env(n_targets=N, difficulty=1.0, randomize=True)
        obs, _ = env.reset(seed=s); st = {}; g, e = [], []; last = None
        done = trunc = False
        while not (done or trunc):
            obs, r, done, trunc, info = env.step(fn(env, st))
            g.append(info["in_track_frac"]); e.append(info["mean_error_deg"]); last = info
        held.append(np.mean(g) * N); err.append(np.mean(e)); lost.append(last["n_lost"])
    h = np.array(held)
    return dict(held=float(h.mean()), ci=float(1.96*h.std()/math.sqrt(EP)),
                err=float(np.mean(err)), lost=float(np.mean(lost)))


def main():
    rows = {"Whittle index": run(sched_whittle_c),
            "Whittle index (MPI)": run(sched_whittle_mpi_c)}
    for name, r in rows.items():
        print(f"{name:>22}: held={r['held']:.2f}+/-{r['ci']:.2f}  err={r['err']:.1f}  lost={r['lost']:.2f}")
    path = os.path.join(ROOT, "logs_classical", "complex_comparison.json")
    data = json.load(open(path)) if os.path.exists(path) else {}
    data.update(rows)
    json.dump(data, open(path, "w"), indent=2)
    print("merged into complex_comparison.json")


if __name__ == "__main__":
    main()
