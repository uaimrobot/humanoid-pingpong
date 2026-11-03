"""What the relay's timestamps do: records the raw frames on the perception port for a few seconds (perception must NOT be running) and
prints how Motive's frame times (t_src), the relay's age and the arrival times relate. Saves the raw columns for a closer look.

    python3 scripts/deploy/clock_probe.py [--seconds 10] [--port 7770] [--out clock_probe.npz]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = next((p for p in Path(__file__).resolve().parents if (p / "pingpong" / "__init__.py").exists()), None)
sys.path.insert(0, str(ROOT))
from pingpong.deploy.mocap import MocapReceiver  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--port", type=int, default=7770)
    ap.add_argument("--out", default="clock_probe.npz")
    a = ap.parse_args()
    rx = MocapReceiver(port=a.port, map_clock=False)
    print(f"clock_probe: recording {a.seconds:g} s on UDP {a.port} (the relay must be running, perception not) ...", flush=True)
    fr, t0 = [], time.perf_counter()
    while time.perf_counter() - t0 < a.seconds:
        fr += rx.poll()
        time.sleep(0.001)
    rx.close()
    if len(fr) < 10:
        sys.exit(f"only {len(fr)} frames: is the relay sending to port {a.port}?")
    seq = np.array([f.seq for f in fr], float)
    t_src = np.array([f.t_src for f in fr])
    arr = np.array([f.t_arrival for f in fr])
    age = arr - np.array([f.t for f in fr])
    np.savez(a.out, seq=seq, t_src=t_src, arrival=arr, age=age)
    dur = arr[-1] - arr[0]
    ds, da = np.diff(t_src), np.diff(arr)
    print(f"frames {len(fr)} in {dur:.2f} s = {len(fr) / dur:.1f} /s; seq gaps {int((np.diff(seq) != 1).sum())}")
    print(f"Motive frame time t_src: from {t_src[0]:.4f} s, steps median {np.median(ds) * 1000:.3f} ms, "
          f"distinct steps (ms) {np.unique(np.round(ds * 1000, 2))[:12]}, zero steps {int((ds == 0).sum())}, backwards {int((ds < 0).sum())}")
    print(f"t_src advanced {t_src[-1] - t_src[0]:.4f} s while arrival advanced {dur:.4f} s (rate {(t_src[-1] - t_src[0]) / dur:.5f})")
    print(f"arrival steps median {np.median(da) * 1000:.3f} ms, p5/p95 {np.percentile(da, 5) * 1000:.2f}/{np.percentile(da, 95) * 1000:.2f} ms")
    print(f"relay age: median {np.median(age) * 1000:.2f} ms, p5/p95 {np.percentile(age, 5) * 1000:.2f}/{np.percentile(age, 95) * 1000:.2f} ms")
    off = (arr - age) - t_src
    off -= np.median(off)
    sl = np.polyfit(t_src - t_src[0], off, 1)[0]
    print(f"(arrival - age) - t_src around its median: p5/p50/p95 {np.percentile(off, 5) * 1000:.2f}/{np.percentile(off, 50) * 1000:.2f}/"
          f"{np.percentile(off, 95) * 1000:.2f} ms, trend {sl * 1000:.3f} ms per s; first/last {off[0] * 1000:.1f}/{off[-1] * 1000:.1f} ms")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
