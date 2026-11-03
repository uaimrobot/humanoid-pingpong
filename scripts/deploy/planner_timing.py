"""How long the planner takes on this computer, and why: a shot log's balls (RoboJuDo `run_pingpong.py --log x.json`) replayed through
the player's runtime, its estimator + planner jobs timed three ways and set beside the times the log recorded live.

    cd ~/ping-pong && python scripts/deploy/planner_timing.py shots_1751.json [--checkpoint model_16500.pt] [--shots 20]

  alone     the jobs in the main thread with nothing else running (virtual time, fast): the pure computation on this CPU
  thread    as the robot runs them (RuntimeConfig.threaded): on a worker thread, while the main thread runs the 50 Hz policy loop
            (perception messages, observation, actor, shot recorder) and a receiver thread delivers 120 Hz pelvis + ball messages
  process   in a process of their own (real time), the same 50 Hz loop in this one: what a separate planner process would give
A job's time is its wall time, as the live log measures it (BallPipeline's timer around one estimate + plan).

Read the first-plan row:
  alone ~ live                    this CPU is that slow: a separate process will not help; the planner must do less (or move to a
                                  faster computer)
  alone << live, thread ~ live    the worker waits for the interpreter lock the loop holds: a separate process helps (process ~ alone)
  alone and thread << live        something this replay does not run takes the lock or the CPU on the robot (RoboJuDo's SDK / ROS
                                  threads, other programs): run it again with --extra-thread, and while perception runs
Run it on the robot (robojudo env, PINGPONG_ROOT set) with the player stopped; about 2 s of real time per shot for each of thread and
process.
"""

from __future__ import annotations

import argparse
import heapq
import json
import multiprocessing as mp
import os
import platform
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = next((p for p in Path(__file__).resolve().parents if (p / "pingpong" / "__init__.py").exists()), None)
sys.path.insert(0, str(ROOT))
from pingpong.deploy.perception import END, START, PerceptionMsg  # noqa: E402
from pingpong.deploy.runtime import PingPongRuntime, RuntimeConfig  # noqa: E402

DT = 0.02
PELVIS_HZ = 120.0
GAP = 0.5  # s of waiting between a shot's end (the swing over) and the next one's start
PELVIS = (np.array([0.0, 0.0, 0.76]), np.eye(3))  # standing at home, facing the table


def shot_msgs(shot, sid, t0):
    """A logged shot as perception's messages from t0: its ball samples (the first one the START) and its END."""
    out = [(t0 + b[0], dict(ball=np.array(b[1:4], float), shot_id=sid, event=START if k == 0 else 0)) for k, b in enumerate(shot["ball"])]
    t_end = shot.get("t_end", shot["ball"][-1][0])
    out.append((t0 + max(t_end, shot["ball"][-1][0]), dict(shot_id=sid, event=END, end_reason=shot.get("end") or "lost")))
    return out


class Feeder:
    """Perception's messages at their times, with the pelvis pose every 1/120 s: handed over by pop_until() (virtual time), or put in
    a queue by a thread of their own (real time: the robot player's receiver thread) for drain()."""

    def __init__(self, clock, threaded):
        self.clock, self.heap, self.n, self.t_pel = clock, [], 0, clock()
        self.q, self.cv, self.stop = deque(), threading.Condition(), False
        if threaded:
            threading.Thread(target=self._loop, daemon=True).start()

    def schedule(self, items):
        with self.cv:
            for t, f in items:
                heapq.heappush(self.heap, (t, self.n, f))
                self.n += 1
            self.cv.notify()

    def pop_until(self, now):
        out = []
        with self.cv:
            while True:
                t_b = self.heap[0][0] if self.heap else np.inf
                t = min(t_b, self.t_pel)
                if t > now:
                    return out
                if t_b <= self.t_pel:
                    f = heapq.heappop(self.heap)[2]
                else:
                    f = {}
                    self.t_pel += 1.0 / PELVIS_HZ
                out.append(PerceptionMsg(t=t, pelvis_pos=PELVIS[0].copy(), pelvis_R=PELVIS[1].copy(), t_arrival=t, **f))

    def drain(self):
        out = []
        while self.q:
            out.append(self.q.popleft())
        return out

    def _loop(self):
        while not self.stop:
            with self.cv:
                t = min(self.heap[0][0] if self.heap else np.inf, self.t_pel)
                d = t - self.clock()
                if d > 0:
                    self.cv.wait(d)
                    continue
            self.q.extend(self.pop_until(self.clock()))


def extra_thread(hz, ms, stop):
    """Pure-Python work `ms` ms long `hz` times a second: a stand-in for the robot SDK's / ROS's callbacks in the player's process."""
    def loop():
        t = time.perf_counter()
        while not stop.is_set():
            t += 1.0 / hz
            w = time.perf_counter() + ms / 1000.0
            x = 0
            while time.perf_counter() < w:
                x += 1
            time.sleep(max(t - time.perf_counter(), 0.0))
    threading.Thread(target=loop, daemon=True).start()


def make_runtime(a, threaded):
    cfg = RuntimeConfig(cam_hz=a["cam_hz"], noise=a["noise"], latency=a["latency"], threaded=threaded, record_shots=True)
    return PingPongRuntime(a["checkpoint"], cfg=cfg, actor_path=a["actor"])


def play(rt, shots, clock, feeder, realtime, policy=True, stop=None):
    """The player's loop (RoboJuDo's order: messages, observe, act, advance) every 20 ms over the shots, each one started GAP s after
    the swing clock is back to waiting. With `stop` the shots repeat until it is set. Returns (late, work) per step, s."""
    q, dq, z3, g = rt.jmap.default.copy(), np.zeros(len(rt.jmap.default)), np.zeros(3), np.array([0.0, 0.0, -1.0])
    late, work = [], []
    i, n, t_tick = 0, 0, clock()
    t_next = t_tick + 0.3  # a few pelvis messages first
    while True:
        t_tick += DT
        if realtime:
            d = t_tick - clock()
            if d > 0:
                time.sleep(d)
            now = clock()
            late.append(now - t_tick)
            msgs = feeder.drain()
        else:
            now = t_tick
            msgs = feeder.pop_until(now)
        w0 = time.perf_counter()
        for m in msgs:
            rt.on_perception(m)
        obs, _ = rt.observe(now, q, dq, z3, g)
        if obs is not None and policy:
            rt.act(obs)
        rt.advance()
        work.append(time.perf_counter() - w0)
        busy = rt.pipe.active or not rt.waiting
        if busy:
            t_next = max(t_next, now + GAP)
        elif now >= t_next:
            if i >= len(shots):
                if stop is None:
                    return late, work
                if stop.is_set():
                    return late, work
                i = 0
            s = shots[i]
            n += 1
            feeder.schedule(shot_msgs(s, n, now + DT))
            t_next = now + DT + max(s.get("t_end", 0.0), s["ball"][-1][0]) + GAP
            i += 1
        if stop is not None and stop.is_set():
            return late, work


def computes(rt):
    """(first plans, re-plans) in ms, from the runtime's shot records."""
    c = [r["compute_ms"] for r in rt.shots if r.get("compute_ms")]
    return [x[0] for x in c], [y for x in c for y in x[1:]]


def child(a, shots, q_out, q_in):
    """`process`: the jobs in this process, inline, in real time; the shots once."""
    rt = make_runtime(a, threaded=False)
    rt.face_fk = None  # the shot recorder belongs to the policy's process
    clock = time.perf_counter
    q_out.put("ready")
    t_start = q_in.get()
    while clock() < t_start:
        time.sleep(0.001)
    play(rt, shots, clock, Feeder(clock, threaded=True), realtime=True, policy=False)
    q_out.put(computes(rt))


def stats(x, scale=1.0):
    x = np.asarray(x, float) * scale
    return "    -     -      -" if not len(x) else "%6.1f %6.1f %6.1f" % tuple(np.percentile(x, [50, 95, 100]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="a shot log (run_pingpong.py --log)")
    ap.add_argument("--checkpoint", help="default: the log's")
    ap.add_argument("--actor", help="the actor as an .npz (Actor.export_npz) when this computer has no torch")
    ap.add_argument("--shots", type=int, help="replay only the first N shots")
    ap.add_argument("--modes", default="alone,thread,process")
    ap.add_argument("--noise", type=float, default=0.007, help="the estimator's noise (g1_pingpong_real: 0.007)")
    ap.add_argument("--cam-hz", type=float, default=240.0)
    ap.add_argument("--latency", type=float, default=0.010)
    ap.add_argument("--extra-thread", type=float, nargs=2, metavar=("HZ", "MS"), help="also run pure-Python work MS ms long HZ times a "
                    "second in the loop's process (thread and process modes): e.g. 500 0.2 for a robot SDK callback")
    ap.add_argument("--switch-ms", type=float, help="the interpreter's thread switch interval in thread mode (the runtime sets 0.2 ms)")
    args = ap.parse_args()

    log = json.load(open(args.log))
    shots = [s for s in log["shots"] if len(s.get("ball") or []) >= 2][:args.shots]
    ck = args.checkpoint or log["meta"]["checkpoint"]
    if not Path(ck).exists():
        sys.exit(f"checkpoint {ck} not found (the log's): pass --checkpoint")
    a = dict(checkpoint=ck, actor=args.actor, noise=args.noise, cam_hz=args.cam_hz, latency=args.latency)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    live = computes(SimpleRecords(shots))

    print(f"python {platform.python_version()} on {platform.machine()}, {os.cpu_count()} CPUs ({len(os.sched_getaffinity(0))} usable), "
          f"load {' '.join('%.2f' % x for x in os.getloadavg())}", flush=True)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        if k in os.environ:
            print(f"  {k}={os.environ[k]}")
    print(f"{len(shots)} shots from {args.log}; checkpoint {ck}; noise {args.noise}", flush=True)

    rows = [("live (the log)", live, None)]
    stop = threading.Event()
    if args.extra_thread and ({"thread", "process"} & set(modes)):
        extra_thread(args.extra_thread[0], args.extra_thread[1], stop)
    clock = time.perf_counter
    for mode in modes:
        t0 = time.time()
        if mode == "alone":
            rt = make_runtime(a, threaded=False)
            play(rt, shots, clock, Feeder(clock, threaded=False), realtime=False)
            rows.append(("alone", computes(rt), None))
            rt.close()
        elif mode == "thread":
            rt = make_runtime(a, threaded=True)
            if args.switch_ms is not None:
                sys.setswitchinterval(args.switch_ms / 1000.0)
            sw = sys.getswitchinterval() * 1000
            loop = play(rt, shots, clock, Feeder(clock, threaded=True), realtime=True)
            rows.append((f"thread (switch {sw:g} ms)", computes(rt), loop))
            rt.close()
        elif mode == "process":
            ctx = mp.get_context("spawn")
            q_out, q_in = ctx.Queue(), ctx.Queue()
            p = ctx.Process(target=child, args=(a, shots, q_out, q_in), daemon=True)
            p.start()
            rt = make_runtime(a, threaded=True)
            rt.pipe._job = lambda sh, T: None  # this process only runs the loop: no plans here
            assert q_out.get(timeout=300) == "ready"
            t_start = clock() + 0.5
            q_in.put(t_start)
            done = threading.Event()
            res = {}

            def wait_child():
                res["c"] = q_out.get()
                done.set()
            threading.Thread(target=wait_child, daemon=True).start()
            while clock() < t_start:
                time.sleep(0.001)
            loop = play(rt, shots, clock, Feeder(clock, threaded=True), realtime=True, stop=done)
            p.join(timeout=10)
            rows.append(("process", res["c"], loop))
            rt.close()
        else:
            sys.exit(f"unknown mode {mode}")
        print(f"  {mode}: done in {time.time() - t0:.0f} s", flush=True)
    stop.set()

    print("\nestimator + planner job, ms (p50 p95 max)        first plan            re-plans      jobs")
    for name, (first, re), _ in rows:
        print(f"  {name:<30} {stats(first)}   {stats(re)}   {len(first) + len(re):5d}")
    print("\nthe 50 Hz loop, ms (p50 p95 max)                 woke late         work per step    steps over 20 ms")
    for name, _, loop in rows:
        if loop is not None:
            late, work = np.asarray(loop[0]), np.asarray(loop[1])
            over = int(np.sum(late + work > DT))
            print(f"  {name:<30} {stats(late, 1000)}   {stats(work, 1000)}   {over:5d} of {len(work)}")
    return 0


class SimpleRecords:
    """The log's shot records where computes() expects a runtime."""

    def __init__(self, shots):
        self.shots = shots


if __name__ == "__main__":
    sys.exit(main())
