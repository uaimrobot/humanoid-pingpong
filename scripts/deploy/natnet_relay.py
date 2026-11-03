"""Motive -> perception relay: reads Motive's NatNet stream with the lab's client (scripts/deploy/natnet_client.py, unicast) and sends
one RAW pingpong.deploy.mocap packet per frame to the perception program (scripts/deploy/run_perception.py, UDP 7770 by default).
Runs on any computer that can reach Motive; simplest on the control PC next to perception (then --to 127.0.0.1).

    python scripts/deploy/natnet_relay.py            # the lab: Motive 192.168.123.200, this computer 192.168.123.164, to 127.0.0.1:7770

Per frame it sends, in z-up coordinates (Motive streams y-up by default: --up y turns them, the same change of axes for positions
and orientations; with Motive > Streaming > Up Axis = Z, give --up z):
    pelvis   the rigid body named --pelvis (default "pelvis"): position and quaternion x y z w; none while Motive does not track it
    table    the markers of the rigid body named --table (default "table"): the labeled markers whose model id is that rigid body's,
             measured ones only (occluded markers are Motive's guess from the rigid body, not measurements); sent apart from the
             unlabeled markers, so they never pass for the ball, and perception watches them for the table moving
    markers  every UNLABELED marker (not occluded); the ball is among them - a ball with dot stickers gives one per sticker seen,
             perception makes them one ball (run_perception.py --ball stickers). Do not make the ball a rigid body.
    age      Motive's latency (camera mid-exposure to transmit: the frame's timestamps, in Motive's clock ticks; the tick rate is
             measured from the frames: ticks over Motive's timestamp in seconds) + this relay's own time. The network hop to here is
             not in it (well under 1 ms on the lab's network). Until the rate is measured (0.5 s), or if the timestamps are missing,
             --latency is used.

Motive's streaming settings: Unicast; Rigid Bodies, Labeled Markers and Unlabeled Markers on; units metres; the ground plane set with
the calibration square, so that the floor is at height 0. Status every 2 s: Motive's frame rate, its latency, whether the pelvis is
tracked, table markers and unlabeled markers per frame. Check on a real stream (then calibrate, scripts/deploy/run_perception.py):
    * the pelvis moves 1:1 when you carry the robot, and perception's `run` prints heading ~0 deg with the robot at home facing the
      table (else the pelvis rigid body's axes are not the pelvis's: in Motive, x forward, z up - or y up in y-up streaming);
    * table markers per frame = the table rigid body's markers (8 in the lab); the ball shows up as unlabeled markers.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = next((p for p in Path(__file__).resolve().parents if (p / "pingpong" / "__init__.py").exists()), None)
if ROOT is None:
    sys.exit(f"{Path(__file__).name}: no pingpong/ package folder above {Path(__file__).resolve().parent} - copy pingpong/, "
             "configs/hardware/ and calibration/ next to scripts/ (the folder layout of pingpong-version-0)")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from natnet_client import DEFAULT_COMMAND_PORT, NatNetClient  # noqa: E402

from pingpong.deploy.mocap import MocapSender  # noqa: E402

# Motive's axes -> z-up: y-up (Motive's default) is turned +90 deg about x: (x, y, z) -> (x, -z, y)
AXES = {"y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]), "z": np.eye(3)}


class Relay:
    """NatNet frames -> what one raw packet carries (z-up). Kept apart from the socket loop so it can be tested on its own."""

    def __init__(self, pelvis_name="pelvis", table_name="table", up="y", latency=0.012, rate_after=0.5):
        self.pelvis_name, self.table_name, self.C = pelvis_name, table_name, AXES[up]
        self.latency_default, self.rate_after = latency, rate_after
        self.tick_hz = None  # Motive's clock rate, measured
        self._first = None  # (timestamp s, mid-exposure ticks) of the first frame with timestamps
        self.n = self.n_pelvis = self.n_default_latency = 0
        self.n_table, self.n_unlabeled, self.lat_sum = 0, 0, 0.0
        self.warned_table = False

    def _latency(self, fr):
        if fr.stamp_mid_exposure and fr.stamp_transmit and fr.timestamp > 0:
            if self._first is None:
                self._first = (fr.timestamp, fr.stamp_mid_exposure)
            elif self.tick_hz is None and fr.timestamp - self._first[0] >= self.rate_after:
                hz = (fr.stamp_mid_exposure - self._first[1]) / (fr.timestamp - self._first[0])
                if 1e5 < hz < 1e11:
                    self.tick_hz = hz
            if self.tick_hz:
                lat = (fr.stamp_transmit - fr.stamp_mid_exposure) / self.tick_hz
                if 0.0 <= lat < 0.2:
                    return lat
        self.n_default_latency += 1
        return self.latency_default

    def convert(self, fr):
        """One NatNet Frame -> (t_motive, pelvis_pos, pelvis_quat_xyzw, table_markers (k, 3) or None, unlabeled (n, 3), latency_s)."""
        C = self.C
        rbs = {rb.name: rb for rb in fr.rigid_bodies if rb.name}
        pos = quat = None
        pel = rbs.get(self.pelvis_name)
        if pel is not None and pel.tracking_valid:
            pos = C @ np.asarray(pel.pos, float)
            q = np.asarray(pel.rot, float)
            quat = np.concatenate([C @ q[:3], q[3:]])  # the same rotation, its axis in the new coordinates
            self.n_pelvis += 1
        table = None
        tb = rbs.get(self.table_name) if self.table_name else None
        if tb is not None:
            pts = [m.pos for m in fr.markers if m.model_id == tb.id and not m.unlabeled and not m.occluded]
            if pts:
                table = np.asarray(pts, float) @ C.T
                self.n_table += len(pts)
            elif not self.warned_table:
                self.warned_table = True
                print(f"natnet_relay: rigid body {self.table_name!r} is tracked but none of its markers is in the labeled-marker list: "
                      "Motive > Streaming > Labeled Markers on?", file=sys.stderr, flush=True)
        if fr.markers:
            unl = [m.pos for m in fr.markers if (m.unlabeled or m.model_id == 0) and not m.occluded]
        else:  # an older stream without the labeled-marker list
            unl = list(fr.other_markers)
        markers = np.asarray(unl, float).reshape(-1, 3) @ C.T
        self.n_unlabeled += len(markers)
        lat = self._latency(fr)
        self.lat_sum += lat
        self.n += 1
        return fr.timestamp, pos, quat, table, markers, lat


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="192.168.123.200", help="Motive's address (default %(default)s)")
    ap.add_argument("--client", default="192.168.123.164", help="this computer's address on Motive's network (default %(default)s; "
                    "'' = any)")
    ap.add_argument("--command-port", type=int, default=DEFAULT_COMMAND_PORT)
    ap.add_argument("--to", default="127.0.0.1", help="the perception computer (default %(default)s)")
    ap.add_argument("--port", type=int, default=7770, help="perception's raw port (default %(default)s)")
    ap.add_argument("--pelvis", default="pelvis", help="the pelvis rigid body's name in Motive")
    ap.add_argument("--table", default="table", help="the table rigid body's name in Motive ('' if the table is not a rigid body)")
    ap.add_argument("--up", choices=["y", "z"], default="y", help="Motive's streaming up axis (default y, Motive's own)")
    ap.add_argument("--latency", type=float, default=0.012, help="s, used until Motive's clock rate is measured")
    ap.add_argument("--status-every", type=float, default=2.0)
    a = ap.parse_args()
    tx = MocapSender(a.to, a.port)
    relay = Relay(a.pelvis, a.table, a.up, a.latency)
    print(f"natnet_relay: Motive {a.server}:{a.command_port} (unicast, {a.up}-up) -> {a.to}:{a.port}", flush=True)
    t_status, n_last = time.perf_counter(), 0
    seen = {}
    try:
        nn = NatNetClient(a.server, a.client, a.command_port)
        try:
            nn.open()
        except OSError as e:
            sys.exit(f"natnet_relay: cannot open a socket on {a.client or 'any address'} ({e}): is --client this computer's address? "
                     "(--client '' takes any)")
        try:
            for fr in nn.frames():
                t_rx = time.perf_counter()
                t_motive, pos, quat, table, markers, lat = relay.convert(fr)
                tx.send(t_motive, lat + (time.perf_counter() - t_rx), pos, quat, markers, table_markers=table)
                now = time.perf_counter()
                if now - t_status >= a.status_every:
                    n = relay.n - n_last
                    for k in ("n_pelvis", "n_table", "n_unlabeled", "lat_sum", "n_default_latency"):
                        seen[k], v = getattr(relay, k), getattr(relay, k) - seen.get(k, 0)
                        seen["d_" + k] = v
                    names = sorted(rb.name or f"id {rb.id}" for rb in fr.rigid_bodies)
                    print(f"[relay] {n / (now - t_status):5.0f} frames/s from {nn.server_name or 'Motive'} (NatNet "
                          f"{nn.natnet_version[0]}.{nn.natnet_version[1]}); latency {seen['d_lat_sum'] / max(n, 1) * 1e3:.1f} ms"
                          + (" (the --latency default: Motive's clock not measured yet)" if seen["d_n_default_latency"] else "")
                          + f"; pelvis {seen['d_n_pelvis'] / max(n, 1):.0%}; table markers {seen['d_n_table'] / max(n, 1):.1f}/frame; "
                          f"unlabeled {seen['d_n_unlabeled'] / max(n, 1):.1f}/frame; rigid bodies {names}; bad packets {nn.bad_packets}",
                          flush=True)
                    t_status, n_last = now, relay.n
        finally:
            nn.close()
    except KeyboardInterrupt:
        pass
    finally:
        tx.close()


if __name__ == "__main__":
    main()
