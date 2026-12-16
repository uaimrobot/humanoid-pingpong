"""See the table and the robots in a 3D window on the Motive PC (Windows or Linux), live: is everything where it really is?

    py -3.12 -m pip install mujoco                                        # once
    python scripts/deploy/run_motive_pc.py run --view                     # one terminal (--robot robot_1: one robot)
    python scripts/deploy/mujoco_viewer.py --toes 0.40                    # another; either one may be started first or restarted

What it shows: the table with the net, its corner stickers as Motive sees them (green); each robot's zero point on the floor with its x
(red, toward the opponent), y (green, left) and z (blue, up); the robot with its torso_link and pelvis axes; the ball (steadied, ball_picture.py; the
faint dots are the raw centres the robot gets, whose own estimator smooths them). --toes draws the tape
line that far (m) from each robot's table edge. While a robot swings: the planned hit, a purple disc of the paddle's size where its planner wants
the paddle at the hit, as it should be turned; it moves when the planner re-plans, stays for a moment after the hit, and then says how
close the paddle came (the closest within 0.1 s of the hit, as analyze_shots.py measures it; no better than the calibration is).

torso_link comes from Motive (the stickers + the calibrated mount). The PELVIS and the legs need the robot's own joint angles: its player
sends them back while this window is open, so start it on the robot, without torque:
    python scripts/run_pingpong.py -c g1_pingpong_real --checkpoint $CK --dry-run --pose-body torso
Until then the legs are see-through (drawn straight) and no pelvis is shown.

The numbers at the top left are for a tape measure: how far each toe tip is from the table's edge (along the floor, from straight below it),
how high the soles are (0 when the robot stands on the floor), and the tilt that Motive and the robot's IMU disagree by. They are right only
once the torso mount is measured (torso_calibration.py --toes); with the ROUGH one they show how rough it is.

The robot is drawn from the simple shapes of its model, not its CAD meshes. Nothing here reaches the robots' motors."""

import argparse
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections import deque
from copy import deepcopy
from pathlib import Path

import numpy as np

ROOT = next((p for p in Path(__file__).resolve().parents if (p / "pingpong" / "__init__.py").exists()), None)
if ROOT is None:
    sys.exit(f"{Path(__file__).name}: no pingpong/ package folder above {Path(__file__).resolve().parent}")
sys.path.insert(0, str(ROOT))
from pingpong import config, paths  # noqa: E402
from pingpong.deploy.body_fk import BodyFK  # noqa: E402
from pingpong.deploy.pelvis_height import FEET  # noqa: E402
from pingpong.deploy.table_frame import mat_to_quat_xyzw, quat_xyzw_to_mat  # noqa: E402
from pingpong.deploy.toe_line import ToeStand, rot_z  # noqa: E402
from pingpong.deploy.torso_pose import TORSO_BODY, pelvis_from_torso  # noqa: E402
from pingpong.deploy.view_link import PORT, ViewReceiver  # noqa: E402

N_ROBOTS = 2
COLORS = ((0.25, 0.55, 0.95), (0.95, 0.70, 0.20))  # robot 1 blue, robot 2 yellow
LOST = (0.85, 0.15, 0.15)
PLAN = (0.75, 0.10, 0.85)  # the planned hit
PLAN_STAYS, AT_HIT = 1.5, 0.1  # s: the planned hit stays this long after it; the paddle's closest approach is looked for this close to it
PADDLE = "right_paddle_face"
SOLID, GUESSED = 0.45, 0.12  # how solid the robot is drawn (its axes are inside it), and its legs while their angles are unknown
SILENT = 1.0  # s without a message: said in the window
AVERAGE = 60  # messages (1 s) whose middle value the numbers are


def robot_body(prefix, rgb):
    """The G1's body tree from the model's text, without its meshes: the collision shapes, a thin link between the joints, a paddle."""
    root = ET.parse(str(paths.MJCF_DIR / f"{paths.MJCF_NAME}.xml")).getroot()
    body = deepcopy(next(b for b in root.iter("body") if b.get("name") == "pelvis"))
    for b in [body, *body.iter("body")]:
        for g in b.findall("geom"):
            if g.get("type", "mesh") == "mesh" or g.get("class") != "collision":
                b.remove(g)
            else:
                g.attrib.pop("class")
        for s in b.findall("site"):
            b.remove(s)
        for c in b.findall("body"):
            p = np.array([float(v) for v in c.get("pos", "0 0 0").split()])
            if np.linalg.norm(p) > 0.03 and not c.get("name").endswith(("contact_point", "paddle_face")):
                ET.SubElement(b, "geom", type="capsule", size="0.028", fromto="0 0 0 " + " ".join(f"{v:.5f}" for v in p))
        if b.get("name") == "right_paddle_face":
            ET.SubElement(b, "geom", type="cylinder", size="0.075 0.006", euler="1.5708 0 0", rgba="0.8 0.2 0.15 1")
        if b.get("name") == TORSO_BODY:  # a nose: which way it faces
            ET.SubElement(b, "geom", type="box", size="0.03 0.012 0.012", pos="0.10 0 0.42")
    for e in body.iter():
        if e.get("name"):
            e.set("name", prefix + e.get("name"))
        if e.tag == "geom":
            e.attrib.update(contype="0", conaffinity="0", group="1")
            if e.get("rgba") is None:
                e.set("rgba", "%g %g %g 1" % rgb)
    return root, body


def scene_xml():
    """The whole picture as one MuJoCo model: the table and the net where table.yaml has them (the first robot's frame) and two robots."""
    c = config.table()
    T, N = c["table"], c["net"]
    x0, L, W, h = T["near_edge_x"], T["length"], T["width"], T["height"]
    out = ET.Element("mujoco", model="table and robots")
    ET.SubElement(out, "compiler", angle="radian")
    v = ET.SubElement(out, "visual")
    ET.SubElement(v, "global", offwidth="1600", offheight="1000")
    ET.SubElement(v, "headlight", ambient="0.45 0.45 0.45", diffuse="0.5 0.5 0.5")
    a = ET.SubElement(out, "asset")
    ET.SubElement(a, "texture", name="sky", type="skybox", builtin="gradient", rgb1="0.75 0.82 0.9", rgb2="0.95 0.96 0.98", width="64", height="64")
    ET.SubElement(a, "texture", name="floor", type="2d", builtin="checker", rgb1="0.80 0.80 0.80", rgb2="0.74 0.74 0.74", width="200", height="200")
    ET.SubElement(a, "material", name="floor", texture="floor", texrepeat="1 1", texuniform="true")  # squares of 0.5 m
    w = ET.SubElement(out, "worldbody")
    ET.SubElement(w, "light", pos=f"{x0 + L / 2} 0 4", dir="0 0 -1", diffuse="0.4 0.4 0.4")
    box = lambda pos, size, rgba: ET.SubElement(w, "geom", type="box", pos="%g %g %g" % pos, size="%g %g %g" % size, rgba=rgba, contype="0", conaffinity="0")  # noqa: E731
    ET.SubElement(w, "geom", type="plane", size="6 5 0.1", material="floor", pos=f"{x0 + L / 2} 0 0", contype="0", conaffinity="0")
    xm = x0 + L / 2
    box((xm, 0, h - 0.0125), (L / 2, W / 2, 0.0125), "0.08 0.27 0.50 0.85")
    for y, t in ((0, 0.0015), (W / 2 - 0.01, 0.01), (-W / 2 + 0.01, 0.01)):
        box((xm, y, h + 0.0005), (L / 2, t, 0.0005), "1 1 1 1")
    for x in (x0 + 0.01, x0 + L - 0.01):
        box((x, 0, h + 0.0005), (0.01, W / 2, 0.0005), "1 1 1 1")
    box((xm, 0, h + N["height"] / 2), (0.002, W / 2 + N["overhang"], N["height"] / 2), "0.95 0.95 0.95 0.45")
    for x in (x0 + 0.25, x0 + L - 0.25):
        for y in (-W / 2 + 0.15, W / 2 - 0.15):
            box((x, y, (h - 0.025) / 2), (0.02, 0.02, (h - 0.025) / 2), "0.3 0.3 0.3 1")
    for i in range(N_ROBOTS):
        root, body = robot_body(f"r{i}_", COLORS[i])
        if i == 0:
            out.insert(1, root.find("default"))
        w.append(body)
    return ET.tostring(out, encoding="unicode")


class Picture:
    """The newest message of run_motive_pc.py as the model's pose, the extra marks and the numbers."""

    def __init__(self, toes=None):
        import mujoco

        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_string(scene_xml())
        self.d = mujoco.MjData(self.m)
        self.T = config.table()["table"]
        self.toes, self.msg, self.t_msg = toes, None, None
        self.torso_fk, self.stand = BodyFK([TORSO_BODY]), ToeStand()
        self.waist = self.torso_fk.joints(TORSO_BODY)
        self.plan = {}  # robot -> the planned hit: p, n, tts, swing, t (when that came), path [(tts, the paddle's centre)], miss (m)
        self.poses, self.pelvis, self.num, self.trail = {}, {}, {}, (None, 0, [])  # (robot, body) -> pose; robot -> numbers of the last second
        self.path, self.flying = [], False  # the steadied ball of the latest flight at a robot
        name = lambda kind, n: mujoco.mj_name2id(self.m, kind, n)  # noqa: E731
        self.free, self.adr, self.geoms, self.upper = [], [], [], []
        for i in range(N_ROBOTS):
            self.free.append(int(self.m.jnt_qposadr[name(mujoco.mjtObj.mjOBJ_JOINT, f"r{i}_floating_base_joint")]))
            own = [j for j in range(self.m.njnt) if mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, j).startswith(f"r{i}_") and self.m.jnt_type[j] != 0]
            self.adr.append({mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, j)[3:]: int(self.m.jnt_qposadr[j]) for j in own})
            pel, tor = name(mujoco.mjtObj.mjOBJ_BODY, f"r{i}_pelvis"), name(mujoco.mjtObj.mjOBJ_BODY, f"r{i}_{TORSO_BODY}")
            below = lambda g, top: self._below(self.m.geom_bodyid[g], top)  # noqa: E731
            self.geoms.append([g for g in range(self.m.ngeom) if below(g, pel)])
            self.upper.append({g for g in self.geoms[i] if below(g, tor)})
        self.rgba = self.m.geom_rgba.copy()
        self.draw_robots(None)

    def _below(self, b, top):
        while b > 0 and b != top:
            b = self.m.body_parentid[b]
        return b == top

    # ---- a message ----------------------------------------------------------------------------------------------------------
    def update(self, d, now):
        self.msg, self.t_msg = d, now
        for i, shot, *p in d["samples"]:
            if self.trail[:2] != (i, shot):
                self.trail = (i, shot, [])
            self.trail[2].append(p)
        if d["balls"] and d.get("ball") and d["ball"]["shot"]:
            if not self.flying:
                self.path = []
            self.path.append(d["balls"][0])
        self.flying = bool(d["balls"] and d.get("ball") and d["ball"]["shot"])
        for i, r in enumerate(d["robots"][:N_ROBOTS]):
            for k in ("torso", "pelvis"):
                if r[k] is not None:
                    self.poses[i, k] = (np.array(r[k][0]), quat_xyzw_to_mat(r[k][1]))
            self.pelvis.pop(i, None)
            if r["torso"] is not None and r["joints"] is not None:
                self._from_joints(i, r)
            elif i in self.num and r["joints"] is None:
                del self.num[i]
        self.draw_robots(d)
        for i, r in enumerate(d["robots"][:N_ROBOTS]):
            self._planned(i, r.get("plan") if i in self.pelvis else None, now)

    def _planned(self, i, plan, now):
        """The planned hit of the swing robot i plays, and how close its paddle came."""
        s = self.plan.get(i)
        if plan is not None:
            if s is None or s["over"] or plan["tts"] > s["tts"] + 0.5:
                s = self.plan[i] = dict(path=[], miss=None, over=False)
            s.update(p=np.array(plan["p"]), n=np.array(plan["n"]), tts=plan["tts"], swing=plan["swing"], t=now)
            if abs(plan["tts"]) <= AT_HIT + 0.05:
                s["path"].append((plan["tts"], self.d.body(f"r{i}_{PADDLE}").xpos.copy()))
        if s is None:
            return
        s["over"] = s["over"] or plan is None
        if s["miss"] is None and len(s["path"]) > 1 and s["path"][0][0] > 0 and (s["over"] or s["tts"] <= -AT_HIT):
            at, P = np.array([x[0] for x in s["path"]]), np.array([x[1] for x in s["path"]])
            if at[-1] <= 0:
                g = np.linspace(max(at[-1], -AT_HIT), min(at[0], AT_HIT), 200)
                P = np.stack([np.interp(-g, -at, P[:, k]) for k in range(3)], 1)  # (at falls with time)
                s["miss"] = float(np.linalg.norm(P - s["p"], axis=1).min())
        if now - s["t"] > PLAN_STAYS or (s["over"] and s["tts"] > 0):  # (dropped before its hit)
            del self.plan[i]

    def own(self, r, p, R):
        """A pose of the picture (the first robot's frame) in robot r's own table frame."""
        x, y, yaw = r["home"]
        Z = rot_z(-yaw)
        return Z @ (np.asarray(p) - [x, y, 0.0]), Z @ R

    def _from_joints(self, i, r):
        """The pelvis and the feet from the torso Motive sees and the robot's joint angles; the numbers for the tape measure."""
        q = dict(zip(r["joints"]["names"], r["joints"]["q"]))
        if any(j not in q for j in [*self.waist, *self.stand.legs]):
            return
        p, R = pelvis_from_torso(*self.poses[i, "torso"], *self.torso_fk.pose(TORSO_BODY, q))
        self.pelvis[i] = (p, R, q)
        pt, Rt = self.own(r, *self.poses[i, "torso"])
        pp, Rp = self.own(r, p, R)
        feet = []
        for f in FEET:
            a, B = self.stand.fk.foot_pose(f, q)
            P = pp + (a + self.stand.ends[f] @ B.T) @ Rp.T
            feet += [self.T["near_edge_x"] - (P[:, 0] + self.stand.radii[f]).max(), (P[:, 2] - self.stand.radii[f]).min()]
        g = np.asarray(r["joints"]["gravity"], float)
        tilt = np.degrees(np.arccos(np.clip(-(Rp.T @ [0.0, 0.0, 1.0]) @ g / max(np.linalg.norm(g), 1e-9), -1.0, 1.0)))
        yaw = lambda A: np.degrees(np.arctan2(A[1, 0], A[0, 0]))  # noqa: E731
        self.num.setdefault(i, deque(maxlen=AVERAGE)).append([*pt, yaw(Rt), *pp, yaw(Rp), *feet, tilt])

    # ---- the model's pose and colours ----------------------------------------------------------------------------------------
    def draw_robots(self, d, silent=False):
        m, q = self.m, self.d.qpos
        robots = d["robots"][:N_ROBOTS] if d else []
        for i in range(N_ROBOTS):
            G = self.geoms[i]
            pose = self.poses.get((i, "torso")) or self.poses.get((i, "pelvis"))
            if i >= len(robots) or pose is None:
                m.geom_rgba[G, 3] = 0.0  # not in the set-up, or never seen yet
                continue
            r = robots[i]
            body = "torso" if (i, "torso") in self.poses else "pelvis"
            known = i in self.pelvis
            angles = self.pelvis[i][2] if known else {}
            for j, a in self.adr[i].items():
                q[a] = angles.get(j, 0.0)
            if known:
                p, R = self.pelvis[i][:2]
            elif body == "torso":
                p, R = pelvis_from_torso(*pose, *self.torso_fk.pose(TORSO_BODY, {j: 0.0 for j in self.waist}))
            else:
                p, R = pose
            x, y, z, w = mat_to_quat_xyzw(R)
            q[self.free[i]:self.free[i] + 7] = [*p, w, x, y, z]
            lost = silent or r[body] is None
            m.geom_rgba[G] = self.rgba[G]
            if lost:
                m.geom_rgba[G, :3] = LOST
            m.geom_rgba[G, 3] = SOLID
            if not known:  # its legs are a guess: see-through
                m.geom_rgba[[g for g in G if g not in self.upper[i]], 3] = GUESSED
        self.mj.mj_kinematics(m, self.d)
        self.mj.mj_comPos(m, self.d)
        self.mj.mj_camlight(m, self.d)

    # ---- marks: axes, stickers, the ball, names --------------------------------------------------------------------------------
    def marks(self, scn, now):
        """Adds them to a mjvScene (the window's user_scn)."""
        G, eye = self.mj.mjtGeom, np.eye(3)

        def add(kind, size, pos, rgba, R=eye, label=""):
            if scn.ngeom < scn.maxgeom:
                g = scn.geoms[scn.ngeom]
                self.mj.mjv_initGeom(g, kind, np.array([*size, 0, 0, 0][:3], float), np.asarray(pos, float), np.asarray(R, float).reshape(-1),
                                     np.asarray(rgba, np.float32))
                g.label = label
                scn.ngeom += 1

        def axes(p, R, n, width, label, at=None):  # at: where the label goes, in these axes (default: the origin)
            for k, c in enumerate(((0.9, 0.1, 0.1, 1), (0.1, 0.7, 0.1, 1), (0.15, 0.3, 1.0, 1))):
                if scn.ngeom < scn.maxgeom:
                    g = scn.geoms[scn.ngeom]
                    self.mj.mjv_initGeom(g, G.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).reshape(-1), np.asarray(c, np.float32))
                    self.mj.mjv_connector(g, G.mjGEOM_ARROW, width, np.asarray(p, float), np.asarray(p, float) + n * R[:, k])
                    scn.ngeom += 1
            add(G.mjGEOM_SPHERE, (width * 1.6,), p, (0.1, 0.1, 0.1, 1), label=label if at is None else "")
            if at is not None:
                add(G.mjGEOM_SPHERE, (0.001,), np.asarray(p, float) + R @ np.asarray(at, float), (0.1, 0.1, 0.1, 1), label=label)

        d = self.msg
        if d is None:
            add(G.mjGEOM_SPHERE, (0.001,), (self.T["near_edge_x"] + self.T["length"] / 2, 0, 1.4), (1, 1, 1, 1), label="waiting for: run_motive_pc.py run --view")
            return
        silent = now - self.t_msg > SILENT
        for i, r in enumerate(d["robots"][:N_ROBOTS]):
            x, y, yaw = r["home"]
            Z = rot_z(yaw)
            axes((x, y, 0.004), Z, 0.30, 0.010, f"{r['name']} zero")
            if self.toes is not None:
                add(G.mjGEOM_BOX, (0.004, 0.5, 0.001), Z @ [self.T["near_edge_x"] - self.toes, 0, 0.001] + [x, y, 0], (0.95, 0.8, 0.0, 1), Z)
            body = "torso" if (i, "torso") in self.poses else "pelvis"
            if (i, body) not in self.poses:
                continue
            p, R = self.poses[i, body]
            axes(p, R, 0.38, 0.008, "torso_link" if body == "torso" else "pelvis", at=(0.38, 0, 0.05))
            if i in self.pelvis:  # (4 cm below torso_link: shorter and thicker, its label on the other side)
                axes(self.pelvis[i][0], self.pelvis[i][1], 0.24, 0.013, "pelvis", at=(0.24, 0, -0.07))
            add(G.mjGEOM_SPHERE, (0.001,), p + [0, 0, 0.65], (1, 1, 1, 1), label=r["name"] + (" NOT TRACKED" if r[body] is None or silent else "")
                + (f": {r['note']}" if r["note"] else ""))
            s = self.plan.get(i)
            if s is not None and not silent:
                z = s["n"] / max(np.linalg.norm(s["n"]), 1e-9)
                x = np.cross([0.0, 0.0, 1.0], z) if abs(z[2]) < 0.9 else np.cross([1.0, 0.0, 0.0], z)
                x /= np.linalg.norm(x)
                add(G.mjGEOM_CYLINDER, (0.075, 0.003), s["p"], (*PLAN, 0.6), np.array([x, np.cross(z, x), z]).T)
                add(G.mjGEOM_SPHERE, (0.012,), s["p"], (*PLAN, 1.0), label=f"{s['swing']}: hit in {s['tts']:.2f} s" if s["tts"] > 0 else
                    "planned hit" + ("" if s["miss"] is None else f": the paddle passed {100 * s['miss']:.1f} cm from it"))
        for pts, size, c in ((d["markers"], 0.012, (0.1, 0.9, 0.2, 1)), (d["balls"], 0.02, (1.0, 0.45, 0.0, 1)), (self.path[-120:], 0.006, (1.0, 0.45, 0.0, 0.8)),
                             (self.trail[2][-120:], 0.004, (0.5, 0.5, 0.5, 0.35))):
            for p in pts:
                add(G.mjGEOM_SPHERE, (size,), p, c)

    # ---- numbers ---------------------------------------------------------------------------------------------------------------
    def numbers(self, now):
        """[(what, value)] for the corner of the window."""
        d = self.msg
        if d is None:
            return [("waiting for", "run_motive_pc.py run --view")]
        out = [("NO DATA", f"for {now - self.t_msg:.0f} s: this picture is old")] if now - self.t_msg > SILENT else []
        for i, r in enumerate(d["robots"][:N_ROBOTS]):
            out.append((r["name"], r["note"] or "ok"))
            if r["torso"] is None and r["pelvis"] is None:
                out.append(("  tracked", "NO"))
                continue
            place = lambda v: f"x {v[0]:+.3f}  y {v[1]:+.3f}  z {v[2]:.3f} m  heading {v[3]:+.1f} deg"  # noqa: E731
            if not self.num.get(i):
                for k, label in (("torso", "  torso_link"), ("pelvis", "  pelvis")):
                    if r[k] is not None:
                        p, R = self.own(r, *self.poses[i, k])
                        out.append((label, place([*p, np.degrees(np.arctan2(R[1, 0], R[0, 0]))])))
                if r["pelvis"] is None:
                    out.append(("  pelvis, legs", "unknown: start the player on the robot (--dry-run)"))
                continue
            v = np.median(np.array(self.num[i]), axis=0)
            out += [("  torso_link", place(v[0:4])), ("  pelvis", place(v[4:8])),
                    ("  toes to table edge", f"left {v[8]:.3f}  right {v[10]:.3f} m"),
                    ("  soles above floor", f"left {1000 * v[9]:+.0f}  right {1000 * v[11]:+.0f} mm"),
                    ("  tilt, Motive vs IMU", f"{v[12]:.1f} deg")]
        b = d.get("ball")
        out.append(("ball", "not seen" if b is None else f"{b['k']:.1f} stickers" + (", flying at a robot" if b["shot"] else "" if b["jitter"] is None else
                                                                                  f", raw jitter {1000 * b['jitter']:.1f} mm (lying still)")))
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--toes", type=float, default=None, metavar="M", help="draw the tape line this far (m) from each robot's table edge")
    ap.add_argument("--listen", default=f"127.0.0.1:{PORT}", metavar="HOST:PORT", help="where run_motive_pc.py --view connects to (default "
                    "%(default)s, this computer)")
    ap.add_argument("--look", choices=["all", "1", "2"], default="all", help="the first view: the whole table, or close to robot 1 / 2 from its side "
                    "(the mouse moves it)")
    ap.add_argument("--print", action="store_true", dest="print_", help="also print the numbers here every 2 s")
    a = ap.parse_args()
    try:
        import mujoco
        import mujoco.viewer
    except ImportError:
        sys.exit("mujoco_viewer: MuJoCo is not installed here: py -3.12 -m pip install mujoco")
    host, _, port = a.listen.rpartition(":")
    try:
        rx = ViewReceiver(host or "127.0.0.1", int(port))
    except OSError as e:
        sys.exit(f"mujoco_viewer: cannot listen on {a.listen} ({e}): is another viewer open?")
    pic, had, t_print = Picture(a.toes), False, 0.0
    print("mujoco_viewer: waiting for `run_motive_pc.py run --view`. Mouse: left = turn, right = move, wheel = closer", flush=True)
    try:
        with mujoco.viewer.launch_passive(pic.m, pic.d, show_left_ui=False, show_right_ui=False) as v:
            span = 2 * pic.T["near_edge_x"] + pic.T["length"]
            v.cam.lookat[:] = {"all": (span / 2, 0.0, 0.45), "1": (-0.30, 0.0, 0.62), "2": (span - 0.5, 0.0, 0.62)}[a.look]
            v.cam.distance, v.cam.azimuth, v.cam.elevation = (5.0, 115.0, -20.0) if a.look == "all" else (2.6, 100.0, -12.0)
            v.opt.geomgroup[1] = 1
            can_write = hasattr(v, "set_texts")
            while v.is_running():
                got = rx.poll(timeout=1 / 60)
                now = time.perf_counter()
                if (rx.conn is not None) != had:
                    had = rx.conn is not None
                    print("mujoco_viewer: run_motive_pc.py is connected" if had else "mujoco_viewer: run_motive_pc.py has gone, waiting", flush=True)
                with v.lock():
                    for d in got:
                        pic.update(d, now)
                    if pic.msg is not None and now - pic.t_msg > SILENT:
                        pic.draw_robots(pic.msg, silent=True)
                    v.user_scn.ngeom = 0
                    pic.marks(v.user_scn, now)
                rows = pic.numbers(now)
                if can_write:
                    v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, "\n".join(k for k, _ in rows), "\n".join(x for _, x in rows)))
                if (a.print_ or not can_write) and now - t_print > 2.0:
                    t_print = now
                    print("\n".join(f"{k:22s} {x}" for k, x in rows) + "\n", flush=True)
                v.sync()
    except KeyboardInterrupt:
        pass
    finally:
        rx.close()
        for _ in range(100):  # the window's own thread must be done before the model goes away
            if not any("_launch_internal" in str(getattr(t, "_target", "")) or t.name.startswith("mujoco") for t in threading.enumerate()):
                break
            time.sleep(0.02)
        time.sleep(0.2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
