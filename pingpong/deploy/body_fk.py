"""Forward kinematics of the robot model's MJCF, read as text (no MuJoCo, no meshes: the robot carries only the .xml). Bodies are given
in the PELVIS frame (the floating base's) from the hinge joints' angles.

    fk = BodyFK(["right_paddle_face"])                       # assets/mjcf/g1_29dof_paddle.xml
    p, R = fk.pose("right_paddle_face", {name: angle})       # position, rotation in the pelvis frame

Used by pelvis_height.py (the soles) and the runtime's shot recorder (the paddle face).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from pingpong import paths


def _vec(s, default):
    return np.array([float(v) for v in s.split()], float) if s else np.array(default, float)


def quat_wxyz_to_mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _axis_angle(axis, a):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class BodyFK:
    def __init__(self, bodies, mjcf=None):
        root = ET.parse(str(mjcf or paths.MJCF_DIR / f"{paths.MJCF_NAME}.xml")).getroot()
        self._defaults = {}  # class -> (parent class, {tag: {attr: value}})
        top = root.find("default")
        if top is not None:
            self._read_defaults(top, None)
        self.wanted = set(bodies)
        self.chain = {}  # body -> [(pos, R, joint name or None, axis)] from the pelvis down
        self.elements = {}  # body -> its XML element (its geoms, sites)
        pelvis = next(b for b in root.iter("body") if b.get("name") == "pelvis")
        self._walk(pelvis, [], pelvis.get("childclass"))
        missing = sorted(self.wanted - set(self.chain))
        if missing:
            raise ValueError(f"the MJCF has no {missing} below the pelvis")

    def _read_defaults(self, el, parent):
        cls = el.get("class", "main")
        self._defaults[cls] = (parent, {c.tag: dict(c.attrib) for c in el if c.tag != "default"})
        for c in el.findall("default"):
            self._read_defaults(c, cls)

    def _default(self, cls, tag, attr):
        while cls is not None and cls in self._defaults:
            parent, d = self._defaults[cls]
            if attr in d.get(tag, {}):
                return d[tag][attr]
            cls = parent
        return None

    def _walk(self, body, chain, childclass):
        childclass = body.get("childclass", childclass)
        links = list(chain)
        if body.get("name") != "pelvis":
            pos = _vec(body.get("pos"), (0, 0, 0))
            R = quat_wxyz_to_mat(_vec(body.get("quat"), (1, 0, 0, 0)))
            joints = [j for j in body.findall("joint") if j.get("type", "hinge") == "hinge"]
            if len(joints) > 1 or (joints and np.any(_vec(joints[0].get("pos"), (0, 0, 0)))):
                raise ValueError(f"{body.get('name')}: only one hinge at the body origin is supported")
            if joints:
                j = joints[0]
                axis = j.get("axis") or self._default(j.get("class", childclass), "joint", "axis") or "0 0 1"
                links.append((pos, R, j.get("name"), _vec(axis, (0, 0, 1))))
            else:
                links.append((pos, R, None, None))
        if body.get("name") in self.wanted:
            self.chain[body.get("name")] = links
            self.elements[body.get("name")] = body
        for c in body.findall("body"):
            self._walk(c, links, childclass)

    def joints(self, body):
        """The hinge joints between the pelvis and the body."""
        return [jn for _, _, jn, _ in self.chain[body] if jn is not None]

    def pose(self, body, qd):
        """The body's frame in the pelvis frame (position, rotation) for joint angles qd {name: rad}."""
        p, R = np.zeros(3), np.eye(3)
        for pos, Rb, jn, axis in self.chain[body]:
            p = p + R @ pos
            R = R @ Rb
            if jn is not None:
                if jn not in qd:
                    raise KeyError(f"no angle for {jn}")
                R = R @ _axis_angle(axis, qd[jn])
        return p, R
