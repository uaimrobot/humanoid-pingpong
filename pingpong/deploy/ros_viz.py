"""Perception -> ROS 2 topics, to look at in rviz2 (scripts/deploy/run_perception.py --publish-data). ROS 2 Foxy or newer; rclpy is
imported here only, so perception runs without ROS when it does not publish. Configuration for rviz2: scripts/deploy/pingpong.rviz.

TF       optitrack -> pp_table     the calibration (static: where the table frame sits in OptiTrack's coordinates)
         pp_table  -> pp_pelvis    the pelvis pose (each publish)
Topics   (frame pp_table: the table frame - origin at home on the floor, x toward the opponent, y left, z up; metres)
  /pingpong/pelvis    geometry_msgs/PoseStamped        the pelvis pose
  /pingpong/ball      geometry_msgs/PointStamped       the incoming ball's centre (only while a shot is on)
  /pingpong/ball_centre geometry_msgs/PointStamped     the ball's centre whenever one is seen, shot or not (a ball held, rolled):
                                                       perception's ball candidate with the most markers (stickers: 3 or more)
  /pingpong/table     geometry_msgs/PolygonStamped     the table top's 4 corners
  /pingpong/markers   visualization_msgs/MarkerArray   the table (top, outline, net), home, the ball's centre (one orange 40 mm
                                                       sphere per ball candidate: one dot per ball, not per sticker), during a shot
                                                       a red shell on the tracked ball and its trail since the shot started, the
                                                       table rigid body's markers (green); with raw_markers also every unlabeled
                                                       marker (white: the ball's stickers, stray reflections)
Published at most `hz` times a second (the latest state; the trail keeps every sample). Stamps: the ROS clock at publishing (the
data are 10-30 ms older: OptiTrack's latency).
"""

from __future__ import annotations

import numpy as np

from pingpong.deploy.perception import START
from pingpong.deploy.table_frame import mat_to_quat_xyzw


class RosNode:
    """A ROS 2 node that draws in the table frame: the message classes (self.m), helpers that fill them, the table's markers."""

    def __init__(self, node_name, table_frame_id="pp_table", needs="--publish-data needs ROS 2",
                 how="`source /opt/ros/foxy/setup.bash`, then run with the system python3 (Foxy: Python 3.8), which also needs numpy and PyYAML"):
        try:
            import rclpy
            from builtin_interfaces.msg import Duration
            from geometry_msgs.msg import (Point, Point32, PointStamped, Polygon, PolygonStamped, Pose, PoseStamped, Quaternion,
                                           Transform, TransformStamped, Vector3)
            from std_msgs.msg import ColorRGBA, Header
            from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
            from tf2_ros.transform_broadcaster import TransformBroadcaster
            from visualization_msgs.msg import Marker, MarkerArray
        except ImportError as e:
            raise RuntimeError(f"{needs} ({e}): {how}") from e
        self.m = dict(Duration=Duration, Point=Point, Point32=Point32, PointStamped=PointStamped, Polygon=Polygon,
                      PolygonStamped=PolygonStamped, Pose=Pose, PoseStamped=PoseStamped, Quaternion=Quaternion, Transform=Transform,
                      TransformStamped=TransformStamped, Vector3=Vector3, ColorRGBA=ColorRGBA, Header=Header, Marker=Marker,
                      MarkerArray=MarkerArray)
        self.rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        self.node, self.fid = rclpy.create_node(node_name), table_frame_id
        self.tf = TransformBroadcaster(self.node)
        self.tf_static = StaticTransformBroadcaster(self.node)

    def set_table(self, frame):
        """The table's size from a calibration (TableFrame), else table.yaml's."""
        from pingpong import config

        T = config.table()["table"]
        self.n0 = float(T["near_edge_x"])
        self.L = float(frame.length or T["length"])
        self.W = float(frame.width or T["width"])
        self.h = float(frame.table_height or T["height"])
        self.net_h = float(config.table().get("net", {}).get("height", 0.1525))

    # ---- message helpers ----------------------------------------------------------------------------------------------------
    def _header(self, frame_id):
        return self.m["Header"](stamp=self.node.get_clock().now().to_msg(), frame_id=frame_id)

    def _point(self, p):
        return self.m["Point"](x=float(p[0]), y=float(p[1]), z=float(p[2]))

    def _quat(self, R):
        q = mat_to_quat_xyzw(np.asarray(R, float))
        return self.m["Quaternion"](x=float(q[0]), y=float(q[1]), z=float(q[2]), w=float(q[3]))

    def _transform(self, parent, child, p, R):
        m = self.m
        return m["TransformStamped"](header=self._header(parent), child_frame_id=child, transform=m["Transform"](
            translation=m["Vector3"](x=float(p[0]), y=float(p[1]), z=float(p[2])), rotation=self._quat(R)))

    def _marker(self, ns, mid, kind, color, scale, pos=(0.0, 0.0, 0.0), points=None, lifetime=0.0):
        m = self.m
        M = m["Marker"]
        sec = int(lifetime)
        return M(header=self._header(self.fid), ns=ns, id=mid, type=kind, action=M.ADD,
                 pose=m["Pose"](position=self._point(pos), orientation=m["Quaternion"](x=0.0, y=0.0, z=0.0, w=1.0)),
                 scale=m["Vector3"](x=float(scale[0]), y=float(scale[1]), z=float(scale[2])),
                 color=m["ColorRGBA"](r=float(color[0]), g=float(color[1]), b=float(color[2]), a=float(color[3])),
                 lifetime=m["Duration"](sec=sec, nanosec=int((lifetime - sec) * 1e9)),
                 points=[self._point(p) for p in (points if points is not None else [])])

    def _delete(self, ns, mid):
        M = self.m["Marker"]
        return M(header=self._header(self.fid), ns=ns, id=mid, action=M.DELETE)

    def corners(self):
        n0, L, hw, h = self.n0, self.L, self.W / 2, self.h
        return [(n0, hw, h), (n0 + L, hw, h), (n0 + L, -hw, h), (n0, -hw, h)]  # near-left, far-left, far-right, near-right

    def table_markers(self):
        """The table top, its outline and centre line, and the net."""
        M, c = self.m["Marker"], self.corners()
        n0, L, W, h = self.n0, self.L, self.W, self.h
        return [
            self._marker("table", 0, M.CUBE, (0.05, 0.2, 0.45, 0.6), (L, W, 0.02), (n0 + L / 2, 0.0, h - 0.01)),
            self._marker("table", 1, M.LINE_STRIP, (1.0, 1.0, 1.0, 1.0), (0.01, 0, 0), points=c + [c[0]]),
            self._marker("table", 2, M.LINE_LIST, (1.0, 1.0, 1.0, 0.6), (0.004, 0, 0),
                         points=[(n0, 0.0, h + 0.001), (n0 + L, 0.0, h + 0.001)]),  # the centre line
            self._marker("net", 0, M.CUBE, (0.9, 0.9, 0.9, 0.5), (0.005, W + 2 * 0.1525, self.net_h),
                         (n0 + L / 2, 0.0, h + self.net_h / 2)),
        ]

    def close(self):
        try:
            self.node.destroy_node()
            if self.rclpy.ok():
                self.rclpy.shutdown()
        except Exception:
            pass


class RosPublisher(RosNode):
    def __init__(self, frame, hz=60.0, node_name="pingpong_perception", topic_ns="/pingpong", table_frame_id="pp_table",
                 pelvis_frame_id="pp_pelvis", opti_frame_id="optitrack", raw_markers=False):
        super().__init__(node_name, table_frame_id)
        PoseStamped, PointStamped, PolygonStamped, MarkerArray = (self.m[k] for k in ("PoseStamped", "PointStamped", "PolygonStamped", "MarkerArray"))
        self.frame, self.period = frame, 1.0 / max(hz, 1e-3)
        self.pid, self.oid = pelvis_frame_id, opti_frame_id
        ns = topic_ns.rstrip("/")
        self.pub_pelvis = self.node.create_publisher(PoseStamped, ns + "/pelvis", 10)
        self.pub_ball = self.node.create_publisher(PointStamped, ns + "/ball", 10)
        self.pub_centre = self.node.create_publisher(PointStamped, ns + "/ball_centre", 10)
        self.raw_markers = raw_markers
        self.cands, self.cands_k, self.cands_fresh = np.zeros((0, 3)), np.zeros(0, int), False
        self.pub_table = self.node.create_publisher(PolygonStamped, ns + "/table", 10)
        self.pub_markers = self.node.create_publisher(MarkerArray, ns + "/markers", 10)
        self.set_table(frame)
        self.pelvis = None  # (pos, R) latest
        self.ball, self.ball_fresh = None, False
        self.trail = []
        self.table_pts = np.zeros((0, 3))
        self.unlabeled = np.zeros((0, 3))
        self.t_last = -np.inf
        self.n_published = self.n_errors = 0
        self.tf_static.sendTransform(self._transform(self.oid, self.fid, frame.origin, frame.R))

    # ---- input ---------------------------------------------------------------------------------------------------------------
    def update(self, f, msgs, candidates=None):
        """One raw frame, the perception messages it gave, and its ball candidates (Perception.last_candidates: centres, table frame;
        marker counts)."""
        fr = self.frame
        if candidates is not None and len(candidates[0]):  # kept until the next frame that has one (the sphere's lifetime ends it)
            self.cands, self.cands_k = np.asarray(candidates[0], float), np.asarray(candidates[1], int)
            self.cands_fresh = True
        self.unlabeled = fr.point(f.markers) if len(f.markers) else np.zeros((0, 3))
        if f.table_markers is not None and len(f.table_markers):
            self.table_pts = fr.point(f.table_markers)
        for msg in msgs:
            if msg.pelvis_pos is not None:
                self.pelvis = (msg.pelvis_pos, msg.pelvis_R)
            if msg.event == START:
                self.trail = []
            if msg.ball is not None:
                self.ball, self.ball_fresh = np.asarray(msg.ball, float), True
                self.trail.append(self.ball)
                del self.trail[:-600]

    # ---- output --------------------------------------------------------------------------------------------------------------
    def publish(self, now):
        """Publish the latest state if 1/hz has passed since the last time (now: seconds, any steady clock)."""
        if now - self.t_last < self.period:
            return
        self.t_last = now
        try:
            self._publish()
            self.n_published += 1
        except Exception as e:  # never let the display stop perception
            self.n_errors += 1
            if self.n_errors <= 3:
                print(f"[perception] ROS publishing failed: {e!r}", flush=True)

    def _publish(self):
        m = self.m
        M = m["Marker"]
        if self.pelvis is not None:
            p, R = self.pelvis
            self.pub_pelvis.publish(m["PoseStamped"](header=self._header(self.fid), pose=m["Pose"](position=self._point(p),
                                                                                                orientation=self._quat(R))))
            self.tf.sendTransform(self._transform(self.fid, self.pid, p, R))
        if self.ball_fresh:
            self.pub_ball.publish(m["PointStamped"](header=self._header(self.fid), point=self._point(self.ball)))
        fresh = self.cands_fresh
        if fresh:
            best = self.cands[int(np.argmax(self.cands_k))]
            self.pub_centre.publish(m["PointStamped"](header=self._header(self.fid), point=self._point(best)))
        c = self.corners()
        self.pub_table.publish(m["PolygonStamped"](header=self._header(self.fid), polygon=m["Polygon"](
            points=[m["Point32"](x=float(q[0]), y=float(q[1]), z=float(q[2])) for q in c])))
        mk = self.table_markers() + [
            self._marker("home", 0, M.CYLINDER, (0.6, 0.6, 0.6, 0.8), (0.2, 0.2, 0.005), (0.0, 0.0, 0.0025)),
        ]
        if fresh:  # the ball's centre: one dot per ball candidate
            mk.append(self._marker("ball_centre", 0, M.SPHERE_LIST, (1.0, 0.5, 0.0, 1.0), (0.04, 0.04, 0.04), points=list(self.cands),
                                   lifetime=0.2))
        if self.ball_fresh:  # the ball a shot is tracking: a red shell round it
            mk.append(self._marker("ball", 0, M.SPHERE, (1.0, 0.1, 0.0, 0.35), (0.07, 0.07, 0.07), self.ball, lifetime=0.15))
        if len(self.trail) >= 2:
            mk.append(self._marker("trail", 0, M.LINE_STRIP, (1.0, 0.6, 0.1, 0.8), (0.004, 0, 0), points=self.trail))
        else:
            mk.append(self._delete("trail", 0))
        layers = [("table_markers", self.table_pts, (0.1, 0.9, 0.2, 1.0), 0.016)]
        if self.raw_markers:
            layers.append(("unlabeled", self.unlabeled, (1.0, 1.0, 1.0, 0.9), 0.008))
        for ns, pts, color, d in layers:
            mk.append(self._marker(ns, 0, M.SPHERE_LIST, color, (d, d, d), points=list(pts)) if len(pts) else self._delete(ns, 0))
        self.pub_markers.publish(m["MarkerArray"](markers=mk))
        self.ball_fresh = self.cands_fresh = False
