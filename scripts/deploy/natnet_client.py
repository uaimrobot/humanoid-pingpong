#!/usr/bin/env python3
"""
Minimal NatNet client for receiving OptiTrack Motive marker data (unicast).

Standard library only, Python 3.8+, so it runs as-is on the Unitree G1 (PC2).

Setup in this lab
    NatNet server : the Motive PC, 192.168.123.200 (Motive streaming = Unicast,
                    command port 1510, data port 1511)
    NatNet client : the G1, 192.168.123.164  <- run this script there

Run on the robot:
    python3 natnet_client.py --server 192.168.123.200 --client 192.168.123.164

Use from your own code:
    from natnet_client import NatNetClient

    with NatNetClient("192.168.123.200", "192.168.123.164") as nn:
        for frame in nn.frames():
            for m in frame.markers:
                print(m.id, m.pos)          # metres, Motive axes (Y up)
            for rb in frame.rigid_bodies:
                print(rb.name, rb.pos)      # name as set in Motive, e.g. "table"

In unicast mode Motive sends frames back to the socket that sent the connect
request, so a single socket is used for both commands and data. The client
sends a keep-alive once a second; without it Motive was observed to stop
streaming to the client every 10-15 s.

Frames only carry rigid body IDs. Names come from Motive's model definitions,
which the client requests after connecting, whenever Motive flags that the
tracked models changed, and every few seconds (so renames in Motive show up).

pingpong copy (scripts/deploy/natnet_relay.py uses it): the lab's client as it was given, plus one addition - Frame keeps the
three camera timestamps of the frame's suffix (stamp_mid_exposure, stamp_data_received, stamp_transmit: Motive's high-resolution
clock ticks), from which the relay takes the frame's latency.
"""
from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

NAT_CONNECT = 0
NAT_SERVERINFO = 1
NAT_REQUEST_MODELDEF = 4
NAT_MODELDEF = 5
NAT_FRAMEOFDATA = 7
NAT_MESSAGESTRING = 8
NAT_DISCONNECT = 9
NAT_KEEPALIVE = 10

# Data description types inside a NAT_MODELDEF packet
DESC_MARKERSET = 0
DESC_RIGIDBODY = 1
DESC_SKELETON = 2

DEFAULT_COMMAND_PORT = 1510

Vec3 = Tuple[float, float, float]


# --------------------------------------------------------------------------
# Data types
# --------------------------------------------------------------------------
@dataclass
class Marker:
    """One entry of Motive's labeled-marker list (this also carries the
    unlabeled markers, flagged via `unlabeled`)."""

    id: int  # raw NatNet id: model id in the high 16 bits, marker id in the low 16
    pos: Vec3  # metres
    size: float = 0.0  # marker diameter, metres
    params: int = 0
    residual: float = 0.0

    @property
    def occluded(self) -> bool:
        return bool(self.params & 0x01)

    @property
    def unlabeled(self) -> bool:
        return bool(self.params & 0x10)

    @property
    def model_id(self) -> int:
        return self.id >> 16

    @property
    def marker_id(self) -> int:
        return self.id & 0xFFFF


@dataclass
class RigidBody:
    id: int
    pos: Vec3  # metres
    rot: Tuple[float, float, float, float]  # quaternion x, y, z, w
    mean_error: float = 0.0
    tracking_valid: bool = True
    name: str = ""  # from Motive's model definitions; "" until they arrive


@dataclass
class Frame:
    number: int
    timestamp: float = 0.0  # seconds, Motive clock
    recording: bool = False
    models_changed: bool = False  # Motive says its asset list changed
    markers: List[Marker] = field(default_factory=list)  # labeled + unlabeled
    other_markers: List[Vec3] = field(default_factory=list)  # legacy unlabeled list
    marker_sets: Dict[str, List[Vec3]] = field(default_factory=dict)
    rigid_bodies: List[RigidBody] = field(default_factory=list)
    complete: bool = False  # True if the whole packet was understood
    # (pingpong addition) camera timestamps, Motive's high-resolution clock ticks; 0 if the suffix was not understood
    stamp_mid_exposure: int = 0
    stamp_data_received: int = 0
    stamp_transmit: int = 0

    def to_dict(self) -> dict:
        return {
            "frame": self.number,
            "timestamp": self.timestamp,
            "markers": [
                {
                    "id": m.id,
                    "x": m.pos[0],
                    "y": m.pos[1],
                    "z": m.pos[2],
                    "unlabeled": m.unlabeled,
                    "occluded": m.occluded,
                }
                for m in self.markers
            ],
            "rigid_bodies": [
                {
                    "id": rb.id,
                    "name": rb.name,
                    "pos": list(rb.pos),
                    "rot": list(rb.rot),
                    "tracking_valid": rb.tracking_valid,
                }
                for rb in self.rigid_bodies
            ],
        }


# --------------------------------------------------------------------------
# Packet parsing
# --------------------------------------------------------------------------
class _Reader:
    def __init__(self, buf: bytes):
        self.buf = buf
        self.off = 0

    def unpack(self, fmt: str):
        fmt = "<" + fmt
        vals = struct.unpack_from(fmt, self.buf, self.off)
        self.off += struct.calcsize(fmt)
        return vals

    def i32(self) -> int:
        return self.unpack("i")[0]

    def count(self) -> int:
        n = self.i32()
        if n < 0 or n > len(self.buf):
            raise ValueError("implausible item count %d" % n)
        return n

    def skip(self, n: int) -> None:
        if n < 0 or self.off + n > len(self.buf):
            raise struct.error("skip past end of packet")
        self.off += n

    def cstr(self) -> str:
        end = self.buf.index(b"\0", self.off)
        s = self.buf[self.off:end].decode("utf-8", "replace")
        self.off = end + 1
        return s


def _rigid_body(r: _Reader) -> RigidBody:
    v = r.unpack("iffffffffh")  # id, pos xyz, quat xyzw, mean error, params
    return RigidBody(
        id=v[0],
        pos=(v[1], v[2], v[3]),
        rot=(v[4], v[5], v[6], v[7]),
        mean_error=v[8],
        tracking_valid=bool(v[9] & 0x01),
    )


def parse_frame(payload: bytes, version: Tuple[int, int] = (4, 0)) -> Frame:
    """Decode a NAT_FRAMEOFDATA payload (the bytes after the 4-byte header).

    Supports NatNet 3.0 and newer (Motive 2.x / 3.x). Raises ValueError or
    struct.error if the marker section of the packet is malformed.
    """
    if version[0] < 3:
        raise NotImplementedError(
            "NatNet %d.%d is not supported (3.0 or newer required)" % tuple(version[:2])
        )
    r = _Reader(payload)
    frame = Frame(number=r.i32())

    for _ in range(r.count()):  # marker sets
        name = r.cstr()
        frame.marker_sets[name] = [r.unpack("fff") for _ in range(r.count())]

    frame.other_markers = [r.unpack("fff") for _ in range(r.count())]

    frame.rigid_bodies = [_rigid_body(r) for _ in range(r.count())]

    for _ in range(r.count()):  # skeletons: walked only to reach the markers
        r.i32()  # skeleton id
        for _ in range(r.count()):
            _rigid_body(r)

    for _ in range(r.count()):  # labeled markers
        v = r.unpack("iffffhf")  # id, pos xyz, size, params, residual
        frame.markers.append(
            Marker(id=v[0], pos=(v[1], v[2], v[3]), size=v[4], params=v[5], residual=v[6])
        )

    # Everything below is not marker data; a mismatch here must not drop the markers.
    try:
        for _ in range(2):  # force plates, then devices (same layout)
            for _ in range(r.count()):
                r.i32()  # id
                for _ in range(r.count()):  # channels
                    r.skip(4 * r.count())  # float samples
        r.unpack("II")  # timecode, timecode sub-frame
        frame.timestamp = r.unpack("d")[0]
        # mid-exposure, received, transmit timestamps (pingpong: kept, for the latency)
        frame.stamp_mid_exposure, frame.stamp_data_received, frame.stamp_transmit = r.unpack("QQQ")
        params, _eod = r.unpack("hi")
        frame.recording = bool(params & 0x01)
        frame.models_changed = bool(params & 0x02)
        frame.complete = r.off == len(payload)
    except (struct.error, ValueError):
        pass
    return frame


def _rigid_body_description(r: _Reader, version: Tuple[int, int]) -> Tuple[int, str]:
    """Read one rigid body description; return (id, name)."""
    name = r.cstr()
    rb_id, _parent_id = r.unpack("ii")
    r.unpack("fff")  # offset from parent
    n = r.count()  # markers (NatNet 3.0+)
    r.skip(12 * n)  # marker positions, xyz floats
    r.skip(4 * n)  # marker required labels, ints
    if version[0] >= 4:
        for _ in range(n):
            r.cstr()  # marker names
    return rb_id, name


def parse_model_def(
    payload: bytes, version: Tuple[int, int] = (4, 0), sized: Optional[bool] = None
) -> Dict[int, str]:
    """Decode a NAT_MODELDEF payload into {rigid body id: name}.

    `sized`: whether each description is preceded by its size in bytes
    (NatNet 4.1+). None picks it from `version`. Descriptions after the rigid
    bodies (force plates, devices, cameras) are skipped when sized, and
    parsing stops at them otherwise, since only the names are needed here.
    """
    if sized is None:
        sized = version >= (4, 1)
    r = _Reader(payload)
    names: Dict[int, str] = {}
    for _ in range(r.count()):
        kind = r.i32()
        end = None
        if sized:
            size = r.count()
            end = r.off + size
        if kind == DESC_MARKERSET:
            r.cstr()  # marker set name
            for _ in range(r.count()):
                r.cstr()  # marker names
        elif kind == DESC_RIGIDBODY:
            rb_id, name = _rigid_body_description(r, version)
            names[rb_id] = name
        elif kind == DESC_SKELETON:
            r.cstr()  # skeleton name
            r.i32()  # skeleton id
            for _ in range(r.count()):
                _rigid_body_description(r, version)  # bones; not top-level rigid bodies
        elif end is None:
            break  # unknown layout and no size to skip it
        if end is not None:
            if kind in (DESC_MARKERSET, DESC_RIGIDBODY, DESC_SKELETON) and r.off != end:
                raise ValueError("description size mismatch")
            r.skip(end - r.off)
    return names


# --------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------
class NatNetClient:
    def __init__(
        self,
        server_ip: str,
        client_ip: str = "",
        command_port: int = DEFAULT_COMMAND_PORT,
    ):
        # Resolve once so the sender check in frames() also works for hostnames.
        self.server_ip = socket.gethostbyname(server_ip)
        self.client_ip = client_ip  # local address to bind ("" = any)
        self.command_port = command_port
        self.natnet_version: Tuple[int, int] = (4, 0)
        self.server_name = ""
        self.bad_packets = 0
        self.rigid_body_names: Dict[int, str] = {}  # id -> name, from Motive
        self._sock: Optional[socket.socket] = None

    def __enter__(self) -> "NatNetClient":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def open(self) -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        s.bind((self.client_ip, 0))
        s.settimeout(1.0)
        self._sock = s
        self._send(NAT_CONNECT, b"Ping\0")

    def close(self) -> None:
        if self._sock is None:
            return
        try:
            self._send(NAT_DISCONNECT)
        except OSError:
            pass
        self._sock.close()
        self._sock = None

    def _send(self, msg_id: int, body: bytes = b"") -> None:
        pkt = struct.pack("<HH", msg_id, len(body)) + body
        self._sock.sendto(pkt, (self.server_ip, self.command_port))

    def request_model_def(self) -> None:
        """Ask Motive for its asset descriptions (the reply carries the names)."""
        self._send(NAT_REQUEST_MODELDEF)

    def _on_server_info(self, payload: bytes) -> None:
        # 256-byte app name, 4 bytes app version, 4 bytes NatNet version
        if len(payload) < 264:
            return
        self.server_name = payload[:256].split(b"\0", 1)[0].decode("utf-8", "replace")
        self.natnet_version = (payload[260], payload[261])
        self.request_model_def()  # now the version is known, the reply can be parsed

    def _on_model_def(self, payload: bytes) -> None:
        preferred = self.natnet_version >= (4, 1)
        for sized in (preferred, not preferred):  # fall back to the other layout
            try:
                self.rigid_body_names = parse_model_def(payload, self.natnet_version, sized)
                return
            except (struct.error, ValueError):
                continue
        self.bad_packets += 1
        print("could not parse model definitions", file=sys.stderr)

    def frames(
        self,
        retry_after: float = 3.0,
        keepalive_every: float = 1.0,
        names_every: float = 5.0,
    ) -> Iterator[Frame]:
        """Yield frames as they arrive.

        A keep-alive is sent every `keepalive_every` seconds (Motive stops
        unicasting to a silent client). If nothing is received for
        `retry_after` seconds, the connect request is sent again (covers
        Motive being started or restarted after this client). Rigid body
        names are refreshed every `names_every` seconds."""
        if self._sock is None:
            self.open()
        silent_since = last_keepalive = last_names = time.monotonic()
        while self._sock is not None:
            now = time.monotonic()
            if now - last_keepalive >= keepalive_every:
                self._send(NAT_KEEPALIVE)
                last_keepalive = now
            if now - last_names >= names_every:
                self.request_model_def()
                last_names = now
            try:
                data, addr = self._sock.recvfrom(65535)
            except socket.timeout:
                if time.monotonic() - silent_since >= retry_after:
                    print(
                        "no data from %s:%d, sending connect again..."
                        % (self.server_ip, self.command_port),
                        file=sys.stderr,
                    )
                    self._send(NAT_CONNECT, b"Ping\0")
                    silent_since = time.monotonic()
                continue
            except ConnectionResetError:
                continue  # Windows reports an ICMP "port unreachable" this way
            except OSError:
                if self._sock is None:
                    return  # closed from another thread
                raise

            if addr[0] != self.server_ip or len(data) < 4:
                continue
            silent_since = time.monotonic()
            msg_id, size = struct.unpack_from("<HH", data)
            payload = data[4:4 + size]

            if msg_id == NAT_FRAMEOFDATA:
                try:
                    frame = parse_frame(payload, self.natnet_version)
                except (struct.error, ValueError, NotImplementedError) as e:
                    self.bad_packets += 1
                    if self.bad_packets <= 3:
                        print("could not parse frame: %s" % e, file=sys.stderr)
                    continue
                if frame.models_changed:
                    self.request_model_def()
                    last_names = time.monotonic()
                for rb in frame.rigid_bodies:
                    rb.name = self.rigid_body_names.get(rb.id, "")
                yield frame
            elif msg_id == NAT_MODELDEF:
                self._on_model_def(payload)
            elif msg_id == NAT_SERVERINFO:
                self._on_server_info(payload)
            elif msg_id == NAT_MESSAGESTRING:
                msg = payload.split(b"\0", 1)[0].decode("utf-8", "replace")
                print("Motive: %s" % msg, file=sys.stderr)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def _print_frame(frame: Frame) -> None:
    print("frame %d  t=%.3fs  markers=%d" % (frame.number, frame.timestamp, len(frame.markers)))
    for m in frame.markers:
        kind = "unlabeled" if m.unlabeled else "labeled"
        print(
            "  id %-9d x=%8.4f  y=%8.4f  z=%8.4f  %s%s"
            % (m.id, m.pos[0], m.pos[1], m.pos[2], kind, "  occluded" if m.occluded else "")
        )
    for rb in frame.rigid_bodies:
        label = "%s (id %d)" % (rb.name, rb.id) if rb.name else "id %d" % rb.id
        print(
            "  rigid body %s  pos=(%.4f, %.4f, %.4f)%s"
            % (label, rb.pos[0], rb.pos[1], rb.pos[2], "" if rb.tracking_valid else "  NOT TRACKED")
        )


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Receive OptiTrack marker data over NatNet.")
    ap.add_argument("--server", default="192.168.123.200", help="Motive PC address (default %(default)s)")
    ap.add_argument("--client", default="192.168.123.164", help="this machine's address (default %(default)s)")
    ap.add_argument("--command-port", type=int, default=DEFAULT_COMMAND_PORT)
    ap.add_argument("--every", type=int, default=60, help="print every Nth frame (default %(default)s)")
    ap.add_argument("--json", action="store_true", help="print every frame as one JSON line")
    ap.add_argument("--duration", type=float, default=0, help="stop after this many seconds (0 = until Ctrl+C)")
    args = ap.parse_args(argv)

    client = NatNetClient(args.server, args.client, args.command_port)
    n = 0
    t0 = time.monotonic()
    try:
        with client:
            for frame in client.frames():
                if n == 0:
                    print(
                        "connected to %s (NatNet %d.%d) at %s"
                        % (client.server_name or "server", *client.natnet_version, args.server),
                        file=sys.stderr,
                    )
                n += 1
                if args.json:
                    print(json.dumps(frame.to_dict()), flush=True)
                elif n % max(args.every, 1) == 1 or args.every <= 1:
                    _print_frame(frame)
                if args.duration and time.monotonic() - t0 >= args.duration:
                    break
    except KeyboardInterrupt:
        pass
    elapsed = max(time.monotonic() - t0, 1e-9)
    print(
        "%d frames in %.1fs (%.1f Hz), %d unparsable" % (n, elapsed, n / elapsed, client.bad_packets),
        file=sys.stderr,
    )
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
