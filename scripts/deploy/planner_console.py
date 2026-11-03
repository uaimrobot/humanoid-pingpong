"""You are the planner: type swing commands to the player running the policy alone (RoboJuDo `run_pingpong.py --manual`).

    python scripts/deploy/planner_console.py [--host 127.0.0.1] [--port 7790]

The player checks every command against the planner's limits and answers at once (OK with the plan, or REFUSED with the reason);
when the swing is over it sends the result: the paddle face's closest approach to the target, the face normal's error, the pelvis
against the station. `help` lists the commands, `list` the swings and their default targets; `quit` (or Ctrl-D) leaves the console
(the player keeps standing). Standard library only (any Python 3.8+: the robot, the Motive PC).
"""

import argparse
import socket
import sys
import threading
import time

try:
    import readline  # noqa: F401  (line editing and history for input())
except ImportError:
    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="the computer the player runs on")
    ap.add_argument("--port", type=int, default=7790, help="the player's manual-planner port (run_pingpong.py --manual PORT)")
    a = ap.parse_args()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(0.2)
    to = (a.host, a.port)
    heard = threading.Event()
    stop = threading.Event()
    at_prompt = threading.Event()  # input() is waiting: a message arriving now (a swing's result) re-prints the prompt after it

    def receive():
        while not stop.is_set():
            try:
                data, _ = sock.recvfrom(65536)
            except socket.timeout:
                continue
            except OSError:
                return
            text = data.decode("utf-8", "replace")
            if at_prompt.is_set():
                print("\n" + text + "\n> ", end="", flush=True)
            else:
                print(text, flush=True)
            heard.set()

    threading.Thread(target=receive, daemon=True).start()
    sock.sendto(b"status", to)
    time.sleep(1.0)
    if not heard.is_set():
        print(f"no answer from the player at {to[0]}:{to[1]} yet (run_pingpong.py --manual running? its policy started?); "
              "commands are sent anyway")
    print("type `help`, `list`, or a swing (e.g. `forehand_t100`, `fh_t100 dz=-3cm`); `quit` to leave\n")
    try:
        while True:
            at_prompt.set()
            line = input("> ").strip()
            at_prompt.clear()
            if not line:
                continue
            if line in ("quit", "exit"):
                break
            heard.clear()
            sock.sendto(line.encode(), to)
            heard.wait(0.5)  # the reply before the next prompt (the player answers within a control step or two)
            time.sleep(0.05)  # (a long reply may come in several prints)
    except (EOFError, KeyboardInterrupt):
        print()
    stop.set()
    sock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
