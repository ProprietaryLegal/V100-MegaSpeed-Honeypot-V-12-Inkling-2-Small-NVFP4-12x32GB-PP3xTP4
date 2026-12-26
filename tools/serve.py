# SPDX-License-Identifier: Apache-2.0
"""Own one loopback server. Linux pidfds keep stop tied to the process that started here."""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time
import urllib.request

from models.inkling2.places import place
from models.inkling2.reference.public_test import example
from tools.hardware import check

HOME = place("INK")
RUN = HOME / "run"
STATE = RUN / "server.json"
LOG = RUN / "server.log"
PORT = int(os.environ["INKLING_PORT"])
MODEL = "models.inkling2.house"


def command() -> list[str]:
    return [sys.executable, "-u", "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT), "--desk", str(RUN / "desk"),
            "--cards", "0,1,2,3/4,5,6,7/8,9,10,11", "--stages", "0", "17", "33", "--last", "48",
            "--held", "--recorded", "--lists", "--pack", str(HOME / "pack-89"), "--bits", "8/9", "--far-bits", "8",
            "--libs", str(place("LIBS")), "--seats", "8", "--at-once", "8", "--longest", "425000",
            "--kept", "96", "--rows", "48", "--largest", "4096", "--first-words", "30", "--patience", "60",
            "--brief", "80", "--opened", "1"]


def birth(pid: int) -> str:
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]


def stop() -> None:
    if not STATE.is_file():
        raise SystemExit("No server recorded in this installation.")
    record = json.loads(STATE.read_bytes())
    pid = int(record["pid"])
    with (RUN / "owner").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise SystemExit("The recorded server is already down.")
        fd = os.pidfd_open(pid)
        try:
            args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            if birth(pid) != record["start"] or MODEL.encode() not in args or os.fsencode(RUN / "desk") not in args:
                raise SystemExit("Server identity does not match. No signal sent.")
            signal.pidfd_send_signal(fd, signal.SIGTERM)
            wait = select.poll()
            wait.register(fd, select.POLLIN)
            wait.poll()
        finally:
            os.close(fd)
        STATE.unlink()
        print("Server stopped.")


def prepare_memory() -> None:
    # PR_SET_THP_DISABLE applies to this process and its children, never to the host.
    if ctypes.CDLL(None, use_errno=True).prctl(41, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Cannot select small pages for this server")
    # These are loaded through the page cache. The expert reader uses direct I/O.
    buf = bytearray(16 << 20)
    for prefix in ("draft", "embed", "head"):
        for rank in range(4):
            with (HOME / "pack-89" / f"{prefix}.r{rank}").open("rb", buffering=0) as f:
                while f.readinto(buf):
                    pass


def start(dry: bool) -> None:
    if not dry:
        check()
    example()
    for i in range(4):
        file = HOME / "pack-89" / f"rank.r{i}"
        if not file.is_file() or file.stat().st_size != 59394072:
            raise SystemExit(f"Missing or wrong ranking shard {file}. Run scripts/model.sh.")
    args = command()
    subprocess.run([*args, "--dry"], check=True)
    if dry:
        return
    RUN.mkdir(mode=0o700, exist_ok=True, parents=True)
    with (RUN / "owner").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare_memory()
        with LOG.open("wb") as log:
            server = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                      pass_fds=(lock.fileno(),))
        ready = False
        try:
            temporary = RUN / "starting.json"
            temporary.write_text(json.dumps({"pid": server.pid, "start": birth(server.pid)}))
            temporary.replace(STATE)
            print(f"Starting. Follow {LOG}", flush=True)
            with LOG.open() as output:
                while server.poll() is None:
                    line = output.readline()
                    if not line:
                        time.sleep(0.25)
                        continue
                    print(line.rstrip(), flush=True)
                    if f"open: 425000 tokens a chat, 8 turns at once, http://127.0.0.1:{PORT}" in line:
                        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=10) as reply:
                            if "inkling-2-small" not in {m["id"] for m in json.load(reply)["data"]}:
                                raise ValueError("Unexpected model on the selected port")
                        print(f"Ready at http://127.0.0.1:{PORT}/v1")
                        ready = True
                        return
            raise SystemExit(f"Server exited before it was ready ({server.returncode}). See {LOG}.")
        finally:
            if not ready:
                if server.poll() is None:
                    server.terminate()
                    server.wait()
                STATE.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("start").add_argument("--dry", action="store_true")
    sub.add_parser("stop")
    args = parser.parse_args()
    if args.action == "start":
        start(args.dry)
    else:
        stop()


if __name__ == "__main__":
    main()
