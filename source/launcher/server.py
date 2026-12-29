"""One host process loads the manifest's Qwen and guest execution paths."""
import ctypes as ct
import json
import os
import sys
import socket
import threading
import time

import httpx
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT/"weights"

def serve(play):
    from pathlib import Path
    weights=Path(os.environ.get("ANNEX_WEIGHTS",PACKAGE))
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        check.bind(("127.0.0.1",18442))
    roles = json.loads((ROOT / "components.json").read_text())["components"]
    runtime = ROOT / "runtime"
    dll = ct.CDLL(str(runtime / "server_bridge.dylib"))
    dll.annex_inference.argtypes = [ct.c_int,ct.POINTER(ct.c_char_p)]
    dll.annex_stop.restype = None
    args = ["llama-server","-m",str(weights/roles["language"]),"--mmproj",str(weights/roles["vision"]),
            "--host","127.0.0.1","--port","18442","-c","1536","-np","1","-b","64","-ub","32",
            "-ngl","0","--no-mmproj-offload","--fit","off","--no-warmup","--reasoning","off","-t","6"]
    if os.environ.get("ANNEX_VISION_DEVICE")=="metal":
        args.remove("--no-mmproj-offload")
    if "ANNEX_CACHE_MIB" in os.environ:
        args.extend(["--cache-ram",str(int(os.environ["ANNEX_CACHE_MIB"]))])
    argv = (ct.c_char_p*(len(args)+1))(*[a.encode() for a in args],None)
    thread = threading.Thread(target=lambda: dll.annex_inference(len(args),argv),daemon=True)
    started=time.monotonic()
    thread.start()
    try:
        with httpx.Client(timeout=2) as client:
            while thread.is_alive():
                try:
                    if client.get("http://127.0.0.1:18442/health").status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError("Inference library stopped during startup")
        print("Guest and Qwen inference PID",os.getpid(),flush=True)
        play(time.monotonic()-started)
    finally:
        if thread.is_alive():
            dll.annex_stop()
            thread.join(30)
