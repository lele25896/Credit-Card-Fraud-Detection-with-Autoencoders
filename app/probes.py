"""
Kubernetes probe server in its own OS process, so a saturated API cannot starve it.

The API process writes a heartbeat from its event loop and a ready flag into shared
memory; this process only reads them. Linux containers only (enabled by PROBE_PORT).
"""

import asyncio
import multiprocessing
import os
import signal
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STALE_AFTER_S = 10.0


def status(path: str, main_alive: bool, beat_age_s: float, ready: int) -> int:
    alive = main_alive and beat_age_s <= STALE_AFTER_S
    if path == "/livez":
        return 200 if alive else 503
    if path == "/readyz":
        # A hung Pod must leave the Service before liveness restarts it.
        return 200 if ready and alive else 503
    return 404


def _serve(port, main_pid, beat, ready):
    # Forked from inside uvicorn: drop its signal handlers so this process can be terminated.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                os.kill(main_pid, 0)
                alive = True
            except OSError:
                alive = False
            self.send_response(status(self.path, alive, time.monotonic() - beat.value, ready.value))
            self.end_headers()

        def log_message(self, *args):
            pass

    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


class Probes:
    """Create before the first inference: forking after torch starts its threads can hang the child."""

    def __init__(self, port: int):
        self.beat = multiprocessing.RawValue("d", time.monotonic())
        self.ready = multiprocessing.RawValue("b", 0)
        multiprocessing.Process(
            target=_serve, args=(port, os.getpid(), self.beat, self.ready), daemon=True
        ).start()

    async def heartbeat(self):
        while True:
            self.beat.value = time.monotonic()
            await asyncio.sleep(1.0)
