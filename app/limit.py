"""
Load shedding on running requests.

uvicorn's --limit-concurrency also counts open connections, so idle keep-alive
clients used up the limit. This counts only requests being handled.
"""


class InFlightLimit:
    """ASGI middleware: 503 when `limit` requests to `path` are already running."""

    def __init__(self, app, limit: int, path: str = "/predict"):
        self.app, self.limit, self.path = app, limit, path
        self.running = 0  # no lock: only the event loop thread touches it

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != self.path:
            return await self.app(scope, receive, send)
        if self.running >= self.limit:
            await send({"type": "http.response.start", "status": 503, "headers": [(b"content-length", b"0")]})
            await send({"type": "http.response.body", "body": b""})
            return
        self.running += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.running -= 1
