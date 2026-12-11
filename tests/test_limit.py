import asyncio

from app.limit import InFlightLimit


def test_sheds_above_limit_and_frees_slots_after_errors():
    async def scenario():
        release = asyncio.Event()

        async def app(scope, receive, send):
            if scope["path"] == "/predict":
                await release.wait()
                raise RuntimeError("handler failed")

        limit = InFlightLimit(app, limit=1)
        sent = []

        async def send(message):
            sent.append(message)

        def call(path):
            return limit({"type": "http", "path": path}, None, send)

        running = asyncio.create_task(call("/predict"))
        await asyncio.sleep(0)
        await call("/predict")  # over the limit
        assert sent[0]["status"] == 503
        await call("/health")  # other paths are never limited
        assert len(sent) == 2

        release.set()
        assert isinstance((await asyncio.gather(running, return_exceptions=True))[0], RuntimeError)
        assert limit.running == 0

    asyncio.run(scenario())
