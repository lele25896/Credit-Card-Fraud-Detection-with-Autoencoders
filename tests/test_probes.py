from app.probes import STALE_AFTER_S, status


def test_liveness_follows_heartbeat():
    assert status("/livez", True, 1.0, 0) == 200
    assert status("/livez", True, STALE_AFTER_S + 0.1, 1) == 503
    assert status("/livez", False, 0.0, 1) == 503


def test_readiness_follows_ready_flag_only():
    assert status("/readyz", True, 0.0, 0) == 503
    assert status("/readyz", True, 999.0, 1) == 200
