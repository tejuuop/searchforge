import pytest

from src.rate_limit import SlidingWindowRateLimiter


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_allows_up_to_limit_then_blocks_with_retry_after():
    clock = Clock()
    rl = SlidingWindowRateLimiter(limit=5, window_s=60, clock=clock)
    for _ in range(5):
        assert rl.check("1.2.3.4") == (True, 0.0)
        clock.t += 1
    allowed, retry_after = rl.check("1.2.3.4")
    assert not allowed
    assert retry_after == pytest.approx(55.0)  # oldest hit (t=1000) expires at t=1060


def test_window_slides_instead_of_resetting():
    clock = Clock()
    rl = SlidingWindowRateLimiter(limit=2, window_s=60, clock=clock)
    assert rl.check("ip")[0]
    clock.t += 59
    assert rl.check("ip")[0]
    assert not rl.check("ip")[0]
    clock.t += 1.5  # first hit has left the window, second has not
    assert rl.check("ip")[0]
    assert not rl.check("ip")[0]


def test_limits_are_per_key():
    rl = SlidingWindowRateLimiter(limit=1, window_s=60, clock=Clock())
    assert rl.check("a")[0]
    assert not rl.check("a")[0]
    assert rl.check("b")[0]


def test_rejected_requests_do_not_consume_quota():
    clock = Clock()
    rl = SlidingWindowRateLimiter(limit=1, window_s=10, clock=clock)
    assert rl.check("k")[0]
    for _ in range(50):
        assert not rl.check("k")[0]
    clock.t += 10.01
    assert rl.check("k")[0]


def test_invalid_configuration():
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(limit=0)
