import time

from agents_as_actors.sim import Fault, campaign, simulate


def test_the_same_seed_replays_the_same_run():
    first, second = simulate(7), simulate(7)
    assert first.digest == second.digest
    assert first.faults == second.faults


def test_virtual_time_runs_minutes_in_moments():
    started = time.perf_counter()
    result = simulate(3, faults=[Fault(5.0, "overload"), Fault(9.0, "crash_session")])
    assert result.ok, result.violations
    assert result.virtual_seconds > 20
    assert time.perf_counter() - started < 2


def test_a_fault_campaign_keeps_the_runtime_s_promises():
    results = campaign(range(60), fault_count=4)
    failures = [(r.seed, r.violations) for r in results if not r.ok]
    assert failures == []
