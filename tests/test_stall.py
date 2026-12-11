"""Tests for the stall guard shared by the iterative solvers.

The guard mirrors ``../ellalgo``'s ``_stalled``/``Options.stall_guard``: when
the iteration residual stops decreasing beyond floating-point resolution, the
loop stops instead of burning every remaining iteration for no gain. Because
ginger reports convergence as a boolean (there is no ``SolverStatus``), a
stalled stop returns ``converged=False`` with ``niter < max_iters`` -- the
counterpart of ellalgo's ``SolverStatus.Stalled`` being distinct from both
``Success`` and ``MaxIters``.
"""

from typing import List, Tuple

from ginger._policy import jacobi_mt_run, sequential_run
from ginger.aberth import aberth, initial_aberth
from ginger.rootfinding import (
    Options,
    StallDetector,
    _stalled,
    horner_eval_pp,
    initial_guess,
    pbairstow_even,
    residual_scale,
)
from ginger.vector2 import Vector2

# Degree-6 polynomials whose residuals floor out above ``Options.tolerance``:
# the corrections stop changing at machine resolution, so the unguarded loops
# hit ``max_iters`` without improving anything.
ABERTH_STALL_POLY = [
    0.03183710955322283,
    6.144387824178509,
    -3.2086912088995945,
    -7.488296675657926,
    -8.177010317925799,
    2.1750991086679576,
    6.955724038822833,
]
BAIRSTOW_STALL_POLY = [
    -0.2173918691630039,
    -9.045873749321583,
    -5.261940253857345,
    7.6656857364167585,
    5.704831698973425,
    -3.9633382721794224,
    -8.97952173162988,
]


def stuck_job(i: int, state: List[float]) -> Tuple[float, int, float]:
    """Per-root step whose residual is constant, i.e. it never converges."""
    return 1.0, i, state[i]


def test_stalled_helper() -> None:
    assert not _stalled(1.0, None)
    assert not _stalled(0.0, 1.0)
    assert _stalled(1.0, 1.0)
    assert _stalled(1.0, 1.0 + 1e-18)
    assert not _stalled(1.0, 1.5)


def test_stall_detector_needs_confirmation() -> None:
    # A single eps-equal pair is not enough: the residual sequence is not
    # monotone (a two-cycle repeats a value once before improving again).
    detector = StallDetector()
    assert not detector.stalled(4.0)
    assert not detector.stalled(2.0)
    assert not detector.stalled(1.0)
    assert not detector.stalled(1.0)
    assert detector.stalled(1.0)
    # Improving again resets the guard.
    assert not detector.stalled(0.5)
    assert not detector.stalled(0.5)
    assert detector.stalled(0.5)


def test_sequential_run_stall_guard() -> None:
    opts = Options()
    opts.max_iters = 50
    _, niter, converged = sequential_run(stuck_job, [0.0, 0.0], opts)
    assert niter == 2
    assert converged is False


def test_sequential_run_stall_guard_disabled() -> None:
    opts = Options()
    opts.max_iters = 50
    opts.stall_guard = False
    _, niter, converged = sequential_run(stuck_job, [0.0, 0.0], opts)
    assert niter == opts.max_iters
    assert converged is False


def test_jacobi_mt_run_stall_guard() -> None:
    opts = Options()
    opts.max_iters = 50
    _, niter, converged = jacobi_mt_run(stuck_job, [0.0, 0.0], opts)
    assert niter == 2
    assert converged is False


def test_jacobi_mt_run_stall_guard_disabled() -> None:
    opts = Options()
    opts.max_iters = 50
    opts.stall_guard = False
    _, niter, converged = jacobi_mt_run(stuck_job, [0.0, 0.0], opts)
    assert niter == opts.max_iters
    assert converged is False


def _aberth_residual(coeffs: List[float], zs: List[complex]) -> float:
    scaled = [c / residual_scale(coeffs) for c in coeffs]
    return max(abs(horner_eval_pp(scaled, z)[0]) for z in zs)


def _bairstow_residual(coeffs: List[float], vrs: List[Vector2]) -> float:
    scaled = [c / residual_scale(coeffs) for c in coeffs]
    degree = len(scaled) - 1
    worst = 0.0
    for vr in vrs:
        coeffs1 = scaled.copy()
        for i in range(0, degree - 1):
            coeffs1[i + 1] += coeffs1[i] * vr.x
            coeffs1[i + 2] += coeffs1[i] * vr.y
        worst = max(worst, abs(coeffs1[degree - 1]), abs(coeffs1[degree]))
    return worst


def test_aberth_stall_guard_stops_early() -> None:
    z0s = initial_aberth(ABERTH_STALL_POLY)

    opts = Options()
    opts.max_iters = 400
    zs_on, niter_on, converged_on = aberth(ABERTH_STALL_POLY, list(z0s), opts)

    opts.stall_guard = False
    zs_off, niter_off, converged_off = aberth(ABERTH_STALL_POLY, list(z0s), opts)

    assert niter_off == opts.max_iters
    assert converged_off is False
    assert niter_on < niter_off
    # Stalled before the tolerance was met: an early stop, not a success.
    assert converged_on is False
    # No accuracy is lost: the residual had already reached its floor.
    assert _aberth_residual(ABERTH_STALL_POLY, zs_on) == _aberth_residual(
        ABERTH_STALL_POLY, zs_off
    )


def test_pbairstow_stall_guard_stops_early() -> None:
    vr0s = initial_guess(BAIRSTOW_STALL_POLY)

    opts = Options()
    opts.max_iters = 400
    vrs_on, niter_on, converged_on = pbairstow_even(
        BAIRSTOW_STALL_POLY, list(vr0s), opts
    )

    opts.stall_guard = False
    vrs_off, niter_off, converged_off = pbairstow_even(
        BAIRSTOW_STALL_POLY, list(vr0s), opts
    )

    assert niter_off == opts.max_iters
    assert converged_off is False
    assert niter_on < niter_off
    assert converged_on is False
    assert _bairstow_residual(BAIRSTOW_STALL_POLY, vrs_on) == _bairstow_residual(
        BAIRSTOW_STALL_POLY, vrs_off
    )


def test_stall_guard_keeps_convergent_runs_unchanged() -> None:
    h = [10.0, 34.0, 75.0, 94.0, 150.0, 94.0, 75.0, 34.0, 10.0]
    z0s = initial_aberth(h)

    opts = Options()
    zs_on, niter_on, converged_on = aberth(h, list(z0s), opts)
    opts.stall_guard = False
    _, niter_off, converged_off = aberth(h, list(z0s), opts)

    assert converged_on is True
    assert converged_off is True
    assert niter_on == niter_off
