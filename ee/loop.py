"""Stability margins and Bode plots for any loop transfer function.

loop(w) takes a NumPy array of rad/s and returns the complex loop gain T,
with closed loop = 1 / (1 + T). An integrator is lambda w: k / (1j * w).
If your function already includes the inversion (-T), pass lambda w: -fb(w).
"""
from collections import namedtuple

import numpy as np

from .units import fmt

Margins = namedtuple("Margins", "crossover phase_margin phase_crossover gain_margin")


def margins(loop, fmin=1.0, fmax=1e6, points=20001):
    """Margins in Hz, degrees and dB. A pair is None if there is no crossing.

    With several crossings, this returns the one closest to instability.
    Positive margins show stability only if the loop is stable to begin with
    (no right-half-plane poles) and is not conditionally stable.
    """
    f, t = _sweep(loop, fmin, fmax, points)
    logf, gain = np.log10(f), 20 * np.log10(np.abs(t))

    crossover = phase_margin = None
    for i in _sign_changes(gain):
        x = gain[i] / (gain[i] - gain[i + 1])
        # Angle of -T is the phase margin; interpolating T avoids phase wraps
        margin = float(np.angle(-(t[i] + x * (t[i + 1] - t[i])), deg=True))
        if phase_margin is None or abs(margin) < abs(phase_margin):
            crossover, phase_margin = _at(logf, i, x), margin

    phase_crossover = gain_margin = None
    for i in _sign_changes(t.imag):
        x = t.imag[i] / (t.imag[i] - t.imag[i + 1])
        if t.real[i] + x * (t.real[i + 1] - t.real[i]) >= 0:
            continue
        margin = -float(gain[i] + x * (gain[i + 1] - gain[i]))
        if gain_margin is None or abs(margin) < abs(gain_margin):
            phase_crossover, gain_margin = _at(logf, i, x), margin

    return Margins(crossover, phase_margin, phase_crossover, gain_margin)


def bode(loop, fmin=1.0, fmax=1e6, points=1001):
    """Frequency (Hz), gain (dB) and unwrapped phase (degrees)."""
    f, t = _sweep(loop, fmin, fmax, points)
    return f, 20 * np.log10(np.abs(t)), np.degrees(np.unwrap(np.angle(t)))


def plot_bode(loop, fmin=1.0, fmax=1e6, points=1001, title="Loop gain", path=None):
    """Bode plot with the margins marked. Saves to path, or opens a window."""
    import matplotlib.pyplot as plt

    f, gain, phase = bode(loop, fmin, fmax, points)
    m = margins(loop, fmin, fmax)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    top.semilogx(f, gain)
    top.axhline(0, color="gray", linewidth=0.8)
    top.set_ylabel("Gain (dB)")
    bottom.semilogx(f, phase)
    bottom.axhline(-180, color="gray", linewidth=0.8)
    bottom.set_ylabel("Phase (deg)")
    bottom.set_xlabel("Frequency (Hz)")

    notes = [title]
    if m.crossover is not None:
        notes.append(f"crossover {fmt(m.crossover, 'Hz')}, phase margin {m.phase_margin:.1f}°")
    if m.phase_crossover is not None:
        notes.append(f"gain margin {m.gain_margin:.1f} dB at {fmt(m.phase_crossover, 'Hz')}")
    top.set_title("\n".join(notes), fontsize=10)
    for axis in (top, bottom):
        axis.grid(True, which="both", alpha=0.3)
        for x in (m.crossover, m.phase_crossover):
            if x is not None:
                axis.axvline(x, color="tab:red", linestyle="--", linewidth=0.8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    else:
        plt.show()


def _sweep(loop, fmin, fmax, points):
    f = np.logspace(np.log10(fmin), np.log10(fmax), points)
    t = np.asarray(loop(2 * np.pi * f), dtype=complex) * np.ones_like(f)
    return f, t


def _sign_changes(y):
    negative = np.signbit(y)
    return np.flatnonzero(negative[:-1] != negative[1:])


def _at(logf, i, x):
    return float(10 ** (logf[i] + x * (logf[i + 1] - logf[i])))
