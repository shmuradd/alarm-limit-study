#!/usr/bin/env python3
"""Murad's gas pipeline (GasPipeline_10seg.slx) rebuilt in Python: 10 pipes of 5 km, area 0.01 m2, roughness per pipe from the model,
inlet 50 bar, 293.15 K, sensors after pipes 2, 5 and 8 (p_23, p_56, p_89), leaks after pipes 3, 5 and 7 (34, 56, 78).
Changed on purpose: the outlet delivers the customers' demand (a flow) instead of being held at 45 bar; methane-like natural gas with Z = 0.90."""
import ctypes, os, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); SO = os.path.join(HERE, "libpipe.so")
AREA, SEG, NSEG, T = 0.01, 5000.0, 10, 293.15; ROUGH = np.array([12, 15, 18, 14, 16, 13, 17, 15, 19, 14]) * 1e-6
DIAM = np.sqrt(4 * AREA / np.pi); R, Z, KAPPA, CD, MU = 8.314462 / 0.0170, 0.90, 1.30, 0.64, 1.1e-5; C2 = Z * R * T
SENSORS, LEAKS = (2, 5, 8), {"34": 3, "56": 5, "78": 7}


def friction(re, rough):                 # Darcy friction factor, Colebrook-White
    f = 0.02
    for _ in range(50): f = (-2 * np.log10(rough / (3.7 * DIAM) + 2.51 / (re * np.sqrt(f)))) ** -2
    return f


def lam_cells(per, m_ref=1.0): return np.repeat([friction(4 * m_ref / (np.pi * DIAM * MU), e) for e in ROUGH], per)


def weymouth_outlet(m, pin, lam): return np.sqrt(pin ** 2 - m * m * C2 * (lam.mean() * NSEG * SEG) / (AREA ** 2 * DIAM))   # general flow equation, steady state


def lib():
    if not os.path.exists(SO) or os.path.getmtime(SO) < os.path.getmtime(os.path.join(HERE, "pipe.c")):
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", os.path.join(HERE, "pipe.c"), "-o", SO, "-lm"], check=True)
    return ctypes.CDLL(SO)


def simulate(demand, dt=60.0, pin=50e5, leak=None, leak_area=None, per=10, m_ref=1.0, start=None, want_flow=False):
    """demand (kg/s) per step, pin (Pa) scalar or per step, leak in {34,56,78}, leak_area (m2) per step. Returns sensor pressures (Pa), inlet flow, final state."""
    d = np.ascontiguousarray(demand, np.float64); nt = len(d); pi = np.ascontiguousarray(np.broadcast_to(pin, nt), np.float64).copy(); N = NSEG * per; lam = lam_cells(per, m_ref)
    if start is None: x = np.concatenate([[0], np.cumsum(lam)]); p = np.sqrt(np.maximum(pi[0] ** 2 - d[0] ** 2 * C2 * x * SEG / per / (AREA ** 2 * DIAM), 1e10))
    else: p = np.array(start, np.float64)
    la = np.zeros(nt) if leak_area is None else np.ascontiguousarray(leak_area, np.float64); node = LEAKS[leak] * per if leak else -1
    out, mf, sn = np.empty((nt, len(SENSORS))), np.empty(nt), np.array([s * per for s in SENSORS], np.int32); P = ctypes.c_void_p; q = lambda a: a.ctypes.data_as(P); c = ctypes.c_double
    rc = lib().simulate(N, c(SEG / per), c(AREA), c(DIAM), q(lam), c(C2), c(KAPPA), c(CD), c(dt), ctypes.c_long(nt), q(pi), q(d), q(la), node, q(p), len(SENSORS), q(sn), q(out), q(mf))
    if rc: raise RuntimeError(f"pipeline cannot deliver this demand (step {rc})")
    return out, mf, p
