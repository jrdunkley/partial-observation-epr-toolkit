"""
Canonical exact layer for the Bisker 4-state benchmark.

This module is the SOLE source of exact benchmark truth.
Every downstream script must import its exact targets from here.

Locked quantities (at any forcing x):
  - Total EPR:               exact_epr(x)
  - Full-CG sigma_aff:       fullcg_sigma_aff(x)
  - Full-CG sigma_WTD:       fullcg_sigma_wtd(x)
  - Full-CG sigma_KLD:       fullcg_sigma_kld(x)  = sigma_aff + sigma_WTD
  - Transformed H_n sigma_KLD: transformed_sigma_kld(x)  [= sigma_aff, since sigma_WTD=0]
  - 4-sym parity sigma_KLD:  parity4_sigma_kld(x)  [= transformed, exact invariant]
  - 6-sym bigram KLD:        parity6_bigram_kld(x) [different observable, lower bound]

Locked structural facts:
  - Transformed sigma_WTD = 0 exactly (rate multiset invariance)
  - Parity-4 == full H_n across all forcing (exit probs depend only on parity)
  - 6-symbol bigram != 4-symbol doublet (different observables, different Markov orders)

Model: 4-state CTMC from Bisker et al.
  States: {1, 2, 3, 4}, visible = {1, 2}, hidden = {3, 4}
  Generator Q(x) parameterised by forcing x.

Dependencies: numpy, scipy.
"""
import math
import numpy as np
from scipy.linalg import expm
from scipy.integrate import quad
from scipy.optimize import brentq
from dataclasses import dataclass


# ============================================================================
# 1. Model definition (sole copy)
# ============================================================================

def generator(x: float) -> np.ndarray:
    """4-state generator matrix Q(x)."""
    return np.array([
        [-(2.0 * math.exp(x) + 1.0), 2.0 * math.exp(x), 0.0, 1.0],
        [3.0 * math.exp(-x), -(3.0 * math.exp(-x) + 37.0), 2.0, 35.0],
        [0.0, 50.0, -50.7, 0.7],
        [8.0, 0.2, 75.0, -83.2],
    ], dtype=float)


def stationary(x: float) -> np.ndarray:
    """Stationary distribution pi(x)."""
    Q = generator(x)
    A = Q.T.copy(); A[-1, :] = 1.0
    b = np.zeros(4); b[-1] = 1.0
    return np.linalg.solve(A, b)


def visible_current_12(x: float) -> float:
    """Net probability current 1->2 (zero at stall)."""
    pi = stationary(x)
    return pi[0] * 2.0 * math.exp(x) - pi[1] * 3.0 * math.exp(-x)


def stall_x() -> float:
    """Stall forcing x* where visible current vanishes."""
    return brentq(visible_current_12, -2.0, 0.0, xtol=1e-14)


# ============================================================================
# 2. Hidden block parameters (sole copy)
# ============================================================================

LAMBDA3 = 50.7
LAMBDA4 = 83.2
R3 = 0.7 / LAMBDA3          # prob state 3 transitions internally (3->4) vs exits
R4 = 75.0 / LAMBDA4         # prob state 4 transitions internally (4->3) vs exits
R_PROD = R3 * R4             # geometric parameter for run-length distribution

# Hidden sub-generator
T_HID = np.array([[-LAMBDA3, 0.7], [75.0, -LAMBDA4]])
T_HID_INV = np.linalg.inv(-T_HID)

# Entry distributions (row vectors, hidden index: 0=state3, 1=state4)
ALPHA_FROM_1 = np.array([0.0, 1.0])            # vis1 -> always state 4
ALPHA_FROM_2 = np.array([2.0/37.0, 35.0/37.0]) # vis2 -> mixed

# Exit rate vectors
T_TO_1 = np.array([0.0, 8.0])      # hidden -> vis1: only state 4
T_TO_2 = np.array([50.0, 0.2])     # hidden -> vis2: state 3 rate 50, state 4 rate 0.2


# ============================================================================
# 3. Total EPR
# ============================================================================

def exact_epr(x: float) -> float:
    """Exact total entropy production rate."""
    Q = generator(x)
    pi = stationary(x)
    n = Q.shape[0]; epr = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            j_ij = pi[i] * Q[i, j]; j_ji = pi[j] * Q[j, i]
            if j_ij > 1e-30 and j_ji > 1e-30:
                epr += (j_ij - j_ji) * math.log(j_ij / j_ji)
    return epr


# ============================================================================
# 4. Run-length probabilities (x-independent geometry)
# ============================================================================

def p_hn_start(s: int, n: int) -> float:
    """P(H_n | start at hidden state s), s in {3, 4}."""
    if s == 4:
        if n % 2 == 1:
            return R_PROD ** ((n - 1) // 2) * (1 - R4)
        else:
            return R_PROD ** ((n - 2) // 2) * R4 * (1 - R3)
    else:  # s == 3
        if n % 2 == 1:
            return R_PROD ** ((n - 1) // 2) * (1 - R3)
        else:
            return R_PROD ** ((n - 2) // 2) * R3 * (1 - R4)


def p_hn_from_vis(v: int, n: int) -> float:
    """P(H_n | entry from visible state v), v in {1, 2}."""
    if v == 1:
        return p_hn_start(4, n)
    else:
        return (2.0/37.0) * p_hn_start(3, n) + (35.0/37.0) * p_hn_start(4, n)


def exit_probs_start(s: int, n: int):
    """(p_to_1, p_to_2) given start at hidden state s with n visits."""
    if s == 4:
        last = 4 if n % 2 == 1 else 3
    else:
        last = 3 if n % 2 == 1 else 4
    if last == 4:
        return (8.0 / 8.2, 0.2 / 8.2)
    else:
        return (0.0, 1.0)


def exit_from_vis(v: int, n: int, w: int) -> float:
    """P(exit to w | entry from v, H_n visits)."""
    if v == 1:
        return exit_probs_start(4, n)[w - 1]
    else:
        pn_s3 = p_hn_start(3, n); pn_s4 = p_hn_start(4, n)
        pn_v = p_hn_from_vis(2, n)
        if pn_v < 1e-30:
            return 0.0
        e3 = exit_probs_start(3, n)[w - 1]
        e4 = exit_probs_start(4, n)[w - 1]
        return ((2.0/37.0) * pn_s3 * e3 + (35.0/37.0) * pn_s4 * e4) / pn_v


def mean_hn_from_vis(v: int, n: int) -> float:
    """Mean sojourn time for H_n entered from visible state v."""
    def mean_start(s, n):
        return sum(1.0 / (LAMBDA4 if (k % 2 == 0) == (s == 4) else LAMBDA3)
                   for k in range(n))
    if v == 1:
        return mean_start(4, n)
    else:
        pn_s3 = p_hn_start(3, n); pn_s4 = p_hn_start(4, n)
        pn_v = p_hn_from_vis(2, n)
        if pn_v < 1e-30:
            return 0.0
        return ((2.0/37.0) * pn_s3 * mean_start(3, n) +
                (35.0/37.0) * pn_s4 * mean_start(4, n)) / pn_v


# ============================================================================
# 5. Full-CG sigma_aff (doublet chain, Bisker Eq. 5)
# ============================================================================

def _exit_prob(alpha, t_w):
    """P(exit to w | entry alpha) = alpha @ (-T)^{-1} @ t_w."""
    return alpha @ T_HID_INV @ t_w


def _build_fullcg_doublet(x: float):
    """Build the 6x6 doublet transition matrix for full-CG {1, 2, H}.

    Doublets: [1,2]=0, [2,1]=1, [1,H]=2, [H,1]=3, [2,H]=4, [H,2]=5
    Returns (P, R, tau_doublet, tau_mean).
    """
    Q = generator(x)

    alpha1 = Q[0, 1] / (-Q[0, 0])
    beta1 = Q[0, 3] / (-Q[0, 0])
    alpha2 = Q[1, 0] / (-Q[1, 1])
    beta2 = (Q[1, 2] + Q[1, 3]) / (-Q[1, 1])

    p_11 = _exit_prob(ALPHA_FROM_1, T_TO_1)
    p_12 = _exit_prob(ALPHA_FROM_1, T_TO_2)
    p_21 = _exit_prob(ALPHA_FROM_2, T_TO_1)
    p_22 = _exit_prob(ALPHA_FROM_2, T_TO_2)

    tau_1 = 1.0 / (-Q[0, 0])
    tau_2 = 1.0 / (-Q[1, 1])
    tau_H1 = ALPHA_FROM_1 @ T_HID_INV @ np.ones(2)
    tau_H2 = ALPHA_FROM_2 @ T_HID_INV @ np.ones(2)

    P = np.zeros((6, 6))
    P[0, 1] = alpha2; P[0, 4] = beta2
    P[1, 0] = alpha1; P[1, 2] = beta1
    P[2, 3] = p_11;   P[2, 5] = p_12
    P[3, 0] = alpha1; P[3, 2] = beta1
    P[4, 3] = p_21;   P[4, 5] = p_22
    P[5, 1] = alpha2; P[5, 4] = beta2

    A = (P.T - np.eye(6)); A[-1, :] = 1.0
    b = np.zeros(6); b[-1] = 1.0
    R = np.linalg.solve(A, b)

    tau_doublet = np.array([tau_2, tau_1, tau_H1, tau_1, tau_H2, tau_2])
    tau_mean = R @ tau_doublet

    return P, R, tau_doublet, tau_mean


def fullcg_sigma_aff(x: float) -> float:
    """Exact full-CG sigma_aff (affinity contribution)."""
    P, R, _, tau_mean = _build_fullcg_doublet(x)

    # Doublet contents: (first, second) where 0=vis1, 1=vis2, 2=H
    doublet_content = [(0,1), (1,0), (0,2), (2,0), (1,2), (2,1)]
    content_to_idx = {c: i for i, c in enumerate(doublet_content)}

    sig = 0.0
    for d_ij in range(6):
        i_state, j_state = doublet_content[d_ij]
        for d_jk in range(6):
            j2_state, k_state = doublet_content[d_jk]
            if j2_state != j_state:
                continue
            p_fwd = P[d_ij, d_jk]
            if p_fwd < 1e-30:
                continue
            d_kj = content_to_idx.get((k_state, j_state))
            d_ji = content_to_idx.get((j_state, i_state))
            if d_kj is None or d_ji is None:
                continue
            p_rev = P[d_kj, d_ji]
            if p_rev < 1e-30:
                continue
            sig += R[d_ij] * p_fwd * math.log(p_fwd / p_rev)

    return sig / tau_mean


# ============================================================================
# 6. Full-CG sigma_WTD (phase-type conditional WTDs)
# ============================================================================

def _phase_type_density(t, alpha, t_w, p_vw):
    """Conditional WTD density f_{vw}(t) = alpha @ expm(T*t) @ t_w / p_vw."""
    eT = expm(T_HID * t)
    return (alpha @ eT @ t_w) / p_vw


def _wtd_kld(alpha_f, t_f, p_f, alpha_r, t_r, p_r, upper=2.0):
    """D[f_forward || f_reverse] via numerical integration."""
    def integrand(t):
        if t < 1e-15:
            return 0.0
        f = _phase_type_density(t, alpha_f, t_f, p_f)
        g = _phase_type_density(t, alpha_r, t_r, p_r)
        if f < 1e-30 or g < 1e-30:
            return 0.0
        return f * math.log(f / g)
    result, _ = quad(integrand, 0, upper, limit=200, epsabs=1e-12, epsrel=1e-10)
    return result


def fullcg_sigma_wtd(x: float) -> float:
    """Exact full-CG sigma_WTD (waiting-time distribution contribution)."""
    P, R, _, tau_mean = _build_fullcg_doublet(x)

    p_12 = _exit_prob(ALPHA_FROM_1, T_TO_2)
    p_21 = _exit_prob(ALPHA_FROM_2, T_TO_1)

    r_1H2 = R[2] * p_12   # doublet [1,H]=2, exit to 2
    r_2H1 = R[4] * p_21   # doublet [2,H]=4, exit to 1

    D_12 = _wtd_kld(ALPHA_FROM_1, T_TO_2, p_12, ALPHA_FROM_2, T_TO_1, p_21, upper=1.0)
    D_21 = _wtd_kld(ALPHA_FROM_2, T_TO_1, p_21, ALPHA_FROM_1, T_TO_2, p_12, upper=1.0)

    return (r_1H2 * D_12 + r_2H1 * D_21) / tau_mean


def fullcg_sigma_kld(x: float) -> float:
    """Exact full-CG sigma_KLD = sigma_aff + sigma_WTD."""
    return fullcg_sigma_aff(x) + fullcg_sigma_wtd(x)


# ============================================================================
# 7. Transformed H_n sigma_KLD (= sigma_aff, since sigma_WTD = 0)
# ============================================================================

def _compressed_sigma_aff(x: float, label_map: dict, nmax: int = 10) -> float:
    """Exact sigma_aff for a compressed transformed alphabet.

    label_map: dict mapping each n in 1..nmax to a compressed label (int).
    Returns sigma_aff per unit time.
    """
    Q = generator(x)

    alpha1 = Q[0, 1] / (-Q[0, 0])
    beta1 = Q[0, 3] / (-Q[0, 0])
    alpha2 = Q[1, 0] / (-Q[1, 1])
    beta2 = (Q[1, 2] + Q[1, 3]) / (-Q[1, 1])
    tau_vis = [1.0 / (-Q[0, 0]), 1.0 / (-Q[1, 1])]

    hidden_labels = sorted(set(label_map.values()))
    n_hlabels = len(hidden_labels)
    label_remap = {old: new for new, old in enumerate(hidden_labels)}
    lmap = {n: label_remap[label_map[n]] for n in label_map}

    # P(compressed c | from vis v)
    p_c_from_v = np.zeros((2, n_hlabels))
    for n in range(1, nmax + 1):
        c = lmap[n]
        for v in (1, 2):
            p_c_from_v[v - 1, c] += p_hn_from_vis(v, n)

    # P(exit to w | from v, compressed c)
    p_exit_cvw = np.zeros((n_hlabels, 2, 2))
    for c in range(n_hlabels):
        for v in (1, 2):
            weight_sum = 0.0
            for n in range(1, nmax + 1):
                if lmap[n] != c:
                    continue
                w_n = p_hn_from_vis(v, n)
                weight_sum += w_n
                for w in (1, 2):
                    p_exit_cvw[c, v - 1, w - 1] += w_n * exit_from_vis(v, n, w)
            if weight_sum > 1e-30:
                p_exit_cvw[c, v - 1, :] /= weight_sum

    # Mean holding times
    tau_c_v = np.zeros((n_hlabels, 2))
    for c in range(n_hlabels):
        for v in (1, 2):
            num, denom = 0.0, 0.0
            for n in range(1, nmax + 1):
                if lmap[n] != c:
                    continue
                w_n = p_hn_from_vis(v, n)
                num += w_n * mean_hn_from_vis(v, n)
                denom += w_n
            if denom > 1e-30:
                tau_c_v[c, v - 1] = num / denom

    # Build doublet transition matrix
    nd = 2 + 2 * n_hlabels + n_hlabels * 2

    def i_vC(v, c):
        return 2 + v * n_hlabels + c
    def i_Cv(c, w):
        return 2 + 2 * n_hlabels + c * 2 + w

    P = np.zeros((nd, nd))
    P[0, 1] = alpha2
    for c in range(n_hlabels):
        P[0, i_vC(1, c)] = beta2 * p_c_from_v[1, c]
    P[1, 0] = alpha1
    for c in range(n_hlabels):
        P[1, i_vC(0, c)] = beta1 * p_c_from_v[0, c]
    for v in (0, 1):
        for c in range(n_hlabels):
            for w in (0, 1):
                P[i_vC(v, c), i_Cv(c, w)] = p_exit_cvw[c, v, w]
    for c in range(n_hlabels):
        for w in (0, 1):
            if w == 0:
                P[i_Cv(c, 0), 0] = alpha1
                for c2 in range(n_hlabels):
                    P[i_Cv(c, 0), i_vC(0, c2)] = beta1 * p_c_from_v[0, c2]
            else:
                P[i_Cv(c, 1), 1] = alpha2
                for c2 in range(n_hlabels):
                    P[i_Cv(c, 1), i_vC(1, c2)] = beta2 * p_c_from_v[1, c2]

    for i in range(nd):
        s = P[i].sum()
        if s > 0:
            P[i] /= s

    A = P.T - np.eye(nd); A[-1, :] = 1.0
    b = np.zeros(nd); b[-1] = 1.0
    R = np.linalg.solve(A, b)

    tau_d = np.zeros(nd)
    tau_d[0] = tau_vis[1]
    tau_d[1] = tau_vis[0]
    for v in (0, 1):
        for c in range(n_hlabels):
            tau_d[i_vC(v, c)] = tau_c_v[c, v]
    for c in range(n_hlabels):
        tau_d[i_Cv(c, 0)] = tau_vis[0]
        tau_d[i_Cv(c, 1)] = tau_vis[1]
    tau_mean = R @ tau_d

    # Content map for reverse lookup
    cont = [None] * nd
    cont[0] = (('v', 0), ('v', 1))
    cont[1] = (('v', 1), ('v', 0))
    for v in (0, 1):
        for c in range(n_hlabels):
            cont[i_vC(v, c)] = (('v', v), ('h', c))
    for c in range(n_hlabels):
        cont[i_Cv(c, 0)] = (('h', c), ('v', 0))
        cont[i_Cv(c, 1)] = (('h', c), ('v', 1))

    c2i = {c: i for i, c in enumerate(cont)}

    sig = 0.0
    for d_ab in range(nd):
        if R[d_ab] < 1e-30:
            continue
        sym_b = cont[d_ab][1]
        for d_bc in range(nd):
            p_fwd = P[d_ab, d_bc]
            if p_fwd < 1e-30:
                continue
            if cont[d_bc][0] != sym_b:
                continue
            sym_a = cont[d_ab][0]
            sym_c = cont[d_bc][1]
            d_cb = c2i.get((sym_c, sym_b))
            d_ba = c2i.get((sym_b, sym_a))
            if d_cb is None or d_ba is None:
                continue
            p_rev = P[d_cb, d_ba]
            if p_rev < 1e-30:
                continue
            sig += R[d_ab] * p_fwd * math.log(p_fwd / p_rev)

    return sig / tau_mean


def _make_full_hn_map(nmax=10):
    """Identity label map: each H_n gets its own label."""
    return {n: n - 1 for n in range(1, nmax + 1)}


def _make_parity_map(nmax=10):
    """Parity label map: odd=1, even=0."""
    return {n: n % 2 for n in range(1, nmax + 1)}


def transformed_sigma_kld(x: float, nmax: int = 10) -> float:
    """Exact transformed H_n sigma_KLD (= sigma_aff, since sigma_WTD = 0)."""
    return _compressed_sigma_aff(x, _make_full_hn_map(nmax), nmax)


def parity4_sigma_kld(x: float, nmax: int = 10) -> float:
    """Exact 4-symbol second-order parity sigma_KLD."""
    return _compressed_sigma_aff(x, _make_parity_map(nmax), nmax)


# ============================================================================
# 8. 6-symbol first-order parity bigram KLD (different observable)
# ============================================================================

def _parity_probabilities():
    """Parity run-length probabilities (x-independent)."""
    p_odd_1 = (1.0 - R4) / (1.0 - R_PROD)
    p_even_1 = R4 * (1.0 - R3) / (1.0 - R_PROD)
    p_odd_2 = ((2.0/37.0) * (1.0 - R3) + (35.0/37.0) * (1.0 - R4)) / (1.0 - R_PROD)
    p_even_2 = ((2.0/37.0) * R3 * (1.0 - R4) + (35.0/37.0) * R4 * (1.0 - R3)) / (1.0 - R_PROD)
    return p_odd_1, p_even_1, p_odd_2, p_even_2


def _parity_return_probs():
    """Exit probabilities from 6-sym parity symbols."""
    # Ao: enter from vis1, odd n -> last = state 4
    ao = (8.0/8.2, 0.2/8.2)
    # Ae: enter from vis1, even n -> last = state 3
    ae = (0.0, 1.0)
    # Bo: enter from vis2, odd n -> mixture
    p_odd_2 = _parity_probabilities()[2]
    bo_to_1 = ((2.0/37.0) * (1-R3) * 0.0 + (35.0/37.0) * (1-R4) * (8.0/8.2)) / ((1.0-R_PROD) * p_odd_2)
    bo = (bo_to_1, 1.0 - bo_to_1)
    # Be: enter from vis2, even n -> mixture
    p_even_2 = _parity_probabilities()[3]
    be_to_1 = ((2.0/37.0) * R3 * (1-R4) * (8.0/8.2) + (35.0/37.0) * R4 * (1-R3) * 0.0) / ((1.0-R_PROD) * p_even_2)
    be = (be_to_1, 1.0 - be_to_1)
    return ao, ae, bo, be


def parity6_bigram_kld(x: float) -> float:
    """6-symbol first-order parity bigram KLD rate.

    This is a DIFFERENT observable from parity4_sigma_kld.
    It underestimates because entry-state separation creates structural
    zeros (irreversible transitions) whose infinite KLD is dropped.
    """
    Q = generator(x)
    p_odd_1, p_even_1, p_odd_2, p_even_2 = _parity_probabilities()
    ao, ae, bo, be = _parity_return_probs()

    alpha1 = Q[0, 1] / (-Q[0, 0])
    beta1 = Q[0, 3] / (-Q[0, 0])
    alpha2 = Q[1, 0] / (-Q[1, 1])
    beta2 = (Q[1, 2] + Q[1, 3]) / (-Q[1, 1])

    P = np.zeros((6, 6))
    P[0, 1] = alpha1
    P[0, 2] = beta1 * p_odd_1
    P[0, 3] = beta1 * p_even_1
    P[1, 0] = alpha2
    P[1, 4] = beta2 * p_odd_2
    P[1, 5] = beta2 * p_even_2
    P[2, 0] = ao[0]; P[2, 1] = ao[1]
    P[3, 0] = ae[0]; P[3, 1] = ae[1]
    P[4, 0] = bo[0]; P[4, 1] = bo[1]
    P[5, 0] = be[0]; P[5, 1] = be[1]

    A = P.T - np.eye(6); A[-1, :] = 1.0
    b_vec = np.zeros(6); b_vec[-1] = 1.0
    pi = np.linalg.solve(A, b_vec)

    kld = 0.0
    for i in range(6):
        for j in range(6):
            f_ij = pi[i] * P[i, j]
            f_ji = pi[j] * P[j, i]
            if f_ij > 1e-30 and f_ji > 1e-30:
                kld += f_ij * math.log(f_ij / f_ji)

    # Mean holding time
    tau_1 = 1.0 / (-Q[0, 0])
    tau_2 = 1.0 / (-Q[1, 1])

    def mean_time_parity(start, parity):
        num, denom = 0.0, 0.0
        for n in range((1 if parity == 1 else 2), 30, 2):
            if start == 4:
                pn = R_PROD**((n-1)//2) * (1-R4) if n % 2 == 1 else R_PROD**((n-2)//2) * R4 * (1-R3)
                t = sum(1/LAMBDA4 if k%2==0 else 1/LAMBDA3 for k in range(n))
            else:
                pn = R_PROD**((n-1)//2) * (1-R3) if n % 2 == 1 else R_PROD**((n-2)//2) * R3 * (1-R4)
                t = sum(1/LAMBDA3 if k%2==0 else 1/LAMBDA4 for k in range(n))
            num += t * pn; denom += pn
        return num / denom if denom > 1e-30 else 0.0

    tau_Ao = mean_time_parity(4, 1)
    tau_Ae = mean_time_parity(4, 0)

    def mean_B_parity(parity):
        num, denom = 0.0, 0.0
        for n in range((1 if parity == 1 else 2), 30, 2):
            for s, ws in [(3, 2/37), (4, 35/37)]:
                if s == 4:
                    pn = R_PROD**((n-1)//2) * (1-R4) if n%2==1 else R_PROD**((n-2)//2) * R4 * (1-R3)
                    t = sum(1/LAMBDA4 if k%2==0 else 1/LAMBDA3 for k in range(n))
                else:
                    pn = R_PROD**((n-1)//2) * (1-R3) if n%2==1 else R_PROD**((n-2)//2) * R3 * (1-R4)
                    t = sum(1/LAMBDA3 if k%2==0 else 1/LAMBDA4 for k in range(n))
                num += ws * pn * t; denom += ws * pn
        return num / denom if denom > 1e-30 else 0.0

    tau_Bo = mean_B_parity(1)
    tau_Be = mean_B_parity(0)

    tau_vec = np.array([tau_1, tau_2, tau_Ao, tau_Ae, tau_Bo, tau_Be])
    tau_mean = pi @ tau_vec
    return kld / tau_mean


# ============================================================================
# 9. Compressed sigma_aff for arbitrary label maps (exposed for compression search)
# ============================================================================

def compressed_sigma_aff(x: float, label_map: dict, nmax: int = 10) -> float:
    """Exact sigma_aff for arbitrary compressed alphabet. Public API."""
    return _compressed_sigma_aff(x, label_map, nmax)


# ============================================================================
# 10. Markov order statements
# ============================================================================

ORDER_STATEMENTS = {
    "fullcg_3sym": "Second-order semi-Markov (transitions from H depend on entry state)",
    "parity_6sym": "First-order Markov (entry state + parity determines exit distribution)",
    "parity_4sym": "Second-order Markov (H_odd/H_even exit depends on preceding visible state)",
    "hn_chain":    "Second-order Markov (H_n exit depends on preceding visible state)",
}


# ============================================================================
# 11. Structural fact: transformed sigma_WTD = 0
# ============================================================================

TRANSFORMED_SIGMA_WTD_IS_ZERO = True  # Exact structural fact.
# Proof: Forward and reverse conditional WTDs have identical rate multisets
# for every (v, H_n, w) triplet. The hypoexponential distribution depends
# only on the multiset of rates, not their order. QED.


# ============================================================================
# 12. Convenience: all exact values at a given forcing
# ============================================================================

@dataclass
class ExactValues:
    x: float
    epr: float
    cg_aff: float
    cg_wtd: float
    cg_kld: float
    transformed_kld: float
    parity4_kld: float
    parity6_bigram: float


def all_exact(x: float, nmax: int = 10) -> ExactValues:
    """Compute all exact benchmark values at forcing x."""
    epr = exact_epr(x)
    cg_a = fullcg_sigma_aff(x)
    cg_w = fullcg_sigma_wtd(x)
    t_kld = transformed_sigma_kld(x, nmax)
    p4 = parity4_sigma_kld(x, nmax)
    p6 = parity6_bigram_kld(x)
    return ExactValues(
        x=x, epr=epr, cg_aff=cg_a, cg_wtd=cg_w,
        cg_kld=cg_a + cg_w, transformed_kld=t_kld,
        parity4_kld=p4, parity6_bigram=p6,
    )


# ============================================================================
# 13. Acceptance tests
# ============================================================================

def run_acceptance_tests(verbose: bool = True) -> bool:
    """Run all acceptance tests. Returns True if all pass."""
    ATOL = 1e-6   # absolute tolerance for exact equality tests
    RTOL = 1e-4   # relative tolerance

    x_star = stall_x()
    x_grid = [-1.5, -1.0, -0.5, x_star, 0.0, 0.5, 1.0, 1.5]
    all_pass = True
    n_tests = 0

    def check(name, val, ref, atol=ATOL, rtol=RTOL):
        nonlocal all_pass, n_tests
        n_tests += 1
        err = abs(val - ref)
        rel = err / max(abs(ref), 1e-30)
        ok = err < atol or rel < rtol
        if verbose:
            status = "PASS" if ok else "FAIL"
            print(f"  [{status}] {name}: val={val:.8f}, ref={ref:.8f}, "
                  f"err={err:.2e}, rel={rel:.2e}")
        if not ok:
            all_pass = False
        return ok

    if verbose:
        print("=" * 72)
        print("ACCEPTANCE TESTS — Canonical exact layer")
        print("=" * 72)

    # --- Test 1: parity-4 == transformed H_n across forcing grid ---
    if verbose:
        print("\n--- Test 1: parity4 == transformed across forcing grid ---")
    for x in x_grid:
        t_kld = transformed_sigma_kld(x)
        p4 = parity4_sigma_kld(x)
        check(f"parity4==transformed at x={x:.4f}", p4, t_kld, atol=1e-8)

    # --- Test 2: 6-sym bigram < 4-sym doublet (different observables) ---
    if verbose:
        print("\n--- Test 2: 6-sym bigram < 4-sym doublet (no cross-compare) ---")
    for x in x_grid:
        p6 = parity6_bigram_kld(x)
        p4 = parity4_sigma_kld(x)
        n_tests += 1
        ok = p6 < p4
        if verbose:
            status = "PASS" if ok else "FAIL"
            print(f"  [{status}] p6={p6:.6f} < p4={p4:.6f} at x={x:.4f}")
        if not ok:
            all_pass = False

    # --- Test 3: CG decomposition sigma_aff + sigma_WTD = sigma_KLD ---
    if verbose:
        print("\n--- Test 3: CG decomposition consistency ---")
    for x in x_grid:
        cg_a = fullcg_sigma_aff(x)
        cg_w = fullcg_sigma_wtd(x)
        cg_kld = fullcg_sigma_kld(x)
        check(f"decomposition at x={x:.4f}", cg_a + cg_w, cg_kld, atol=1e-8)

    # --- Test 4: sigma_KLD <= EPR ---
    if verbose:
        print("\n--- Test 4: all estimators <= EPR ---")
    for x in x_grid:
        ev = all_exact(x)
        for name, val in [("cg_kld", ev.cg_kld), ("transformed", ev.transformed_kld),
                          ("parity4", ev.parity4_kld)]:
            n_tests += 1
            ok = val <= ev.epr + 1e-8
            if verbose:
                status = "PASS" if ok else "FAIL"
                print(f"  [{status}] {name}={val:.6f} <= EPR={ev.epr:.6f} at x={x:.4f}")
            if not ok:
                all_pass = False

    # --- Test 5: hierarchy ordering (transformed >= CG) ---
    if verbose:
        print("\n--- Test 5: transformed >= CG across forcing ---")
    for x in x_grid:
        ev = all_exact(x)
        n_tests += 1
        ok = ev.transformed_kld >= ev.cg_kld - 1e-8
        if verbose:
            status = "PASS" if ok else "FAIL"
            print(f"  [{status}] transformed={ev.transformed_kld:.6f} >= "
                  f"CG={ev.cg_kld:.6f} at x={x:.4f}")
        if not ok:
            all_pass = False

    # --- Test 6: frozen exact values at stall (regression guard) ---
    if verbose:
        print("\n--- Test 6: frozen exact values at stall ---")
    ev = all_exact(x_star)
    # These are the locked reference values.
    frozen = {
        "epr": 76.1101,
        "cg_aff": -0.0000,
        "cg_wtd": 0.8748,
        "cg_kld": 0.8748,
        "transformed_kld": 7.4102,
        "parity4_kld": 7.4102,
        "parity6_bigram": 0.5517,
    }
    check("epr", ev.epr, frozen["epr"], atol=0.05)
    check("cg_aff", ev.cg_aff, frozen["cg_aff"], atol=0.001)
    check("cg_wtd", ev.cg_wtd, frozen["cg_wtd"], atol=0.001)
    check("cg_kld", ev.cg_kld, frozen["cg_kld"], atol=0.001)
    check("transformed_kld", ev.transformed_kld, frozen["transformed_kld"], atol=0.01)
    check("parity4_kld", ev.parity4_kld, frozen["parity4_kld"], atol=0.01)
    check("parity6_bigram", ev.parity6_bigram, frozen["parity6_bigram"], atol=0.01)

    # --- Summary ---
    if verbose:
        print(f"\n{'=' * 72}")
        print(f"RESULT: {n_tests} tests, "
              f"{'ALL PASSED' if all_pass else 'SOME FAILED'}")
        print(f"{'=' * 72}")

    return all_pass


# ============================================================================
# 14. Main (standalone run prints exact values + runs tests)
# ============================================================================

def main():
    x_star = stall_x()
    print(f"Stall x* = {x_star:.12f}")
    print()

    # Print exact values at stall
    ev = all_exact(x_star)
    print("Exact values at stall:")
    print(f"  EPR                   = {ev.epr:.6f}")
    print(f"  Full-CG sigma_aff     = {ev.cg_aff:.6f}")
    print(f"  Full-CG sigma_WTD     = {ev.cg_wtd:.6f}")
    print(f"  Full-CG sigma_KLD     = {ev.cg_kld:.6f}  ({ev.cg_kld/ev.epr*100:.2f}% of EPR)")
    print(f"  Transformed sigma_KLD = {ev.transformed_kld:.6f}  ({ev.transformed_kld/ev.epr*100:.2f}% of EPR)")
    print(f"  Parity-4 sigma_KLD    = {ev.parity4_kld:.6f}  ({ev.parity4_kld/ev.epr*100:.2f}% of EPR)")
    print(f"  Parity-6 bigram KLD   = {ev.parity6_bigram:.6f}  ({ev.parity6_bigram/ev.epr*100:.2f}% of EPR)")
    print()
    print(f"  Transformed/CG ratio  = {ev.transformed_kld/ev.cg_kld:.1f}x")
    print(f"  Parity4/Transformed   = {ev.parity4_kld/ev.transformed_kld:.6f}  (exact = 1.0)")
    print()
    print(f"Structural facts:")
    print(f"  Transformed sigma_WTD = 0: {TRANSFORMED_SIGMA_WTD_IS_ZERO}")
    print(f"  Parity-4 == Transformed:   exact (exit probs depend only on parity)")
    print(f"  6-sym != 4-sym:            different observables, different Markov orders")
    for key, statement in ORDER_STATEMENTS.items():
        print(f"    {key}: {statement}")
    print()

    # Run tests
    run_acceptance_tests(verbose=True)


if __name__ == "__main__":
    main()
