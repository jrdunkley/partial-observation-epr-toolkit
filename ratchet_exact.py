"""
Exact KLD decomposition and compact-observer search for the flashing ratchet.

Model: 6 microstates — 3 positions {1,2,3} on a periodic ring, each with
potential-ON (i) and potential-OFF (i') states.

  omega_{ii'} = omega_{i'i} = omega_{i'j'} = 1  (all i != j)
  omega_{ij} = exp((V_j - V_i)/2)                (potential-ON transitions)
  V = (0, V_max/3, 2*V_max/3)                    (linear tilt, sawtooth)

Coarse-graining: {i, i'} -> CG_i (potential state hidden).

The ratchet has a different hidden structure from the 4-state benchmark:
  - Three positions (not two visible states)
  - Two microstates per position (ON/OFF), not a multi-step hidden block
  - Hidden excursions are always exactly 1 step (no run-length structure)

This module asks the disciplined question from Task 4:
  Does the ratchet admit a small finite observer that captures essentially
  all transformed sequence irreversibility?

Framework
---------
All quantities are computed from the SEMI-MARKOV embedded chain of
inter-position jumps. A "step" is: arrive at position i in some ON/OFF
microstate, possibly flip ON<->OFF several times within that position,
then jump to a different position j.

The semi-Markov chain has 6 states: (position, entry_micro).
  State index = pos*2 + micro,  micro=0 (ON), micro=1 (OFF).

This is the correct analogue of the 4-state benchmark's embedded chain.
The raw CTMC jump chain (which includes within-position ON<->OFF flips as
separate steps) is a different object; its full-micro sigma_aff trivially
equals EPR because the CTMC holding times are memoryless.

Dependencies: numpy, scipy, matplotlib.
"""
import math
import numpy as np
from scipy.linalg import expm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================================
# 1. Model
# ============================================================================

def ratchet_generator(V_max: float) -> np.ndarray:
    """6x6 generator. State ordering: [1, 1', 2, 2', 3, 3']."""
    V = np.array([0.0, V_max / 3.0, 2.0 * V_max / 3.0])
    Q = np.zeros((6, 6))
    for k in range(3):
        i_on = 2 * k; i_off = 2 * k + 1
        Q[i_on, i_off] = 1.0; Q[i_off, i_on] = 1.0
        for m in range(3):
            if m == k: continue
            Q[i_on, 2*m] = np.exp((V[m] - V[k]) / 2.0)
            Q[i_off, 2*m + 1] = 1.0
    for i in range(6):
        Q[i, i] = -np.sum(Q[i, :])
    return Q


def stationary(Q):
    n = Q.shape[0]
    A = Q.T.copy(); A[-1, :] = 1.0
    b = np.zeros(n); b[-1] = 1.0
    return np.linalg.solve(A, b)


def exact_epr(Q, pi):
    n = Q.shape[0]; epr = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            fwd = pi[i] * Q[i, j]; rev = pi[j] * Q[j, i]
            if fwd > 1e-30 and rev > 1e-30:
                epr += (fwd - rev) * math.log(fwd / rev)
    return epr


# ============================================================================
# 2. Semi-Markov embedded chain (inter-position jumps)
# ============================================================================

def build_semi_markov_chain(V_max):
    """Build the 6-state semi-Markov embedded chain for inter-position jumps.

    States: (pos, entry_micro) where pos in {0,1,2}, micro in {0=ON, 1=OFF}.
    Index = pos*2 + micro.

    A "step" absorbs all within-position ON<->OFF dynamics into a phase-type
    holding time.  The transition matrix P_emb[i,j] gives the probability of
    jumping from state i to state j (position must change).

    Returns dict with:
      P_emb      : (6,6) transition matrix
      rho        : (6,) stationary distribution of embedded chain
      tau_state  : (6,) mean holding time at each state
      tau_mean   : scalar, mean holding time per step (rho @ tau_state)
      epr        : exact microscopic EPR
      T_pos      : dict[int, 2x2 ndarray], per-position sub-generators
      T_inv      : dict[int, 2x2 ndarray], (-T_pos)^{-1}
      t_exit     : dict[int, dict[int, 2-vec]], exit rate vectors
    """
    Q = ratchet_generator(V_max)
    pi = stationary(Q)
    epr = exact_epr(Q, pi)
    V = np.array([0.0, V_max / 3.0, 2.0 * V_max / 3.0])

    # Per-position sub-generators and exit rate vectors
    T_pos = {}
    t_exit = {}
    for k in range(3):
        r_on_exit = sum(np.exp((V[m] - V[k]) / 2.0) for m in range(3) if m != k)
        r_off_exit = 2.0
        T_pos[k] = np.array([[-(r_on_exit + 1.0), 1.0],
                              [1.0, -(r_off_exit + 1.0)]])
        t_exit[k] = {}
        for m in range(3):
            if m == k: continue
            t_exit[k][m] = np.array([np.exp((V[m] - V[k]) / 2.0), 1.0])

    T_inv = {k: np.linalg.inv(-T_pos[k]) for k in range(3)}

    # Build 6-state embedded chain
    n_states = 6

    def state_idx(pos, micro):
        return pos * 2 + micro

    P_emb = np.zeros((n_states, n_states))
    tau_state = np.zeros(n_states)

    for k in range(3):
        for r in range(2):
            idx_from = state_idx(k, r)
            e_r = np.zeros(2); e_r[r] = 1.0
            tau_state[idx_from] = e_r @ T_inv[k] @ np.ones(2)

            for m in range(3):
                if m == k: continue
                for s in range(2):
                    idx_to = state_idx(m, s)
                    P_emb[idx_from, idx_to] = T_inv[k][r, s] * t_exit[k][m][s]

    # Normalize rows
    for i in range(n_states):
        row_sum = P_emb[i].sum()
        if row_sum > 0:
            P_emb[i] /= row_sum

    # Stationary distribution of embedded chain
    A = P_emb.T - np.eye(n_states); A[-1, :] = 1.0
    b_vec = np.zeros(n_states); b_vec[-1] = 1.0
    rho = np.linalg.solve(A, b_vec)

    tau_mean = rho @ tau_state

    return {
        "P_emb": P_emb, "rho": rho, "tau_state": tau_state,
        "tau_mean": tau_mean, "epr": epr,
        "T_pos": T_pos, "T_inv": T_inv, "t_exit": t_exit,
    }


# ============================================================================
# 3. Generic sigma_aff from doublet chain of a lumped process
# ============================================================================

def sigma_aff_doublet(P_emb, rho, tau_mean, mapping, n_sym):
    """Compute sigma_aff via the doublet chain for a label map on the
    semi-Markov embedded chain.

    mapping : list of length 6, mapping[i] = CG symbol for micro-state i
    n_sym   : number of CG symbols

    The doublet chain captures second-order Markov structure in the CG
    process.  For a label map that is injective (n_sym=6), the doublet
    chain gives the same sigma_aff as the bigram (since the micro chain
    is first-order Markov).
    """
    n = len(rho)

    # Micro doublet flow: f_ij = rho[i] * P_emb[i,j]
    f_micro = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            f_micro[i, j] = rho[i] * P_emb[i, j]

    # CG doublet stationary: pi_d[a,b] = sum_{ij: map(i)=a, map(j)=b} f_micro[i,j]
    pi_d = np.zeros((n_sym, n_sym))
    for i in range(n):
        for j in range(n):
            pi_d[mapping[i], mapping[j]] += f_micro[i, j]

    # Conditional micro distribution at each CG doublet:
    # w[j | (a,b)] = sum_{i: map(i)=a} f_micro[i,j] / pi_d[a,b]   (for j with map(j)=b)
    # Then P_cg(c | a,b) = sum_j w[j|(a,b)] * sum_{k: map(k)=c} P_emb[j,k]

    P_trip = np.zeros((n_sym, n_sym, n_sym))
    for a in range(n_sym):
        for b in range(n_sym):
            if pi_d[a, b] < 1e-30:
                continue
            # Weight of each micro-state j in doublet (a,b)
            w = np.zeros(n)
            for j in range(n):
                if mapping[j] != b:
                    continue
                for i in range(n):
                    if mapping[i] != a:
                        continue
                    w[j] += f_micro[i, j]
            w /= pi_d[a, b]

            # P(c | a,b) for each CG symbol c
            for j in range(n):
                if w[j] < 1e-30:
                    continue
                for k in range(n):
                    P_trip[a, b, mapping[k]] += w[j] * P_emb[j, k]

    # sigma_aff = (1/tau) * sum_{a,b} pi_d(a,b) * sum_c P(c|ab) * log(P(c|ab)/P(a|cb))
    sig = 0.0
    for a in range(n_sym):
        for b in range(n_sym):
            if pi_d[a, b] < 1e-30:
                continue
            for c in range(n_sym):
                p_fwd = P_trip[a, b, c]
                p_rev = P_trip[c, b, a]
                if p_fwd < 1e-30 or p_rev < 1e-30:
                    continue
                sig += pi_d[a, b] * p_fwd * math.log(p_fwd / p_rev)
    sig /= tau_mean
    return sig


# ============================================================================
# 4. Exact decomposition: CG vs micro sigma_aff
# ============================================================================

def fullcg_kld(V_max):
    """Compute sigma_aff for both CG and micro-resolved observers.

    CG observer : 3 symbols (positions only), mapping = [0,0,1,1,2,2]
    Micro observer : 6 symbols (identity), mapping = [0,1,2,3,4,5]

    Both computed from the semi-Markov doublet chain for consistency.
    """
    chain = build_semi_markov_chain(V_max)
    P_emb = chain["P_emb"]; rho = chain["rho"]; tau_mean = chain["tau_mean"]
    epr = chain["epr"]

    # CG: lump ON/OFF at each position
    cg_map = [0, 0, 1, 1, 2, 2]
    sigma_aff_cg = sigma_aff_doublet(P_emb, rho, tau_mean, cg_map, 3)

    # Full micro: identity
    micro_map = [0, 1, 2, 3, 4, 5]
    sigma_aff_micro = sigma_aff_doublet(P_emb, rho, tau_mean, micro_map, 6)

    return {
        "V_max": V_max,
        "epr": epr,
        "sigma_aff_cg": sigma_aff_cg,
        "sigma_aff_micro": sigma_aff_micro,
        "improvement_ratio": sigma_aff_micro / sigma_aff_cg if sigma_aff_cg > 1e-10 else float('inf'),
        "cg_capture": sigma_aff_cg / epr if epr > 1e-10 else 0,
        "micro_capture": sigma_aff_micro / epr if epr > 1e-10 else 0,
        "chain": chain,
    }


# ============================================================================
# 5. Compact observer search (all on semi-Markov chain)
# ============================================================================

def ratchet_compression_search(V_max):
    """Test compact observers, all computed from the semi-Markov chain.

    Observers tested:
      - full-CG (3 sym): positions only
      - resolve-pos{k} (4 sym): resolve ON/OFF at one position, lump others
      - resolve-pos{k1},{k2} (5 sym): resolve ON/OFF at two positions
      - full-micro (6 sym): all ON/OFF resolved

    Retention = observer_sigma_aff / full_micro_sigma_aff (from semi-Markov).
    This measures what fraction of the SEQUENCE-ORDER irreversibility
    in inter-position jumps is captured.
    """
    chain = build_semi_markov_chain(V_max)
    P_emb = chain["P_emb"]; rho = chain["rho"]; tau_mean = chain["tau_mean"]
    epr = chain["epr"]

    # Full micro reference
    micro_map = [0, 1, 2, 3, 4, 5]
    sig_micro = sigma_aff_doublet(P_emb, rho, tau_mean, micro_map, 6)

    # Full CG
    cg_map = [0, 0, 1, 1, 2, 2]
    sig_cg = sigma_aff_doublet(P_emb, rho, tau_mean, cg_map, 3)

    results = [
        {"name": "full-micro (6 sym)", "size": 6, "sig": sig_micro,
         "retention": 1.0},
        {"name": "full-CG (3 sym)", "size": 3, "sig": sig_cg,
         "retention": sig_cg / sig_micro if sig_micro > 1e-10 else 0},
    ]

    # Resolve one position: keep ON/OFF at pos k, lump others
    for k in range(3):
        mapping = [0] * 6
        sym = 0
        for pos in range(3):
            if pos == k:
                mapping[2*pos] = sym; sym += 1
                mapping[2*pos+1] = sym; sym += 1
            else:
                mapping[2*pos] = sym
                mapping[2*pos+1] = sym
                sym += 1
        sig = sigma_aff_doublet(P_emb, rho, tau_mean, mapping, sym)
        ret = sig / sig_micro if sig_micro > 1e-10 else 0
        results.append({"name": f"resolve-pos{k+1} (4 sym)", "size": 4,
                        "sig": sig, "retention": ret})

    # Resolve two positions
    for k1 in range(3):
        for k2 in range(k1+1, 3):
            mapping = [0] * 6
            sym = 0
            for pos in range(3):
                if pos == k1 or pos == k2:
                    mapping[2*pos] = sym; sym += 1
                    mapping[2*pos+1] = sym; sym += 1
                else:
                    mapping[2*pos] = sym
                    mapping[2*pos+1] = sym
                    sym += 1
            sig = sigma_aff_doublet(P_emb, rho, tau_mean, mapping, sym)
            ret = sig / sig_micro if sig_micro > 1e-10 else 0
            results.append({"name": f"resolve-pos{k1+1},{k2+1} (5 sym)", "size": 5,
                            "sig": sig, "retention": ret})

    return results, sig_micro, sig_cg, epr


# ============================================================================
# 6. Main
# ============================================================================

def main():
    print("=" * 72)
    print("Ratchet exact decomposition and compact-observer search")
    print("=" * 72)
    print()
    print("All quantities from the SEMI-MARKOV embedded chain of inter-position")
    print("jumps. sigma_aff = sequence-order KLD rate of the embedded chain.")
    print("Retention = fraction of full-micro sigma_aff captured.")

    # Parameter sweep
    V_vals = [1.0, 2.0, 3.0, 5.0, 8.0]

    print(f"\n--- Exact sigma_aff: CG vs micro ({len(V_vals)} V_max values) ---\n")
    print(f"{'V_max':>6s}  {'EPR':>8s}  {'sig_cg':>10s}  {'sig_micro':>10s}  "
          f"{'ratio':>8s}  {'CG/EPR':>7s}  {'micro/EPR':>9s}")
    print("-" * 72)

    all_data = []
    for V in V_vals:
        d = fullcg_kld(V)
        all_data.append(d)
        print(f"{V:6.1f}  {d['epr']:8.4f}  {d['sigma_aff_cg']:10.4f}  "
              f"{d['sigma_aff_micro']:10.4f}  {d['improvement_ratio']:7.1f}x  "
              f"{d['cg_capture']*100:6.2f}%  {d['micro_capture']*100:8.2f}%")

    # Note on sigma_WTD
    print()
    print("Note: micro/EPR < 100% because sigma_WTD > 0 for this model.")
    print("Unlike the 4-state benchmark (where sigma_WTD_transformed = 0),")
    print("the ratchet's within-position ON<->OFF dynamics contribute timing")
    print("irreversibility that the semi-Markov observer does not fully")
    print("capture in sigma_aff alone.")

    # Compression search
    print(f"\n--- Compact-observer search (retention = fraction of micro sigma_aff) ---\n")
    for V in [3.0, 5.0, 8.0]:
        print(f"V_max = {V:.1f}:")
        results, sig_micro, sig_cg, epr = ratchet_compression_search(V)
        ranked = sorted(results, key=lambda r: r["retention"], reverse=True)
        for r in ranked:
            print(f"  {r['name']:>28s}  sig={r['sig']:8.4f}  "
                  f"retention={r['retention']:.4%}")
        print(f"  Full-micro sigma_aff: {sig_micro:.4f} "
              f"({sig_micro/epr*100:.2f}% of EPR)")
        micro_cg_ratio = sig_micro / sig_cg if sig_cg > 1e-10 else float('inf')
        if micro_cg_ratio < 1e6:
            print(f"  Improvement: micro/CG = {micro_cg_ratio:.2f}x")
        else:
            print(f"  Improvement: micro/CG = very large (CG ~ 0)")
        print()

    # Dense sweep for plot
    print("--- Dense parameter sweep for plot ---")
    V_dense = np.linspace(0.5, 10.0, 40)
    eprs, cg_affs, micro_affs = [], [], []
    for V in V_dense:
        d = fullcg_kld(V)
        eprs.append(d['epr'])
        cg_affs.append(d['sigma_aff_cg'])
        micro_affs.append(d['sigma_aff_micro'])
    eprs = np.array(eprs); cg_affs = np.array(cg_affs)
    micro_affs = np.array(micro_affs)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    # (a) Absolute values
    ax = axes[0]
    ax.plot(V_dense, eprs, "C3-",
            label=r"$\sigma_{\mathrm{tot}}$ (EPR)", linewidth=1.5)
    ax.plot(V_dense, micro_affs, "C2-",
            label=r"Micro $\sigma_{\mathrm{aff}}$ (6 sym, semi-Markov)", linewidth=1.5)
    ax.plot(V_dense, cg_affs, "C0-",
            label=r"CG $\sigma_{\mathrm{aff}}$ (3 sym)", linewidth=1.5)
    ax.set_xlabel(r"$V_{\max}$"); ax.set_ylabel("rate")
    ax.set_title("(a) EPR and sigma_aff")
    ax.legend(fontsize=6.5)

    # (b) Capture fraction
    ax = axes[1]
    ax.plot(V_dense, micro_affs / eprs * 100, "C2-",
            label="micro/EPR", linewidth=1.5)
    ax.plot(V_dense, cg_affs / eprs * 100, "C0-",
            label="CG/EPR", linewidth=1.5)
    ax.set_xlabel(r"$V_{\max}$"); ax.set_ylabel("capture (%)")
    ax.set_title("(b) EPR capture fraction")
    ax.legend(fontsize=7)

    # (c) Improvement ratio
    ax = axes[2]
    ratio = micro_affs / np.maximum(cg_affs, 1e-10)
    ax.plot(V_dense, ratio, "C4-", linewidth=1.5)
    ax.axhline(1, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel(r"$V_{\max}$"); ax.set_ylabel("micro / CG")
    ax.set_title("(c) Transformed improvement")
    ax.set_yscale("log")

    fig.suptitle("Flashing ratchet: semi-Markov sigma_aff decomposition",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig("figures/ratchet_exact.pdf", bbox_inches="tight")
    fig.savefig("figures/ratchet_exact.png", dpi=150, bbox_inches="tight")
    print("Saved figures/ratchet_exact.pdf and .png")

    # Compression search summary
    print(f"\n--- Compression search summary at V_max = 5.0 ---")
    results, sig_micro, sig_cg, epr = ratchet_compression_search(5.0)
    ranked = sorted(results, key=lambda r: r["retention"], reverse=True)
    print(f"{'Name':>28s}  {'Size':>4s}  {'sig_aff':>8s}  {'Retention':>10s}")
    print("-" * 56)
    for r in ranked:
        print(f"{r['name']:>28s}  {r['size']:4d}  {r['sig']:8.4f}  "
              f"{r['retention']:9.4%}")

    print(f"\nFull-micro sigma_aff = {sig_micro:.6f}")
    print(f"EPR = {epr:.6f}")
    print(f"sigma_aff / EPR = {sig_micro/epr*100:.2f}% "
          f"(remaining {(1-sig_micro/epr)*100:.2f}% is sigma_WTD + within-position EPR)")

    # Does the ratchet compress?
    best_4sym = [r for r in ranked if r["size"] == 4]
    if best_4sym:
        best = max(best_4sym, key=lambda r: r["retention"])
        print(f"\nBest 4-symbol observer: {best['name']}, "
              f"retention = {best['retention']:.4%}")
        if best["retention"] > 0.95:
            print("  -> YES: compact observer captures most of the "
                  "sequence-order advantage")
        elif best["retention"] > 0.70:
            print("  -> PARTIAL: captures substantial but not all advantage")
        else:
            print("  -> NO: transformed advantage does not compress to 4 symbols")

    best_5sym = [r for r in ranked if r["size"] == 5]
    if best_5sym:
        best = max(best_5sym, key=lambda r: r["retention"])
        print(f"Best 5-symbol observer: {best['name']}, "
              f"retention = {best['retention']:.4%}")

    # Structural contrast with 4-state benchmark
    print(f"\n--- Structural contrast with 4-state benchmark ---")
    print("4-state: sigma_WTD_transformed = 0 (exact), "
          "parity-4 captures 100% of sigma_aff")
    print(f"Ratchet: sigma_aff / EPR = {sig_micro/epr*100:.2f}% "
          f"(sigma_WTD > 0)")
    print(f"Ratchet: best 4-sym captures {best_4sym[0]['retention']*100 if best_4sym else 0:.1f}% "
          f"of sigma_aff (no exact compression)")
    print("Reason: no deterministic alternation in hidden block, "
          "no run-length parity collapse")


if __name__ == "__main__":
    main()
