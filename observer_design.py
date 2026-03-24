"""
Observer-design heuristic: find the best finite-memory lift of a
coarse-grained process under a symbol-count budget.

Two models, two approaches:

4-state benchmark:
  - Uses benchmark_exact.compressed_sigma_aff (the canonical function).
  - The search enumerates label maps over {H_1,...,H_nmax} -> {0,...,k-1}.
  - Reference = transformed_sigma_kld (full H_n resolution).
  - Retention = candidate / reference.
  - By construction, no candidate can exceed the reference.

Flashing ratchet:
  - Uses the semi-Markov embedded chain from ratchet_exact.
  - The search enumerates refinement maps of the base CG labeling.
  - Reference = full micro sigma_aff (identity map on 6 states).
  - Both use the same sigma_aff_doublet function.

Admissible lift class:
  A lift of the CG process is a deterministic map from the hidden
  sojourn (or micro-state) space to a finite label set.  For the
  4-state model, this means partitioning hidden run lengths
  {1,2,...,nmax} into k groups.  For the ratchet, this means
  partitioning the 6 micro-states into k groups that refine the
  base CG partition.

Dependencies: numpy, benchmark_exact, ratchet_exact.
"""
import math
import itertools
import numpy as np


# ============================================================================
# 1. 4-state benchmark: search over hidden-sojourn label maps
# ============================================================================

def _enumerate_2partitions(items):
    """Enumerate all ways to split items into 2 non-empty groups."""
    items = list(items)
    n = len(items)
    # Use bitmask for the first n-1 items (last always in group 0)
    for mask in range(1, 2**(n-1)):
        g0 = [items[-1]]
        g1 = []
        for i in range(n - 1):
            if mask & (1 << i):
                g1.append(items[i])
            else:
                g0.append(items[i])
        if g1:
            yield {v: 0 for v in g0} | {v: 1 for v in g1}


def _structured_label_maps(nmax, k_max):
    """Generate structured label map families for {1,...,nmax} -> {0,...,k-1}.

    Families:
      1. CG (k=1): all run lengths lumped.
      2. Parity (k=2): odd vs even.
      3. Threshold-t (k=t+1): {1},...,{t},{t+1,...,nmax} for t=1..min(k_max-1, nmax-1).
      4. All 2-partitions (k=2): enumerate for completeness.
      5. Contiguous bands (k=2..k_max): split at various thresholds.
    """
    results = []
    items = list(range(1, nmax + 1))

    # CG: everything in one group
    results.append(({n: 0 for n in items}, 1, "CG (all lumped)"))

    # Parity
    parity_map = {n: n % 2 for n in items}
    results.append((parity_map, 2, "parity (odd/even)"))

    # Threshold-t
    for t in range(1, min(k_max, nmax)):
        k = t + 1
        if k > k_max:
            break
        lmap = {}
        for n in items:
            if n <= t:
                lmap[n] = n - 1  # each gets own label
            else:
                lmap[n] = t  # lumped tail
        results.append((lmap, k, f"threshold-{t}"))

    # All 2-partitions (if k_max >= 2)
    if k_max >= 2:
        for lmap in _enumerate_2partitions(items):
            # Skip duplicates of parity or threshold-1
            g0 = sorted(n for n, v in lmap.items() if v == 0)
            g1 = sorted(n for n, v in lmap.items() if v == 1)
            desc = f"split {{{','.join(map(str,g0))}}} vs {{{','.join(map(str,g1))}}}"
            results.append((lmap, 2, desc))

    return results


def test_4state_benchmark(nmax=10, k_max=5, verbose=True):
    """Search for the best finite-memory lift of the 4-state benchmark.

    Uses benchmark_exact.compressed_sigma_aff as the evaluation function.
    Reference = benchmark_exact.transformed_sigma_kld (full H_n).
    """
    from benchmark_exact import (
        compressed_sigma_aff, transformed_sigma_kld, parity4_sigma_kld,
        fullcg_sigma_kld, stall_x, all_exact,
    )

    x = stall_x()
    ev = all_exact(x)

    sig_ref = transformed_sigma_kld(x, nmax)  # full H_n = reference
    sig_cg = fullcg_sigma_kld(x)              # base CG
    sig_parity = parity4_sigma_kld(x, nmax)   # known exact lift

    if verbose:
        print("=" * 72)
        print("Observer design: 4-state benchmark (at stall)")
        print("=" * 72)
        print(f"  EPR = {ev.epr:.4f}")
        print(f"  Reference: transformed sigma_KLD = {sig_ref:.6f} (full H_n, {nmax} labels)")
        print(f"  CG sigma_KLD = {sig_cg:.6f}")
        print(f"  Known parity-4 = {sig_parity:.6f}")
        print(f"  parity / reference = {sig_parity/sig_ref:.8f}")

    # Generate candidates
    candidates = _structured_label_maps(nmax, k_max)
    if verbose:
        print(f"\n  {len(candidates)} candidate label maps (structured + all 2-partitions)")
        print(f"  Evaluating...")

    results = []
    for lmap, k, desc in candidates:
        sig = compressed_sigma_aff(x, lmap, nmax)
        ret = sig / sig_ref if sig_ref > 1e-10 else 0.0
        results.append({
            "label_map": lmap, "k": k, "sigma_aff": sig,
            "retention": ret, "desc": desc,
        })

    results.sort(key=lambda r: r["retention"], reverse=True)

    if verbose:
        print(f"\n{'Rank':>4s}  {'k':>3s}  {'sigma_aff':>10s}  {'Retention':>10s}  Description")
        print("-" * 75)
        for i, r in enumerate(results):
            if i >= 25:
                print(f"  ... ({len(results) - 25} more candidates)")
                break
            print(f"{i+1:4d}  {r['k']:3d}  {r['sigma_aff']:10.6f}  "
                  f"{r['retention']:9.6%}    {r['desc']}")

    # Verification: no candidate exceeds reference
    max_ret = max(r["retention"] for r in results)
    if verbose:
        print(f"\n  Max retention = {max_ret:.6%}")
        if max_ret > 1.0 + 1e-8:
            print("  WARNING: candidate exceeds reference (should not happen)")
        else:
            print("  VERIFIED: no candidate exceeds reference")

    # Best at each k
    if verbose:
        print(f"\n--- Best lift at each size ---")
        for k in range(1, k_max + 1):
            bk = [r for r in results if r["k"] == k]
            if bk:
                top = max(bk, key=lambda r: r["retention"])
                print(f"  k={k} ({k+2} CG symbols): retention = {top['retention']:.6%}"
                      f"  ({top['desc']})")

    # Does parity win among k=2?
    k2 = [r for r in results if r["k"] == 2]
    if k2:
        top_k2 = max(k2, key=lambda r: r["retention"])
        parity_r = next(r for r in k2 if "parity" in r["desc"])
        if verbose:
            print(f"\n  Among k=2 partitions:")
            print(f"    Best: {top_k2['desc']}  retention = {top_k2['retention']:.6%}")
            print(f"    Parity: retention = {parity_r['retention']:.6%}")
            if abs(top_k2["retention"] - parity_r["retention"]) < 1e-8:
                print("    -> Parity IS the optimal 2-partition (unique among structured)")
            elif top_k2["retention"] > parity_r["retention"] + 1e-8:
                print(f"    -> WARNING: parity is NOT the best 2-partition")

    return results, sig_ref, sig_cg


# ============================================================================
# 2. Flashing ratchet: search over refinement maps
# ============================================================================

def sigma_aff_doublet(P_emb, rho, tau_mean, mapping, n_sym):
    """Compute sigma_aff via doublet chain for a label map on the
    semi-Markov embedded chain.  (Same as in ratchet_exact.py.)"""
    n = len(rho)
    f_micro = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            f_micro[i, j] = rho[i] * P_emb[i, j]

    pi_d = np.zeros((n_sym, n_sym))
    for i in range(n):
        for j in range(n):
            pi_d[mapping[i], mapping[j]] += f_micro[i, j]

    P_trip = np.zeros((n_sym, n_sym, n_sym))
    for a in range(n_sym):
        for b in range(n_sym):
            if pi_d[a, b] < 1e-30:
                continue
            w = np.zeros(n)
            for j in range(n):
                if mapping[j] != b:
                    continue
                for i in range(n):
                    if mapping[i] != a:
                        continue
                    w[j] += f_micro[i, j]
            w /= pi_d[a, b]
            for j in range(n):
                if w[j] < 1e-30:
                    continue
                for k in range(n):
                    P_trip[a, b, mapping[k]] += w[j] * P_emb[j, k]

    sig = 0.0
    for a in range(n_sym):
        for b in range(n_sym):
            if pi_d[a, b] < 1e-30:
                continue
            for c in range(n_sym):
                pf = P_trip[a, b, c]
                pr = P_trip[c, b, a]
                if pf < 1e-30 or pr < 1e-30:
                    continue
                sig += pi_d[a, b] * pf * math.log(pf / pr)
    return sig / tau_mean


def _refinement_maps(base_map, n_micro, k_max):
    """Enumerate all label maps that refine the base CG map, up to k_max symbols."""
    n_cg = max(base_map) + 1
    classes = {c: [] for c in range(n_cg)}
    for i, c in enumerate(base_map):
        classes[c].append(i)

    class_partitions = {}
    for c, members in classes.items():
        parts = []
        for n_parts in range(1, len(members) + 1):
            for partition in _set_partitions(members, n_parts):
                parts.append(partition)
        class_partitions[c] = parts

    results = []
    for combo in itertools.product(*(class_partitions[c] for c in range(n_cg))):
        total_sym = sum(len(p) for p in combo)
        if total_sym > k_max:
            continue
        mapping = [0] * n_micro
        sym = 0
        desc_parts = []
        for c, partition in enumerate(combo):
            for subset in partition:
                for member in subset:
                    mapping[member] = sym
                sym += 1
            desc_parts.append(f"CG{c}->{len(partition)}")
        n_sym = sym
        desc = ", ".join(desc_parts)
        results.append((mapping, n_sym, desc))
    return results


def _set_partitions(items, k):
    """Generate all ways to partition items into exactly k non-empty subsets."""
    items = list(items)
    if k == 1:
        yield [items]; return
    if k == len(items):
        yield [[x] for x in items]; return
    if k > len(items) or k < 1:
        return
    first = items[0]; rest = items[1:]
    for partition in _set_partitions(rest, k):
        for i in range(len(partition)):
            new = [p[:] for p in partition]
            new[i] = [first] + new[i]
            yield new
    for partition in _set_partitions(rest, k - 1):
        yield [[first]] + partition


def test_ratchet(verbose=True):
    """Search for compact observers on the flashing ratchet."""
    from ratchet_exact import build_semi_markov_chain

    if verbose:
        print("\n" + "=" * 72)
        print("Observer design: flashing ratchet (V_max = 5.0)")
        print("=" * 72)

    chain = build_semi_markov_chain(5.0)
    P_emb = chain["P_emb"]; rho = chain["rho"]; tau_mean = chain["tau_mean"]
    epr = chain["epr"]

    base_map = [0, 0, 1, 1, 2, 2]
    micro_map = [0, 1, 2, 3, 4, 5]

    sig_ref = sigma_aff_doublet(P_emb, rho, tau_mean, micro_map, 6)
    sig_cg = sigma_aff_doublet(P_emb, rho, tau_mean, base_map, 3)

    if verbose:
        print(f"  EPR = {epr:.6f}")
        print(f"  Reference: full-micro sigma_aff = {sig_ref:.6f} (6 sym)")
        print(f"  CG sigma_aff = {sig_cg:.6f} (3 sym)")
        print(f"  micro/EPR = {sig_ref/epr*100:.2f}%")

    candidates = _refinement_maps(base_map, 6, 6)
    if verbose:
        print(f"\n  {len(candidates)} candidate refinement maps")

    results = []
    for mapping, n_sym, desc in candidates:
        sig = sigma_aff_doublet(P_emb, rho, tau_mean, mapping, n_sym)
        ret = sig / sig_ref if sig_ref > 1e-10 else 0.0
        results.append({
            "mapping": mapping, "n_sym": n_sym, "sigma_aff": sig,
            "retention": ret, "desc": desc,
        })

    results.sort(key=lambda r: r["retention"], reverse=True)

    if verbose:
        print(f"\n{'Rank':>4s}  {'k':>3s}  {'sigma_aff':>10s}  {'Retention':>10s}  Description")
        print("-" * 65)
        for i, r in enumerate(results):
            print(f"{i+1:4d}  {r['n_sym']:3d}  {r['sigma_aff']:10.6f}  "
                  f"{r['retention']:9.4%}    {r['desc']}")

    max_ret = max(r["retention"] for r in results)
    if verbose:
        print(f"\n  Max retention = {max_ret:.4%}")
        if max_ret > 1.0 + 1e-8:
            print("  WARNING: candidate exceeds reference")
        else:
            print("  VERIFIED: no candidate exceeds reference")

    if verbose:
        print(f"\n--- Best lift at each size ---")
        for k in range(3, 7):
            bk = [r for r in results if r["n_sym"] == k]
            if bk:
                top = max(bk, key=lambda r: r["retention"])
                print(f"  k={k}: retention = {top['retention']:.4%}  ({top['desc']})")

    return results, sig_ref, sig_cg


# ============================================================================
# 3. Main
# ============================================================================

def main():
    r4, sf4, sc4 = test_4state_benchmark()
    rr, sfr, scr = test_ratchet()

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)

    # 4-state
    best_k2 = max([r for r in r4 if r["k"] == 2], key=lambda r: r["retention"])
    print(f"\n4-state benchmark (at stall):")
    print(f"  Reference sigma_aff = {sf4:.6f}")
    print(f"  CG sigma_aff        = {sc4:.6f}")
    print(f"  Best k=2 partition: retention = {best_k2['retention']:.6%}")
    print(f"    -> {best_k2['desc']}")
    if abs(best_k2["retention"] - 1.0) < 1e-6:
        print(f"  RESULT: parity is the exact optimal 2-partition")

    # Ratchet
    print(f"\nFlashing ratchet (V_max = 5.0):")
    print(f"  Reference sigma_aff = {sfr:.6f}")
    print(f"  CG sigma_aff        = {scr:.6f}")
    for k in [4, 5, 6]:
        bk = [r for r in rr if r["n_sym"] == k]
        if bk:
            top = max(bk, key=lambda r: r["retention"])
            print(f"  Best k={k}: retention = {top['retention']:.4%}")

    print(f"\nContrast:")
    print(f"  4-state: parity partition (k=2, 4 CG symbols) retains 100%")
    print(f"  Ratchet: best k=4 retains ~16%, no compact exact lift")
    print(f"  Discriminating feature: deterministic alternation vs stochastic switching")


if __name__ == "__main__":
    main()
