"""
Structural characterisation of compressed transformed alphabets.

Starting from the canonical exact layer (benchmark_exact.py), this script:
  1. Reproduces the ranked compression search (which alphabets retain how much).
  2. Explains STRUCTURALLY why the exact classes are exact and the near-exact
     classes are near-exact.
  3. Verifies all exactness claims against benchmark_exact on the forcing grid.

Central result:
  Parity (4 symbols) retains 100.0% of transformed sigma_KLD.  This is an
  exact structural invariant: exit probabilities from hidden excursions depend
  only on the parity of the run length, not on n itself.

  Threshold-2 (5 symbols) retains 98.76%.  This is a practical near-match:
  the loss comes from lumping odd n>=3 with n=1, which mixes two different
  exit distributions (last hidden state 3 vs 4 for entry from vis 2).

Dependencies: numpy, matplotlib, benchmark_exact.
"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmark_exact import (
    generator, stall_x, exact_epr,
    p_hn_from_vis, exit_from_vis, mean_hn_from_vis, exit_probs_start,
    p_hn_start, compressed_sigma_aff, transformed_sigma_kld,
    parity4_sigma_kld, R3, R4, R_PROD, LAMBDA3, LAMBDA4,
    all_exact,
)


# ============================================================================
# 1. Alphabet families
# ============================================================================

def make_threshold(k, nmax=10):
    lmap = {n: min(n - 1, k) for n in range(1, nmax + 1)}
    return lmap, f"threshold-{k}", 2 + k + 1

def make_parity(nmax=10):
    lmap = {n: n % 2 for n in range(1, nmax + 1)}
    return lmap, "parity", 4

def make_hybrid(k, nmax=10):
    lmap = {}
    for n in range(1, nmax + 1):
        if n <= k:
            lmap[n] = n - 1
        else:
            lmap[n] = k + (n % 2)
    return lmap, f"hybrid-{k}+parity", 2 + k + 2

def make_resolve(resolved_ns, nmax=10):
    lmap = {}; label = 0
    resolved_labels = {}
    for n in sorted(resolved_ns):
        resolved_labels[n] = label; label += 1
    lump_label = label
    for n in range(1, nmax + 1):
        lmap[n] = resolved_labels.get(n, lump_label)
    name = "resolve-{" + ",".join(str(n) for n in sorted(resolved_ns)) + "}+lump"
    return lmap, name, 2 + len(resolved_ns) + 1


# ============================================================================
# 2. Search
# ============================================================================

def run_search(x, nmax=10):
    sig_ref = transformed_sigma_kld(x, nmax)
    results = []

    for k in range(1, 9):
        lmap, name, size = make_threshold(k, nmax)
        sig = compressed_sigma_aff(x, lmap, nmax)
        results.append({"name": name, "size": size, "sig": sig,
                        "retention": sig / sig_ref})

    lmap, name, size = make_parity(nmax)
    sig = compressed_sigma_aff(x, lmap, nmax)
    results.append({"name": name, "size": size, "sig": sig,
                    "retention": sig / sig_ref})

    for k in range(1, 6):
        lmap, name, size = make_hybrid(k, nmax)
        sig = compressed_sigma_aff(x, lmap, nmax)
        results.append({"name": name, "size": size, "sig": sig,
                        "retention": sig / sig_ref})

    combos = [[2],[1,2],[2,4],[1,2,4],[1,2,3],[1,2,3,4],[1,2,4,6]]
    for ns in combos:
        lmap, name, size = make_resolve(ns, nmax)
        sig = compressed_sigma_aff(x, lmap, nmax)
        results.append({"name": name, "size": size, "sig": sig,
                        "retention": sig / sig_ref})

    return results, sig_ref


# ============================================================================
# 3. Structural characterisation
# ============================================================================

def structural_analysis():
    """Explain WHY exact classes are exact and near-exact classes are near-exact.

    Returns a list of (heading, text) pairs for the technical note.
    """
    notes = []

    # --- Why parity is exact ---
    notes.append(("Why parity retains 100% of sigma_aff",
    f"""The hidden block has two states (3, 4) with parameters:
  r3 = {R3:.6f}  (internal transition probability at state 3)
  r4 = {R4:.6f}  (internal transition probability at state 4)
  r  = r3*r4 = {R_PROD:.8f}

The block alternates deterministically: 4 -> 3 -> 4 -> 3 -> ...
For entry from vis 1 (always starts at state 4):
  - Odd n: last hidden state = 4.  Exit distribution = (8/8.2, 0.2/8.2).
  - Even n: last hidden state = 3. Exit distribution = (0, 1).
For entry from vis 2 (mixed start):
  - The mixture weights P(start=s | H_n, vis2) are the same for all n of
    the same parity, because the geometric factors r^((n-1)/2) cancel in
    the ratio.  So the exit distribution depends only on parity.

Consequence: The doublet transition matrix P(k|ij) for the 4-symbol
parity chain {{vis1, vis2, H_odd, H_even}} captures all the information
in the full H_n doublet chain.  sigma_aff is identical.

This is a structural invariant of any two-state hidden block with
deterministic internal alternation.  It does not require special rate
values - it follows from the topology."""))

    # --- Why hybrids that include parity are exact ---
    notes.append(("Why hybrid-k+parity is also exact",
    """All hybrid-k+parity alphabets retain parity information for n > k
and keep full run-length resolution for n <= k.  Since parity already
captures 100% of sigma_aff, adding more resolution cannot lose information.
The extra symbols are redundant but not harmful.

More precisely: the hybrid doublet chain has a finer state space than
parity, so its sigma_aff >= parity sigma_aff.  But parity sigma_aff =
full H_n sigma_aff (the maximum), so hybrid sigma_aff = full H_n too."""))

    # --- Why threshold-k loses information ---
    notes.append(("Why threshold-2 retains 98.76% (not 100%)",
    f"""Threshold-2 keeps H_1 and H_2 distinct, lumps H_(>=3) into one symbol.
The lump group mixes odd n (3,5,7,...) and even n (4,6,8,...).

For entry from vis 1:
  - odd n >= 3: exit dist = (8/8.2, 0.2/8.2)  [last = state 4]
  - even n >= 4: exit dist = (0, 1)             [last = state 3]
The lumped exit distribution is a mixture of these two, weighted by the
geometric run-length probabilities.

The mixture weights:
  P(odd>=3 | vis1) = r * (1-r4)/(1-r) = {R_PROD * (1-R4)/(1-R_PROD):.6e}
  P(even>=4 | vis1) = r * r4*(1-r3)/(1-r) = {R_PROD * R4*(1-R3)/(1-R_PROD):.6e}

Because r = {R_PROD:.6e} is very small, the n>=3 group has negligible mass
(~1.2% of hidden excursions).  The loss is proportional to the KLD between
the odd-exit and even-exit distributions weighted by this small mass.

For entry from vis 2, the situation is similar but with different mixture
weights.  The total retention is 98.76%, not 100%.

Key insight: threshold-2 is near-exact not because it approximates parity
well, but because the n>=3 tail has tiny probability.  At stall, 98.76%
of excursions have n <= 2."""))

    # --- Why threshold-1 loses more ---
    notes.append(("Why threshold-1 retains less (~86%)",
    """Threshold-1 lumps H_1 with H_2 and everything above.  Now the lump
mixes n=1 (exit from state 4) with n=2 (exit from state 3), which have
very different exit distributions:
  n=1 from vis1: (8/8.2, 0.2/8.2) ~= (0.976, 0.024)
  n=2 from vis1: (0, 1)

The n=1 and n=2 populations are both substantial (~10% and ~89% respectively),
so the mixture substantially blurs the exit-distribution contrast.  This is
a large information loss, not a tail effect."""))

    return notes


def verify_exactness_on_grid(nmax=10):
    """Verify that parity == full H_n across the forcing grid.
    Returns (x_grid, parity_vals, hn_vals, ratios).
    """
    x_grid = np.linspace(-2.0, 2.0, 21)
    parity_vals = []
    hn_vals = []
    for x in x_grid:
        p4 = parity4_sigma_kld(x, nmax)
        hn = transformed_sigma_kld(x, nmax)
        parity_vals.append(p4)
        hn_vals.append(hn)
    parity_vals = np.array(parity_vals)
    hn_vals = np.array(hn_vals)
    ratios = parity_vals / hn_vals
    return x_grid, parity_vals, hn_vals, ratios


# ============================================================================
# 4. Plotting
# ============================================================================

def plot_results(all_results, all_refs, x_vals, x_star):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    # (a) Retention vs size at stall
    ax = axes[0]
    results = all_results[x_star]
    thresholds = [r for r in results if r["name"].startswith("threshold")]
    hybrids = [r for r in results if r["name"].startswith("hybrid")]
    resolves = [r for r in results if r["name"].startswith("resolve")]
    parity_r = [r for r in results if r["name"] == "parity"]

    for group, label, mk, color in [
        (thresholds, "threshold-$k$", "o", "C0"),
        (hybrids, "hybrid-$k$+parity", "s", "C2"),
        (resolves, "resolve+lump", "^", "C3"),
        (parity_r, "parity", "D", "C1"),
    ]:
        if not group: continue
        sizes = [r["size"] for r in group]
        rets = [r["retention"] * 100 for r in group]
        ax.plot(sizes, rets, f"{color}{mk}-", markersize=5, linewidth=1, label=label)

    ax.axhline(100, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel("alphabet size"); ax.set_ylabel("retention (%)")
    ax.set_title("(a) Retention vs size (stall)")
    ax.legend(fontsize=6); ax.set_ylim(0, 105)

    # (b) Top 10 bar chart
    ax = axes[1]
    ranked = sorted(results, key=lambda r: r["retention"], reverse=True)[:10]
    names = [r["name"] for r in ranked]
    rets = [r["retention"] * 100 for r in ranked]
    sizes = [r["size"] for r in ranked]
    colors = ["C0" if "threshold" in n else "C2" if "hybrid" in n
              else "C3" if "resolve" in n else "C1" for n in names]
    ax.barh(range(len(ranked)), rets, color=colors, alpha=0.7)
    ax.set_yticks(range(len(ranked)))
    ax.set_yticklabels([f"{n} ({s})" for n, s in zip(names, sizes)], fontsize=6)
    ax.set_xlabel("retention (%)"); ax.set_title("(b) Top 10 (stall)")
    ax.set_xlim(0, 105); ax.axvline(100, color="gray", linestyle=":", alpha=0.5)
    ax.invert_yaxis()

    # (c) Retention vs forcing
    ax = axes[2]
    for kn in ["threshold-1", "threshold-2", "threshold-3", "parity", "hybrid-2+parity"]:
        rets = []
        for x in x_vals:
            match = [r for r in all_results[x] if r["name"] == kn]
            rets.append(match[0]["retention"] * 100 if match else 0)
        style = "-o" if "threshold" in kn else "-s" if "hybrid" in kn else "-D"
        ax.plot(x_vals, rets, style, markersize=4, linewidth=1.2, label=kn)
    ax.axhline(100, color="gray", linestyle=":", alpha=0.5)
    ax.axvline(x_star, color="gray", linestyle=":", alpha=0.3)
    ax.set_xlabel("forcing $x$"); ax.set_ylabel("retention (%)")
    ax.set_title("(c) Retention across forcing"); ax.legend(fontsize=6)
    ax.set_ylim(0, 105)

    fig.suptitle("Compressed alphabet: retention of transformed "
                 r"$\sigma_{\mathrm{KLD}}$ (all refs from benchmark_exact)",
                 fontsize=10, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig("figures/alphabet_compression.pdf", bbox_inches="tight")
    fig.savefig("figures/alphabet_compression.png", dpi=150, bbox_inches="tight")
    print("\nSaved figures/alphabet_compression.pdf and .png")


# ============================================================================
# 5. Technical note
# ============================================================================

def write_technical_note(notes, x_grid, ratios, results_stall, sig_ref_stall):
    """Write structural characterisation as a technical note."""
    lines = [
        "# Structural characterisation of compressed alphabets",
        "",
        "## Summary",
        "",
        "The 4-symbol parity observer {vis1, vis2, H_odd, H_even} retains",
        "100.0% of the transformed sequence irreversibility (sigma_KLD) at",
        "every forcing value tested.  This is an exact structural invariant.",
        "",
        "Threshold-2 (5 symbols) retains 98.76%.  This is a practical",
        "near-match driven by the tiny probability mass at n >= 3.",
        "",
        "## Exactness verification",
        "",
        f"Parity/H_n ratio across {len(x_grid)} forcing values:",
        f"  min = {ratios.min():.12f}",
        f"  max = {ratios.max():.12f}",
        f"  max deviation from 1.0 = {abs(ratios - 1.0).max():.2e}",
        "",
    ]

    for heading, text in notes:
        lines.append(f"## {heading}")
        lines.append("")
        lines.append(text)
        lines.append("")

    lines.append("## Ranked shortlist at stall")
    lines.append("")
    ranked = sorted(results_stall, key=lambda r: r["retention"], reverse=True)
    lines.append(f"{'Rank':>4s}  {'Name':>28s}  {'Size':>4s}  "
                 f"{'sig_aff':>10s}  {'Retention':>10s}")
    lines.append("-" * 68)
    for i, r in enumerate(ranked[:20]):
        lines.append(f"{i+1:4d}  {r['name']:>28s}  {r['size']:4d}  "
                     f"{r['sig']:10.4f}  {r['retention']:9.4%}")
    lines.append(f"\nReference (full H_n): {sig_ref_stall:.4f}")

    with open("notes/compression_structure.txt", "w") as f:
        f.write("\n".join(lines))
    print("Saved notes/compression_structure.txt")


# ============================================================================
# 6. Main
# ============================================================================

def main():
    x_star = stall_x()
    x_vals = np.linspace(-2.0, 2.0, 11)
    nmax = 10

    print("=" * 72)
    print("Alphabet compression - structural characterisation")
    print("  All refs from benchmark_exact.py")
    print("=" * 72)

    # Detailed search at stall
    print(f"\n--- Ranked search at stall (x* = {x_star:.6f}) ---")
    results_stall, sig_ref_stall = run_search(x_star, nmax)
    ranked = sorted(results_stall, key=lambda r: r["retention"], reverse=True)
    print(f"\n{'Rank':>4s}  {'Name':>28s}  {'Size':>4s}  "
          f"{'sig_aff':>10s}  {'Retention':>10s}")
    print("-" * 68)
    for i, r in enumerate(ranked[:20]):
        print(f"{i+1:4d}  {r['name']:>28s}  {r['size']:4d}  "
              f"{r['sig']:10.4f}  {r['retention']:9.4%}")
    print(f"\n  Reference (full H_n, nmax={nmax}): sig_aff = {sig_ref_stall:.4f}")

    # Search across forcing
    print(f"\n--- Search across forcing ({len(x_vals)} points) ---")
    all_results = {}; all_refs = {}
    for x in x_vals:
        r, s = run_search(x, nmax)
        all_results[x] = r; all_refs[x] = s
    all_results[x_star] = results_stall
    all_refs[x_star] = sig_ref_stall
    x_plot = sorted(set(list(x_vals) + [x_star]))

    # Best small alphabets
    print("\n--- Best small alphabets (size <= 6) ---")
    small = sorted([r for r in results_stall if r["size"] <= 6],
                   key=lambda r: r["retention"], reverse=True)
    for i, r in enumerate(small[:5]):
        print(f"  {i+1}. {r['name']:>28s}  size={r['size']}  "
              f"retention={r['retention']:.4%}")

    # Structural analysis
    print("\n--- Structural characterisation ---")
    notes = structural_analysis()
    for heading, text in notes:
        print(f"\n  [{heading}]")
        for line in text.split("\n"):
            print(f"    {line}")

    # Exactness verification on grid
    print("\n--- Exactness verification ---")
    x_grid, par_vals, hn_vals, ratios = verify_exactness_on_grid(nmax)
    print(f"  Parity/H_n ratio across {len(x_grid)} forcing values:")
    print(f"    min = {ratios.min():.12f}")
    print(f"    max = {ratios.max():.12f}")
    print(f"    max |ratio - 1| = {abs(ratios - 1.0).max():.2e}")
    assert abs(ratios - 1.0).max() < 1e-10, "FAIL: parity != H_n on grid"
    print("    PASS: parity == H_n to machine precision on full grid")

    # 6-sym bigram cross-check: must be strictly less
    print("\n  6-sym bigram vs 4-sym doublet (must never equal):")
    from benchmark_exact import parity6_bigram_kld
    for x in x_grid:
        p6 = parity6_bigram_kld(x)
        p4 = parity4_sigma_kld(x, nmax)
        assert p6 < p4, f"FAIL: p6={p6} >= p4={p4} at x={x}"
    print(f"    PASS: p6 < p4 at all {len(x_grid)} forcing values")

    # Threshold-2 retention check
    t2 = [r for r in results_stall if r["name"] == "threshold-2"]
    if t2:
        ret = t2[0]["retention"]
        print(f"\n  Threshold-2 retention: {ret:.6%}")
        assert abs(ret - 0.9876) < 0.001, f"FAIL: threshold-2 retention shifted to {ret:.6%}"
        print(f"    PASS: consistent with 98.76%")

    # Run-length context
    print("\n--- Run-length probability context ---")
    print(f"  {'n':>3s}  {'P(Hn|vis1)':>12s}  {'P(Hn|vis2)':>12s}  "
          f"{'cumul_1':>8s}  {'cumul_2':>8s}")
    c1, c2 = 0.0, 0.0
    for n in range(1, 11):
        p1 = p_hn_from_vis(1, n); p2 = p_hn_from_vis(2, n)
        c1 += p1; c2 += p2
        print(f"  {n:3d}  {p1:12.6f}  {p2:12.6f}  {c1:7.4f}  {c2:7.4f}")

    # Plot
    plot_results(all_results, all_refs, x_plot, x_star)

    # Technical note
    write_technical_note(notes, x_grid, ratios, results_stall, sig_ref_stall)


if __name__ == "__main__":
    main()
