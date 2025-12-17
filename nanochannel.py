# -*- coding: utf-8 -*-
"""
Layered nanochannel Monte-Carlo simulator for GO / HGO (MFPT, G-map, paths)
- Random-walk diffusion on a 2D lattice with local conductance weights
- Debye-aware slit vs through-nanopore conductance models
- Tortuosity, cross-link density, macro-defects
- Sweep over electrolyte concentration (1e-5 ... 1 M, decade steps)

Requires: numpy, matplotlib, pandas
"""

import numpy as np
import random
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Global settings & RNG
# -----------------------------
RNG_SEED = 20251101
rng = np.random.default_rng(RNG_SEED)

# Canvas (lattice) size (y,x)
H, W = 18, 36
OPEN = 0   # 0 = open (channel), 1 = blocked (solid)

# Geometric/physical constants
H_SLIT_NM   = 1.4   # interlayer slit height (nm)
T_SHEET_NM  = 1.5   # single sheet thickness (nm) -> through-pore length
FORWARD_BIAS = 1.08 # mild +x bias to emulate field-driven drift

# -----------------------------
# Helper: Debye length (nm)
# -----------------------------
def debye_length_nm(I_M: float) -> float:
    """
    Debye length in nm for ionic strength I (M), 25°C approx:
        lambda_D ≈ 0.304 / sqrt(I)
    """
    I = max(I_M, 1e-12)
    return 0.304 / (I ** 0.5)

# -----------------------------
# Local conductance models
# -----------------------------
def S_slit(h_nm: float, lam_nm: float,
           a: float = 0.65, b: float = 0.35,
           Smin: float = 0.12, Smax: float = 3.0) -> float:
    """
    Slit (interlayer) local conductance weight.
    a*bulk(h/(h+2*lambda)) + b*surface(lambda/h)
    """
    h   = max(h_nm,   0.2)
    lam = max(lam_nm, 0.1)
    val = a * (h / (h + 2.0 * lam)) + b * (lam / h)
    return float(np.clip(val, Smin, Smax))

def S_through(dp_nm: float, lam_nm: float, t_nm: float,
              a: float = 0.70, b: float = 0.30, gamma: float = 0.00,
              Smin: float = 0.2, Smax: float = 5.0) -> float:
    """
    Through-nanopore (cylindrical) local conductance weight.
    bulk ~ a*(dp^2 / t), surface ~ b*(lambda/dp), optional big-pore penalty gamma*[dp/lambda - 3]_+
    """
    dp  = max(dp_nm,   0.4)
    lam = max(lam_nm,  0.1)
    t   = max(t_nm,    0.4)
    bulk    = (dp * dp) / t / 10.0
    surf    = lam / dp
    penalty = gamma * max(0.0, (dp / lam) - 3.0)
    val = a * bulk + b * surf - penalty
    return float(np.clip(val, Smin, Smax))

# -----------------------------
# Lattice builders
# -----------------------------
def _base_grid():
    """Return blocked grid (all 1), zero conductance map, and height map."""
    grid = np.ones((H, W), dtype=np.int8)
    G    = np.zeros((H, W), dtype=float)
    hnm  = np.zeros((H, W), dtype=float)
    return grid, G, hnm

def _ensure_open_edges(grid: np.ndarray, G: np.ndarray, hnm: np.ndarray):
    """
    Ensure at least one open cell in left/right edges to define source/sink boundaries.
    """
    for y in range(H):
        if grid[y, 1] == OPEN:
            grid[y, 0] = OPEN
            G[y, 0]    = max(G[y, 0], 1.0)
            hnm[y, 0]  = hnm[y, 1] if hnm[y, 1] > 0 else H_SLIT_NM
        if grid[y, W-2] == OPEN:
            grid[y, W-1] = OPEN
            G[y, W-1]    = max(G[y, W-1], 1.0)
            hnm[y, W-1]  = hnm[y, W-2] if hnm[y, W-2] > 0 else H_SLIT_NM

def carve_macro_defects_GO(grid: np.ndarray,
                           hnm: np.ndarray,
                           density: float = 0.10,
                           island_prob: float = 0.7):
    """
    Impose macro-scale defects (void rims, wrinkle-induced traps) for GO:
    create small blocked islands and occasional dead-end cavities.
    """
    for y in range(2, H-2):
        for x in range(3, W-3):
            if rng.random() < density:
                bh = rng.integers(2, 4)  # height of block
                bw = rng.integers(2, 4)  # width of block
                ys, xs = y, x
                for yy in range(ys, min(H-1, ys + bh)):
                    for xx in range(xs, min(W-1, xs + bw)):
                        grid[yy, xx] = 1  # blocked wall
                # leave a one-cell cavity sometimes (dead-end)
                if (rng.random() < island_prob
                    and ys + 1 < H - 1 and xs + 1 < W - 1):
                    grid[ys + 1, xs + 1] = OPEN
                    hnm[ys + 1, xs + 1]  = H_SLIT_NM
    return grid, hnm

def build_material_lattice(tau: float,
                           dp_mean: float,
                           dp_jit: float,
                           cross_rate: float,
                           meander_amp: int,
                           neck_every: int,
                           macro_defects: bool = False):
    """
    Build a layered lattice with:
      - three interlayer slit lanes (h = H_SLIT_NM)
      - random meandering (tortuosity proxy)
      - vertical through-pore cross-links (dp ~ N(mean, jit))
      - optional macro defects (GO)
      - a guaranteed straight backbone lane (center row) to ensure percolation
    Returns: grid (0/1), base conductance map (zeros), height/diameter map (nm)
    """
    grid, G, hnm = _base_grid()

    # Lay 3 interlayer lanes
    rows = []
    y0 = 2
    for _ in range(3):
        y = int(np.clip(y0, 1, H - 2))
        rows.append(y)
        y0 += 5

    for y in rows:
        yc = y
        for x in range(W):
            if x % 5 == 0:
                yc = int(np.clip(y + rng.integers(-meander_amp, meander_amp + 1), 1, H - 2))
            # open slit lane cells
            grid[yc, x] = OPEN
            G[yc, x]    = 1.0
            hnm[yc, x]  = H_SLIT_NM
            # side corridors
            if rng.random() < 0.55:
                if yc - 1 >= 0:
                    grid[yc - 1, x] = OPEN
                    G[yc - 1, x]    = 1.0
                    hnm[yc - 1, x]  = H_SLIT_NM
                if yc + 1 < H:
                    grid[yc + 1, x] = OPEN
                    G[yc + 1, x]    = 1.0
                    hnm[yc + 1, x]  = H_SLIT_NM
            # neck restriction
            if x % neck_every == 0 and 0 < x < W - 1:
                if yc + 1 < H:
                    grid[yc + 1, x] = 1  # block a side path

    # Through-pore vertical crosslinks
    for i in range(len(rows) - 1):
        y_top, y_bot = rows[i], rows[i + 1]
        for x in range(2, W - 2):
            if rng.random() < cross_rate:
                dp = max(0.5, rng.normal(dp_mean, dp_jit))
                for yy in range(min(y_top, y_bot), max(y_top, y_bot) + 1):
                    grid[yy, x] = OPEN
                    G[yy, x]    = 1.0
                    # Mark effective opening at these positions using dp
                    hnm[yy, x]  = max(hnm[yy, x], dp)

    # Guaranteed backbone (straight lane) to avoid percolation failure
    yb = H // 2
    for x in range(W):
        grid[yb, x] = OPEN
        G[yb, x]    = 1.0
        hnm[yb, x]  = H_SLIT_NM

    # Optional: macro-defects for GO
    if macro_defects:
        grid, hnm = carve_macro_defects_GO(grid, hnm, density=0.10, island_prob=0.7)

    _ensure_open_edges(grid, G, hnm)
    return grid, G, hnm

# -----------------------------
# Random-walk simulator
# -----------------------------
_MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]

def simulate_random_walk(grid: np.ndarray,
                         Gfield: np.ndarray,
                         walkers: int = 60,
                         max_steps: int = 6000,
                         forward_bias: float = FORWARD_BIAS,
                         tau_scale: float = 1.0,
                         trace: bool = False):
    """
    Weighted random walk with absorbing boundary at right edge.
    Transition probability to a neighbor ~ G(neighbor), with a mild +x bias.
    Returns dict with MFPT, v_eff (∝ W/MFPT scaled by 1/tau^2), hit ratio, samples, traces.
    """
    open_left = [(y, 0) for y in range(H) if grid[y, 0] == OPEN]
    sinks = set([(y, W - 1) for y in range(H) if grid[y, W - 1] == OPEN])
    if not open_left:
        # open one cell if necessary
        for y in range(H):
            if grid[y, 1] == OPEN:
                grid[y, 0] = OPEN
                Gfield[y, 0] = max(Gfield[y, 0], 1.0)
                open_left = [(y, 0)]
                break
    if not sinks:
        for y in range(H - 1, -1, -1):
            if grid[y, W - 2] == OPEN:
                grid[y, W - 1] = OPEN
                Gfield[y, W - 1] = max(Gfield[y, W - 1], 1.0)
                sinks.add((y, W - 1))
                break

    samples = []
    traces = []

    for i in range(walkers):
        y, x = random.choice(open_left)
        if x + 1 < W and grid[y, x + 1] == OPEN:
            x += 1
        path = [(y, x)]
        steps = 0
        while steps < max_steps:
            if (y, x) in sinks or x == W - 1:
                samples.append(steps)
                break
            neigh = []
            weights = []
            for dy, dx in _MOVES:
                yn, xn = y + dy, x + dx
                if 0 <= yn < H and 0 <= xn < W and grid[yn, xn] == OPEN:
                    w = max(Gfield[yn, xn], 1e-6)
                    if dx == 1:
                        w *= forward_bias
                    neigh.append((yn, xn))
                    weights.append(w)
            if not neigh:
                break
            s = sum(weights)
            r = rng.random() * s
            acc = 0.0
            ksel = 0
            for k, w in enumerate(weights):
                acc += w
                if r <= acc:
                    ksel = k
                    break
            y, x = neigh[ksel]
            steps += 1
            if trace and i < 8:
                path.append((y, x))
        if trace and i < 8:
            traces.append(path)

    samples = np.array(samples) if samples else np.array([])
    mfpt = float(samples.mean()) if samples.size > 0 else float('inf')
    v_eff_base = float(W / mfpt) if samples.size > 0 else 0.0
    v_eff = v_eff_base / (tau_scale ** 2)  # tortuosity scaling
    hit_ratio = len(samples) / float(walkers)
    return dict(mfpt=mfpt, v_eff=v_eff, hit_ratio=hit_ratio,
                samples=samples, traces=traces)

# -----------------------------
# Field assembly (G-map)
# -----------------------------
def build_Gfield_from_hmap(grid: np.ndarray,
                           hmap_nm: np.ndarray,
                           I_M: float,
                           slit_model_kwargs: dict = None,
                           tpore_model_kwargs: dict = None) -> np.ndarray:
    """
    Build local conductance map G(y,x) given:
      - grid (open/blocked)
      - nm-scale map: slit cells have h=H_SLIT_NM; through-pores carry dp at those coords
      - electrolyte concentration I (M) -> lambda_D
    The kwargs allow you to tweak (a,b,gamma, etc.) of S_slit / S_through.
    """
    if slit_model_kwargs is None:
        slit_model_kwargs = dict()
    if tpore_model_kwargs is None:
        tpore_model_kwargs = dict()

    lam = debye_length_nm(I_M)
    Gfield = np.zeros_like(hmap_nm, dtype=float)

    for y in range(H):
        for x in range(W):
            if grid[y, x] == OPEN:
                if hmap_nm[y, x] <= H_SLIT_NM + 1e-9:
                    Gfield[y, x] = S_slit(H_SLIT_NM, lam, **slit_model_kwargs)
                else:
                    dp = hmap_nm[y, x]  # store dp in hmap for through-pores
                    Gfield[y, x] = S_through(dp, lam, T_SHEET_NM, **tpore_model_kwargs)
    return Gfield

# -----------------------------
# Convenience: one material sweep
# -----------------------------
def run_material_sweep(name: str,
                       tau: float,
                       dp_mean: float,
                       dp_jit: float,
                       cross_rate: float,
                       meander_amp: int,
                       neck_every: int,
                       macro_defects: bool,
                       conc_list,
                       walkers: int = 60,
                       max_steps: int = 6000,
                       forward_bias: float = FORWARD_BIAS,
                       slit_model_kwargs: dict = None,
                       tpore_model_kwargs: dict = None,
                       with_traces_for_best: bool = False):
    """
    Build lattice once for a material, sweep over concentrations, return DataFrame and best-point info.
    """
    grid, Gbase, hmap = build_material_lattice(tau, dp_mean, dp_jit, cross_rate,
                                               meander_amp, neck_every, macro_defects)
    rows = []
    for I in conc_list:
        Gfield = build_Gfield_from_hmap(grid, hmap, I,
                                        slit_model_kwargs=slit_model_kwargs,
                                        tpore_model_kwargs=tpore_model_kwargs)
        res = simulate_random_walk(grid.copy(), Gfield.copy(),
                                   walkers=walkers, max_steps=max_steps,
                                   forward_bias=forward_bias, tau_scale=tau,
                                   trace=False)
        rows.append(dict(material=name, tau=tau, dp_mean=dp_mean,
                         I_M=I, lambdaD_nm=debye_length_nm(I),
                         v_eff=res["v_eff"], mfpt=res["mfpt"], hit=res["hit_ratio"]))

    df = pd.DataFrame(rows).sort_values("I_M")
    best_idx = int(np.argmax(df["v_eff"].values))
    best_I   = float(df.iloc[best_idx]["I_M"])

    best = dict(I=best_I, grid=grid, hmap=hmap, tau=tau,
                slit_model_kwargs=slit_model_kwargs or {},
                tpore_model_kwargs=tpore_model_kwargs or {})

    if with_traces_for_best:
        Gfield_best = build_Gfield_from_hmap(grid, hmap, best_I,
                                             slit_model_kwargs=slit_model_kwargs,
                                             tpore_model_kwargs=tpore_model_kwargs)
        res_viz = simulate_random_walk(grid.copy(), Gfield_best.copy(),
                                       walkers=max(80, walkers),
                                       max_steps=max_steps,
                                       forward_bias=forward_bias,
                                       tau_scale=tau,
                                       trace=True)
        best["viz"] = dict(Gfield=Gfield_best, **res_viz)
    return df, best

# -----------------------------
# Plotting helpers
# -----------------------------
def plot_combined_curves(df_all: pd.DataFrame, title: str):
    plt.figure(figsize=(7, 3.4))
    for name in df_all["material"].unique():
        sub = df_all[df_all["material"] == name].sort_values("I_M")
        plt.plot(sub["I_M"], sub["v_eff"], marker="o", label=name)
    plt.xscale("log")
    plt.xlabel("Electrolyte concentration, I (M)")
    plt.ylabel("v_eff (arb. units, τ-scaled)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_gmap_and_paths(Gfield: np.ndarray, traces, title: str):
    plt.figure(figsize=(6.6, 3.0))
    plt.imshow(Gfield, origin="lower", interpolation="nearest")
    for path in traces:
        ys = [p[0] for p in path]
        xs = [p[1] for p in path]
        plt.plot(xs, ys, linewidth=1.0)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()

def plot_mfpt_hist(samples: np.ndarray, title: str):
    plt.figure(figsize=(5.4, 3.0))
    plt.hist(samples, bins=18)
    plt.xlabel("First-passage steps")
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    plt.show()

# -----------------------------
# Example main: revised assumptions (large pores beneficial; GO has macro defects)
# -----------------------------
if __name__ == "__main__":
    np.random.seed(RNG_SEED)
    random.seed(RNG_SEED)

    concs = [10.0 ** k for k in range(-5, 1)]  # 1e-5 to 1 M
    # Model weights:
    slit_kwargs   = dict(a=0.65, b=0.35)          # keep some surface conduction
    tpore_kwargs  = dict(a=0.70, b=0.30, gamma=0.0) # bulk-dominant; no big-pore penalty

    # Material parameter sets (YOU CAN EDIT HERE)
    mats = [
        # (name, tau, dp_mean, dp_jit, cross_rate, meander_amp, neck_every, macro_defects)
        ("3HGO", 1.0,  5.0, 0.8, 0.26, 1, 14, False),  # best aligned, many optimal (5 nm) pores
        ("5HGO", 1.5, 10.0, 1.5, 0.20, 2, 12, False),  # large pores, slightly less aligned
        ("1HGO", 3.5,  1.5, 0.4, 0.12, 3, 10, False),
        ("GO",   5.5,  0.6, 0.2, 0.06, 4,  9, True),   # macro defects ON
    ]

    # Run sweep
    all_dfs = []
    best_map = {}
    for (name, tau, dp_mean, dp_jit, cross_rate, meander_amp, neck_every, macro_defects) in mats:
        df, best = run_material_sweep(
            name=name, tau=tau,
            dp_mean=dp_mean, dp_jit=dp_jit,
            cross_rate=cross_rate, meander_amp=meander_amp, neck_every=neck_every,
            macro_defects=macro_defects,
            conc_list=concs, walkers=60, max_steps=6000, forward_bias=FORWARD_BIAS,
            slit_model_kwargs=slit_kwargs, tpore_model_kwargs=tpore_kwargs,
            with_traces_for_best=True
        )
        print(f"[{name}] best I = {best['I']:.0e} M, v_eff_max = {df['v_eff'].max():.4f}")
        all_dfs.append(df)
        best_map[name] = best

    df_all = pd.concat(all_dfs, ignore_index=True)
    print("\n=== Head of combined results ===")
    print(df_all.head())

    # Plot combined curves
    plot_combined_curves(df_all, "Effective transport vs concentration — revised (10 nm beneficial, GO defects)")

    # Show 3HGO and 5HGO visuals at their best points
    for focus in ["3HGO", "5HGO"]:
        viz = best_map[focus]["viz"]
        I_best = best_map[focus]["I"]
        plot_gmap_and_paths(viz["Gfield"], viz["traces"], f"{focus} — G-map + paths @ I={I_best:.0e} M")
        plot_mfpt_hist(viz["samples"], f"{focus} — MFPT @ I={I_best:.0e} M")
