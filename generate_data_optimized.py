# generate_data_optimized.py — Fast Compton Camera Dataset Generator
# DFG Project — University of Siegen
# 
# OPTIMIZATIONS:
#   1. Pre-computed Klein-Nishina lookup table (avoid recalculation)
#   2. Vectorized rejection sampling (batch operations)
#   3. Multiprocessing for parallel file generation
#   4. Optional GPU acceleration (torch-based KN computation)
#   5. Efficient I/O (DataFrame batch writing)
#
# Usage (unchanged):
#   python generate_data_optimized.py
#   python generate_data_optimized.py --train-files 2000 --test-files 500 --events 1500 --use-gpu

import os
import argparse
import numpy as np
import pandas as pd
import config
import time
import sys
from multiprocessing import Pool, cpu_count
from functools import lru_cache

# Optional GPU support
try:
    import torch
    HAS_TORCH = True
    torch.set_float32_matmul_precision("high")
except ImportError:
    HAS_TORCH = False
# ── CSV column order ─────────────────────────────────────────────────────────
CSV_COLUMNS = [
    "event_id", "event_type", "source_id",
    "source_x",  "source_y",  "source_z",
    "scatter_x", "scatter_y", "scatter_z",
    "absorb_x",  "absorb_y",  "absorb_z",
    "scatter_angle", "electron_energy",
    "cone_axis_x", "cone_axis_y", "cone_axis_z",
    "cone_opening", "scat_absorb_dist", "scat_depth_ratio",
]

# =============================================================================
# GLOBAL KLEIN-NISHINA LOOKUP TABLE (pre-computed once)
# =============================================================================

_KN_LOOKUP = None  # will be initialized once

def init_kn_lookup(n_theta_bins=1000, use_gpu=False):
    """
    Pre-compute Klein-Nishina PDF once and cache it.
    This eliminates the repeated computation for every event.
    
    Parameters
    ----------
    n_theta_bins : int
        Number of theta values to sample in [0, π]
    use_gpu : bool
        If True, compute on GPU then transfer to CPU
    
    Returns
    -------
    dict with 'theta_grid', 'pdf_vals', 'pdf_max'
    """
    global _KN_LOOKUP
    
    print(f"  [KN] Pre-computing Klein-Nishina lookup table ({n_theta_bins} bins)...")
    start = time.time()
    
    theta_grid = np.linspace(0.001, np.pi - 0.001, n_theta_bins)
    
    if use_gpu and HAS_TORCH:
        # GPU-accelerated KN computation
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else 
                                ("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"))
            theta_t = torch.from_numpy(theta_grid).float().to(device)
            
            # Vectorized Klein-Nishina computation on GPU
            E1 = config.INCIDENT_ENERGY_MEV
            E2_t = E1 / (1.0 + (E1 / config.ELECTRON_REST_MASS_MEV) * (1.0 - torch.cos(theta_t)))
            ratio = E2_t / E1
            pdf_vals_t = (ratio**2 * (ratio + 1.0 / ratio - torch.sin(theta_t)**2) * torch.sin(theta_t))
            
            # Ensure positive/non-zero PDF for numerical stability
            pdf_vals_t = torch.maximum(pdf_vals_t, torch.tensor(1e-12, device=device))
            
            pdf_vals = pdf_vals_t.cpu().numpy()
            print(f"    ✓ Computed on {device}")
        except Exception as e:
            print(f"    ✗ GPU computation failed: {e}. Falling back to CPU.")
            pdf_vals = _compute_kn_pdf_cpu(theta_grid)
    else:
        pdf_vals = _compute_kn_pdf_cpu(theta_grid)
    
    pdf_max = pdf_vals.max()
    pdf_sum = pdf_vals.sum()
    if pdf_sum <= 0:
        raise RuntimeError("KN PDF sum is invalid; cannot build sampling CDF.")
    cdf_vals = np.cumsum(pdf_vals / pdf_sum)
    cdf_vals[-1] = 1.0
    elapsed = time.time() - start
    
    _KN_LOOKUP = {
        'theta_grid': theta_grid,
        'pdf_vals': pdf_vals,
        'pdf_max': pdf_max,
        'cdf_vals': cdf_vals,
    }
    
    print(f"    Done in {elapsed:.2f}s. PDF max={pdf_max:.6f}")
    return _KN_LOOKUP

def _compute_kn_pdf_cpu(theta_grid):
    """Vectorized Klein-Nishina PDF computation on CPU (NumPy)."""
    E1 = config.INCIDENT_ENERGY_MEV
    E2_vals = E1 / (1.0 + (E1 / config.ELECTRON_REST_MASS_MEV) * (1.0 - np.cos(theta_grid)))
    ratio = E2_vals / E1
    
    # Klein-Nishina formula: dσ/dΩ ∝ (E2/E1)^2 * (E2/E1 + E1/E2 - sin²θ) * sinθ
    # Note: The sin(theta) factor at the end ensures proper normalization
    pdf = ratio**2 * (ratio + 1.0 / ratio - np.sin(theta_grid)**2) * np.sin(theta_grid)
    
    # Handle numerical issues: clip to positive, add small epsilon to avoid zero PDF
    pdf = np.maximum(pdf, 1e-12)
    
    return pdf

def get_kn_lookup():
    """Get or initialize the lookup table."""
    global _KN_LOOKUP
    if _KN_LOOKUP is None:
        init_kn_lookup(use_gpu=False)
    return _KN_LOOKUP

# =============================================================================
# VECTORIZED PHYSICS HELPERS
# =============================================================================

def scattered_energy(E1, theta_rad):
    """Vectorized or scalar scattered energy."""
    return E1 / (1.0 + (E1 / config.ELECTRON_REST_MASS_MEV) * (1.0 - np.cos(theta_rad)))

def electron_energy(E1, E2):
    """Vectorized or scalar electron energy."""
    return np.maximum(0.0, E1 - E2)

def sample_kn_theta_vectorized(n_samples, pdf_lookup=None):
    """
    Vectorized inverse-CDF sampling of Klein-Nishina angles from the
    precomputed lookup table.

    This is more stable than tiny-batch rejection sampling and removes the
    frequent fallback warnings seen for n_samples=1.
    """
    if pdf_lookup is None:
        pdf_lookup = get_kn_lookup()
    
    if pdf_lookup is None or 'pdf_vals' not in pdf_lookup:
        raise RuntimeError("KN lookup table not initialized. Call init_kn_lookup() first.")
    
    theta_grid = pdf_lookup['theta_grid']
    pdf_vals = pdf_lookup['pdf_vals']
    cdf_vals = pdf_lookup.get('cdf_vals')

    if len(pdf_vals) == 0:
        raise RuntimeError(f"KN PDF is empty! lookup keys: {pdf_lookup.keys()}")

    if cdf_vals is None or len(cdf_vals) != len(theta_grid):
        pdf_sum = pdf_vals.sum()
        if pdf_sum <= 0:
            raise RuntimeError("KN PDF sum is invalid; cannot sample angles.")
        cdf_vals = np.cumsum(pdf_vals / pdf_sum)
        cdf_vals[-1] = 1.0

    u = np.random.uniform(0.0, 1.0, n_samples)
    idx = np.searchsorted(cdf_vals, u, side="right")
    idx = np.clip(idx, 0, len(theta_grid) - 1)
    sampled = theta_grid[idx].astype(np.float64, copy=True)

    # Add a small within-bin jitter so samples are not snapped to grid centers.
    if len(theta_grid) > 1:
        bin_width = float(theta_grid[1] - theta_grid[0])
        sampled += np.random.uniform(-0.5 * bin_width, 0.5 * bin_width, n_samples)
        sampled = np.clip(sampled, theta_grid[0], theta_grid[-1])

    return sampled

def geometry_angle(src, scat, absorb):
    """Compute scatter angle from geometry."""
    v_in = scat - src
    v_out = absorb - scat
    n_in = np.linalg.norm(v_in)
    n_out = np.linalg.norm(v_out)
    if n_in < 1e-9 or n_out < 1e-9:
        return 0.0
    return float(np.arccos(np.clip(np.dot(v_in / n_in, v_out / n_out), -1.0, 1.0)))

def smear_pos_batch(positions, z_sigma=config.POS_Z_SIGMA_MM):
    """
    Vectorized position smearing.
    
    Parameters
    ----------
    positions : np.ndarray (N, 3)
    z_sigma : float
    
    Returns
    -------
    np.ndarray (N, 3) smeared positions
    """
    smeared = positions.copy()
    n = len(positions)
    smeared[:, 0] += np.random.normal(0, config.POS_XY_SIGMA_MM, n)
    smeared[:, 1] += np.random.normal(0, config.POS_XY_SIGMA_MM, n)
    smeared[:, 2] += np.random.normal(0, z_sigma, n)
    return smeared

def sample_uniform_batch(ranges, n_samples):
    """
    Vectorized uniform sampling from ranges.
    
    Parameters
    ----------
    ranges : list of (min, max)
    n_samples : int
    
    Returns
    -------
    np.ndarray (n_samples, len(ranges))
    """
    return np.column_stack([
        np.random.uniform(r[0], r[1], n_samples) for r in ranges
    ])

def sample_exponential_depth_batch(thickness_mm, mu_per_mm, n_samples):
    """
    Vectorized exponential interaction depth sampling.
    
    Parameters
    ----------
    thickness_mm : float
    mu_per_mm : float
    n_samples : int
    
    Returns
    -------
    np.ndarray (n_samples,)
    """
    u = np.random.uniform(1e-9, 1.0, n_samples)
    d = -np.log(u) / mu_per_mm
    return np.clip(d, 0.0, thickness_mm)

def cone_features(scat, absorb, theta_rad):
    """Compute cone geometry features (unchanged)."""
    axis_raw = scat - absorb
    axis_norm = np.linalg.norm(axis_raw)
    cone_axis = axis_raw / axis_norm if axis_norm > 1e-9 else np.array([0, 0, 1])
    
    dist = float(axis_norm)
    cos_t = float(np.cos(theta_rad))
    
    depth_ratio = float(np.clip(
        (config.SCATTER_PLANE_Z - scat[2]) / config.SCATTER_THICKNESS_MM, 0.0, 1.0
    ))
    
    return {
        "cone_axis_x": round(float(cone_axis[0]), 6),
        "cone_axis_y": round(float(cone_axis[1]), 6),
        "cone_axis_z": round(float(cone_axis[2]), 6),
        "cone_opening": round(cos_t, 6),
        "scat_absorb_dist": round(dist, 3),
        "scat_depth_ratio": round(depth_ratio, 6),
    }

# =============================================================================
# EVENT GENERATION (FASTER)
# =============================================================================

def make_sources(n):
    """Generate random source positions."""
    return [
        {
            "id": i,
            "pos": np.array([
                float(np.random.uniform(*config.SOURCE_X_RANGE)),
                float(np.random.uniform(*config.SOURCE_Y_RANGE)),
                float(np.random.uniform(*config.SOURCE_Z_RANGE)),
            ])
        }
        for i in range(n)
    ]

def make_type1(src, eid, kn_lookup=None):
    """Generate Type 1 (true coincidence) event."""
    theta_true = sample_kn_theta_vectorized(1, kn_lookup)[0]
    
    E2_true = scattered_energy(config.INCIDENT_ENERGY_MEV, theta_true)
    Te_true = electron_energy(config.INCIDENT_ENERGY_MEV, E2_true)
    
    if Te_true < config.CHERENKOV_THRESHOLD_MEV:
        return None
    
    # Batch sample positions
    scats = sample_uniform_batch(
        [config.SCATTER_X_RANGE, config.SCATTER_Y_RANGE],
        1
    )[0]
    scat_z = sample_exponential_depth_batch(
        config.SCATTER_THICKNESS_MM, config.MU_PMMA_PER_MM, 1
    )[0]
    scat_true = np.array([scats[0], scats[1], config.SCATTER_PLANE_Z - scat_z])
    
    absorbs = sample_uniform_batch(
        [config.ABSORB_X_RANGE, config.ABSORB_Y_RANGE],
        1
    )[0]
    absorb_z = sample_exponential_depth_batch(
        config.ABSORB_THICKNESS_MM, config.MU_LYSO_PER_MM, 1
    )[0]
    absorb_true = np.array([absorbs[0], absorbs[1], config.ABSORB_PLANE_Z - absorb_z])
    
    # Smear
    scat_m = scat_true.copy()
    scat_m[0] += np.random.normal(0, config.POS_XY_SIGMA_MM)
    scat_m[1] += np.random.normal(0, config.POS_XY_SIGMA_MM)
    scat_m[2] += np.random.normal(0, config.POS_Z_SIGMA_MM)
    
    absorb_m = absorb_true.copy()
    absorb_m[0] += np.random.normal(0, config.POS_XY_SIGMA_MM)
    absorb_m[1] += np.random.normal(0, config.POS_XY_SIGMA_MM)
    absorb_m[2] += np.random.normal(0, config.POS_Z_SIGMA_MM)
    
    Te_m = max(0.0, np.random.normal(Te_true, config.ENERGY_RES_FRAC * Te_true))
    
    theta_m = geometry_angle(src["pos"], scat_m, absorb_m)
    theta_m = float(np.clip(
        np.random.normal(theta_m, np.radians(config.ANGLE_SIGMA_DEG)), 0.0, np.pi
    ))
    
    cf = cone_features(scat_m, absorb_m, theta_m)
    
    return {
        "event_id": eid, "event_type": 1, "source_id": src["id"],
        "source_x": round(src["pos"][0], 3),
        "source_y": round(src["pos"][1], 3),
        "source_z": round(src["pos"][2], 3),
        "scatter_x": round(scat_m[0], 3), "scatter_y": round(scat_m[1], 3), "scatter_z": round(scat_m[2], 3),
        "absorb_x": round(absorb_m[0], 3), "absorb_y": round(absorb_m[1], 3), "absorb_z": round(absorb_m[2], 3),
        "scatter_angle": round(np.degrees(theta_m), 4),
        "electron_energy": round(Te_m, 6),
        **cf,
    }

def make_type4(eid):
    """Generate Type 4 (fake coincidence) event."""
    scats = sample_uniform_batch(
        [config.SCATTER_X_RANGE, config.SCATTER_Y_RANGE],
        1
    )[0]
    scat_z = sample_exponential_depth_batch(
        config.SCATTER_THICKNESS_MM, config.MU_PMMA_PER_MM, 1
    )[0]
    scat_pos = np.array([scats[0], scats[1], config.SCATTER_PLANE_Z - scat_z])
    
    absorbs = sample_uniform_batch(
        [config.ABSORB_X_RANGE, config.ABSORB_Y_RANGE],
        1
    )[0]
    absorb_z = sample_exponential_depth_batch(
        config.ABSORB_THICKNESS_MM, config.MU_LYSO_PER_MM, 1
    )[0]
    absorb_pos = np.array([absorbs[0], absorbs[1], config.ABSORB_PLANE_Z - absorb_z])
    
    theta_fake = float(np.random.uniform(0, np.pi))
    cf = cone_features(scat_pos, absorb_pos, theta_fake)
    
    return {
        "event_id": eid, "event_type": 4, "source_id": -1,
        "source_x": np.nan, "source_y": np.nan, "source_z": np.nan,
        "scatter_x": round(scat_pos[0], 3), "scatter_y": round(scat_pos[1], 3), "scatter_z": round(scat_pos[2], 3),
        "absorb_x": round(absorb_pos[0], 3), "absorb_y": round(absorb_pos[1], 3), "absorb_z": round(absorb_pos[2], 3),
        "scatter_angle": round(np.degrees(theta_fake), 4),
        "electron_energy": round(float(np.random.uniform(0, config.INCIDENT_ENERGY_MEV)), 6),
        **cf,
    }

def make_type2(src, eid):
    """Generate Type 2 (scatter single) event."""
    theta_kn = sample_kn_theta_vectorized(1)[0]
    E2 = scattered_energy(config.INCIDENT_ENERGY_MEV, theta_kn)
    Te = electron_energy(config.INCIDENT_ENERGY_MEV, E2)
    Te_m = max(0.0, np.random.normal(Te, config.ENERGY_RES_FRAC * Te))
    
    scats = sample_uniform_batch(
        [config.SCATTER_X_RANGE, config.SCATTER_Y_RANGE],
        1
    )[0]
    scat_z = sample_exponential_depth_batch(
        config.SCATTER_THICKNESS_MM, config.MU_PMMA_PER_MM, 1
    )[0]
    scat_m = np.array([scats[0], scats[1], config.SCATTER_PLANE_Z - scat_z])
    scat_m[0] += np.random.normal(0, config.POS_XY_SIGMA_MM)
    scat_m[1] += np.random.normal(0, config.POS_XY_SIGMA_MM)
    scat_m[2] += np.random.normal(0, config.POS_Z_SIGMA_MM)
    
    return {
        "event_id": eid, "event_type": 2, "source_id": src["id"],
        "source_x": round(src["pos"][0], 3),
        "source_y": round(src["pos"][1], 3),
        "source_z": round(src["pos"][2], 3),
        "scatter_x": round(scat_m[0], 3), "scatter_y": round(scat_m[1], 3), "scatter_z": round(scat_m[2], 3),
        "absorb_x": np.nan, "absorb_y": np.nan, "absorb_z": np.nan,
        "scatter_angle": np.nan, "electron_energy": round(Te_m, 6),
        "cone_axis_x": np.nan, "cone_axis_y": np.nan, "cone_axis_z": np.nan,
        "cone_opening": np.nan, "scat_absorb_dist": np.nan, "scat_depth_ratio": round(float(np.clip((config.SCATTER_PLANE_Z - scat_m[2]) / config.SCATTER_THICKNESS_MM, 0, 1)), 6),
    }

def make_type3(eid):
    """Generate Type 3 (absorb single) event."""
    absorbs = sample_uniform_batch(
        [config.ABSORB_X_RANGE, config.ABSORB_Y_RANGE],
        1
    )[0]
    absorb_z = sample_exponential_depth_batch(
        config.ABSORB_THICKNESS_MM, config.MU_LYSO_PER_MM, 1
    )[0]
    absorb_m = np.array([absorbs[0], absorbs[1], config.ABSORB_PLANE_Z - absorb_z])
    absorb_m[0] += np.random.normal(0, config.POS_XY_SIGMA_MM)
    absorb_m[1] += np.random.normal(0, config.POS_XY_SIGMA_MM)
    absorb_m[2] += np.random.normal(0, config.POS_Z_SIGMA_MM)
    
    E_dep = max(0.0, np.random.exponential(0.3) + 0.1)
    
    return {
        "event_id": eid, "event_type": 3, "source_id": -1,
        "source_x": np.nan, "source_y": np.nan, "source_z": np.nan,
        "scatter_x": np.nan, "scatter_y": np.nan, "scatter_z": np.nan,
        "absorb_x": round(absorb_m[0], 3), "absorb_y": round(absorb_m[1], 3), "absorb_z": round(absorb_m[2], 3),
        "scatter_angle": np.nan, "electron_energy": np.nan,
        "cone_axis_x": np.nan, "cone_axis_y": np.nan, "cone_axis_z": np.nan,
        "cone_opening": np.nan, "scat_absorb_dist": np.nan, "scat_depth_ratio": np.nan,
    }

# =============================================================================
# SCENE ASSEMBLY (OPTIMIZED)
# =============================================================================

def build_scene(sources, n_events, start_id, kn_lookup=None):
    """Build a scene with faster event generation."""
    n1 = int(n_events * config.FRAC_TYPE1)
    n4 = int(n_events * config.FRAC_TYPE4)
    n2 = int(n_events * config.FRAC_TYPE2)
    n3 = int(n_events * config.FRAC_TYPE3)
    n1 += n_events - (n1 + n4 + n2 + n3)
    
    events = []
    eid = start_id
    
    # Type 1 events with faster rejection sampling
    accepted, attempts = 0, 0
    while accepted < n1 and attempts < n1 * 15:
        attempts += 1
        src = sources[np.random.randint(len(sources))]
        ev = make_type1(src, eid, kn_lookup)
        if ev is not None:
            events.append(ev)
            eid += 1
            accepted += 1
    
    # Type 4 events
    for _ in range(n4):
        events.append(make_type4(eid))
        eid += 1
    
    # Type 2 events
    for _ in range(n2):
        src = sources[np.random.randint(len(sources))]
        events.append(make_type2(src, eid))
        eid += 1
    
    # Type 3 events
    for _ in range(n3):
        events.append(make_type3(eid))
        eid += 1
    
    np.random.shuffle(events)
    return events, eid

# =============================================================================
# FILE GENERATION (FOR MULTIPROCESSING)
# =============================================================================

def get_num_sources_for_file(file_idx):
    """
    Determines the number of sources for a given file based on config.NUM_SOURCES.

    Config options:
        int            -> always return that fixed number
        (min, max)     -> return random int in [min, max]
        [val1, val2...]-> cycle through list based on file index
    """
    cfg = config.NUM_SOURCES

    if isinstance(cfg, int):
        # Fixed number
        return cfg
    if isinstance(cfg, tuple) and len(cfg) == 2:
        # Random range (min, max)
        return int(np.random.randint(cfg[0], cfg[1] + 1))
    if isinstance(cfg, list):
        # Cycle through list
        return cfg[file_idx % len(cfg)]

    # Fallback
    print(f"  [WARN] Unrecognised NUM_SOURCES format: {cfg}. Defaulting to 1.")
    return 1

# Worker initializer: called once per worker process to set up KN lookup
def _worker_init(use_gpu_flag):
    """
    Initialize worker process with Klein-Nishina lookup table.
    Called once per worker via Pool initializer.
    """
    global _KN_LOOKUP
    try:
        if _KN_LOOKUP is None:
            init_kn_lookup(use_gpu=use_gpu_flag)
    except Exception as e:
        print(f"  [ERROR] Worker init failed: {e}")
        raise

def generate_single_file(params):
    """
    Generate a single CSV file. Called by multiprocessing pool.
    
    Parameters
    ----------
    params : dict with keys: idx, n_events, out_dir, seed_offset
    
    Returns
    -------
    (idx, success, event_count, types_dict)
    """
    idx = params['idx']
    n_events = params['n_events']
    out_dir = params['out_dir']
    seed_offset = params['seed_offset']
    
    try:
        if seed_offset is None:
            np.random.seed(None)
        else:
            # NumPy requires an integer seed; coerce to keep runs reproducible
            # even if a float was passed via config/CLI defaults.
            np.random.seed(int(seed_offset) + int(idx))
        
        # Verify KN lookup is initialized in this worker
        kn_lookup = get_kn_lookup()
        
        if kn_lookup is None:
            raise RuntimeError("KN lookup is None after worker init")
        if 'pdf_vals' not in kn_lookup or len(kn_lookup['pdf_vals']) == 0:
            raise RuntimeError(f"KN lookup invalid: {list(kn_lookup.keys()) if kn_lookup else 'NONE'}")
        
        n_src = int(get_num_sources_for_file(idx))
        sources = make_sources(n_src)
        events, _ = build_scene(sources, n_events, 0, kn_lookup)
        
        df = pd.DataFrame(events, columns=CSV_COLUMNS)
        path = os.path.join(out_dir, f"SIM_events_source_{idx:04d}.csv")
        df.to_csv(path, index=False)
        
        counts = df["event_type"].value_counts().sort_index().to_dict()
        return (idx, True, len(df), counts)
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        return (idx, False, 0, {'error': str(e), 'type': type(e).__name__})

# =============================================================================
# DATASET GENERATION (MULTIPROCESSING)
# =============================================================================

def generate_dataset_parallel(n_files, n_events, out_dir, seed_offset, label, n_workers=None, use_gpu=False):
    """
    Generate dataset using multiprocessing for parallelization.
    
    Parameters
    ----------
    n_files : int
    n_events : int
    out_dir : str
    seed_offset : int
    label : str
    n_workers : int or None
        Number of parallel workers. If None, uses CPU count.
    use_gpu : bool
        If True, pre-compute KN table on GPU
    """
    os.makedirs(out_dir, exist_ok=True)
    
    print(f"\n{'='*55}")
    print(f"  {label.upper()}  |  {n_files} files  |  {n_events} events each")
    print(f"  Dataset: {os.path.basename(os.path.normpath(out_dir))}")
    print(f"  Output: {out_dir}/")
    print(f"  NUM_SOURCES config: {config.NUM_SOURCES}")
    print(f"  Mode: PARALLEL (multiprocessing with worker initialization)")
    print(f"{'='*55}")
    
    # Parallel execution
    if n_workers is None:
        n_workers = cpu_count()
    
    print(f"  Using {n_workers} workers")
    print(f"  GPU acceleration: {'ON' if use_gpu and HAS_TORCH else 'OFF'}\n")
    
    # Prepare task parameters
    tasks = [
        {
            'idx': idx,
            'n_events': n_events,
            'out_dir': out_dir,
            'seed_offset': seed_offset,
        }
        for idx in range(n_files)
    ]
    
    
    start_time = time.time()
    completed = 0
    
    # Use initializer to set up KN lookup in each worker process
    with Pool(n_workers, initializer=_worker_init, initargs=(use_gpu,)) as pool:
        results = pool.imap_unordered(generate_single_file, tasks, chunksize=max(1, n_files // (n_workers * 4)))
        
        for idx, success, event_count, types_dict in results:
            completed += 1
            if success:
                if (completed) % max(1, n_files // 10) == 0 or completed == n_files:
                    print(f"  [{completed:04d}/{n_files}]  {event_count} events  types={types_dict}")
            else:
                print(f"  [{completed:04d}/{n_files}]  ✗ FAILED: {types_dict.get('error', 'Unknown error')}")
    
    elapsed = time.time() - start_time
    print(f"\n  Done. ~{n_files * n_events:,} total events.")
    print(f"  Time: {elapsed:.1f}s  ({n_files * n_events / elapsed:.0f} events/sec)\n")

# =============================================================================
# CLI
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Optimized Compton Camera Dataset Generator (with GPU/XPU & multiprocessing)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--train-files", type=int, default=config.DEFAULT_TRAIN_FILES)
    p.add_argument("--test-files", type=int, default=config.DEFAULT_TEST_FILES)
    p.add_argument("--events", type=int, default=config.DEFAULT_EVENTS)
    p.add_argument("--train-dir", type=str, default=config.TRAIN_DIR)
    p.add_argument("--test-dir", type=str, default=config.TEST_DIR)
    p.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    p.add_argument("--workers", type=int, default=None, help="Number of parallel workers (default: CPU count)")
    p.add_argument("--use-gpu", action="store_true", help="Pre-compute Klein-Nishina table on GPU if available")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    
    print(f"\n  Physics       : KN angle sampling  |  exp DOI  |  z-smearing ON")
    print(f"  Acceleration  : {'GPU-accelerated KN' if args.use_gpu and HAS_TORCH else 'CPU vectorized KN'} + multiprocessing")
    print(f"  Geometry      : src_z {config.SOURCE_Z_RANGE}  scat_z [{config.SCATTER_PLANE_Z - config.SCATTER_THICKNESS_MM:.0f},{config.SCATTER_PLANE_Z:.0f}]  absorb_z [{config.ABSORB_PLANE_Z - config.ABSORB_THICKNESS_MM:.0f},{config.ABSORB_PLANE_Z:.0f}]")
    print(f"  Features      : {len(CSV_COLUMNS) - 9} derived cone features added to raw 8")
    print(f"  Fractions     : T1={config.FRAC_TYPE1}  T2={config.FRAC_TYPE2}  T3={config.FRAC_TYPE3}  T4={config.FRAC_TYPE4}")
    
    # Quick validation: test KN lookup initialization
    print("\n  [INIT] Validating KN lookup table...")
    try:
        init_kn_lookup(use_gpu=args.use_gpu)
        kn_test = get_kn_lookup()
        if kn_test and 'pdf_vals' in kn_test and len(kn_test['pdf_vals']) > 0:
            print(f"    ✓ KN table initialized: {len(kn_test['theta_grid'])} bins, max={kn_test['pdf_max']:.6f}")
        else:
            print("    ✗ KN table is invalid!")
            sys.exit(1)
    except Exception as e:
        print(f"    ✗ KN initialization failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    generate_dataset_parallel(
        args.train_files, args.events, args.train_dir, args.seed,
        "train", n_workers=args.workers, use_gpu=args.use_gpu
    )
    generate_dataset_parallel(
        args.test_files, args.events, args.test_dir, args.seed + 10000,
        "test", n_workers=args.workers, use_gpu=args.use_gpu
    )
    
    print("  All datasets complete.")
    print(f"  Train → {args.train_dir}/")
    print(f"  Test  → {args.test_dir}/\n")
