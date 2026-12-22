"""Season-level orchestration pipeline for the Swap Point project.

For every target season the pipeline

1. fits the outcome model (and the Gate-A baseline) on the training seasons,
2. fits the swap policy on (sub-sampled) training decision points,
3. values every decision point of the season by simulation,
4. bootstrap-refits the model for screened points (``gain >= 0.02``), and
5. writes per-season and combined artefacts atomically.

Runs are resume-safe: each season directory records a sha256 hash of the
relevant config fields plus the source of the core modules in ``meta.json``.
A ``DONE`` marker is only honoured when that hash still matches; on a
mismatch the run raises ``RuntimeError`` (refusing to resume).

Public entry point: :func:`run`.
"""

from __future__ import annotations

import ctypes
import hashlib
import inspect
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# Force single-threaded BLAS before numpy/pandas are imported.  Spawn-based
# pool workers re-import this module, so this also pins their BLAS threads;
# the pool initializer below enforces it unconditionally inside workers too.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype

import swappoint
import swappoint.simulate as _simulate  # noqa: F401  (hashed for resume safety, never called)
from swappoint import baseline, bootstrap, model, policy, points

__all__ = ['run', 'make_seed']


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_GAIN_SCREEN: float = 0.02         # bootstrap refits points with gain >= this
_MIN_FREE_BYTES: int = 1024 ** 3   # require >= 1 GiB free RAM before pool start
_MAX_WORKERS: int = 3              # hard cap on parallel season workers

GAINS_COLUMNS: list[str] = [
    'match_id', 'season', 'over', 'p_swap', 'p_keep', 'p_never',
    'gain', 'gain_never', 'se', 'p5',
]
GATE_A_COLUMNS: list[str] = ['match_id', 'season', 'over', 'p_model', 'p_base', 'won']

_CFG_DEFAULTS: dict[str, Any] = {
    'n_sims': 20000,
    'boot': 100,
    'boot_sims': 4000,
    'n_pilot': 200,
    'max_items': 1000,
    'seed': 20261222,
    'dataset': 'real',
    'variant': 'full',
    'seasons': None,
    'skip_gate_a': False,
    'jobs': 1,
    'quick': False,
    'slow_remove_match_eff': False,
    'forward_chaining': False,
}

_INT_CFG_KEYS: tuple[str, ...] = ('n_sims', 'boot', 'boot_sims', 'n_pilot',
                                  'max_items', 'seed', 'jobs')
_BOOL_CFG_KEYS: tuple[str, ...] = ('skip_gate_a', 'quick', 'slow_remove_match_eff',
                                   'forward_chaining')

# Config fields folded into the resume hash.  Execution-only knobs such as
# ``jobs`` and the output directory are deliberately excluded.
_HASH_KEYS: tuple[str, ...] = (
    'n_sims', 'boot', 'boot_sims', 'n_pilot', 'max_items', 'seed', 'dataset',
    'variant', 'seasons', 'skip_gate_a', 'slow_remove_match_eff',
    'forward_chaining', 'quick',
)
_HASHED_MODULES: tuple[str, ...] = ('pipeline', 'model', 'policy', 'simulate', 'points')


# ---------------------------------------------------------------------------
# Deterministic seeding
# ---------------------------------------------------------------------------

def _seed_component(value: Any) -> int:
    """Fold *value* into a single non-negative int for ``SeedSequence``."""
    if isinstance(value, str):
        return zlib.crc32(value.encode('utf-8')) & 0xFFFFFFFF
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer)):
        return int(value) & 0xFFFFFFFF
    return zlib.crc32(str(value).encode('utf-8')) & 0xFFFFFFFF


def make_seed(seed: Any, dataset: Any, season: Any, match: Any, over: Any,
              refit: Any, purpose: Any) -> tuple[int, ...]:
    """Return deterministic ``np.random.SeedSequence`` entropy.

    String components are folded with ``zlib.crc32(str(v).encode('utf-8')) &
    0xFFFFFFFF`` and integer components with ``int(v) & 0xFFFFFFFF``, so the
    result is always a tuple of non-negative ints and identical inputs yield
    identical seeds in every process and on every platform.
    """
    return (
        _seed_component(seed),
        _seed_component(dataset),
        _seed_component(season),
        _seed_component(match),
        _seed_component(over),
        _seed_component(refit),
        _seed_component(purpose),
    )


# ---------------------------------------------------------------------------
# Config + code hash (resume safety)
# ---------------------------------------------------------------------------

def _module_source(module_name: str) -> str:
    """Best-effort source text of ``swappoint.<module_name>``."""
    if module_name == 'pipeline':
        module: Any = sys.modules.get(__name__)
    else:
        module = getattr(swappoint, module_name, None)
    if module is None:
        return ''
    try:
        return inspect.getsource(module)
    except (OSError, TypeError):
        pass
    source_file = getattr(module, '__file__', None)
    if source_file and os.path.isfile(source_file):
        try:
            with open(source_file, 'r', encoding='utf-8') as fh:
                return fh.read()
        except OSError:
            return ''
    return ''


def _cfg_code_hash(cfg: dict[str, Any]) -> str:
    """sha256 over the relevant cfg fields plus the core module sources."""
    digest = hashlib.sha256()
    payload = {key: cfg.get(key) for key in _HASH_KEYS}
    digest.update(json.dumps(payload, sort_keys=True, default=str).encode('utf-8'))
    for name in _HASHED_MODULES:
        digest.update(b'\x00--')
        digest.update(name.encode('utf-8'))
        digest.update(b'--\x00')
        digest.update(_module_source(name).encode('utf-8'))
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Atomic file writes
# ---------------------------------------------------------------------------

def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write *data* to *path* atomically: tmp file in the same dir + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'.{path.name}.tmp-{os.getpid()}'
    try:
        with open(tmp, 'wb') as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:  # pragma: no cover - best-effort cleanup
                pass


def _atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    _atomic_write_bytes(path, frame.to_csv(index=False).encode('utf-8'))


def _atomic_write_json(path: Path, obj: Any) -> None:
    text = json.dumps(obj, indent=2, sort_keys=True, default=str) + '\n'
    _atomic_write_bytes(path, text.encode('utf-8'))


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode('utf-8'))


# ---------------------------------------------------------------------------
# Memory probes (stdlib only: ctypes on Windows, /proc on Linux)
# ---------------------------------------------------------------------------

def _free_mem_bytes() -> int | None:
    """Best-effort available physical memory in bytes (``None`` if unknown)."""
    if sys.platform.startswith('win'):
        try:
            kernel32 = ctypes.windll.kernel32

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ('dwLength', ctypes.c_ulong),
                    ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong),
                    ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong),
                    ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullAvailPhys)
        except Exception:  # pragma: no cover - platform guard
            return None
        return None
    try:
        with open('/proc/meminfo', 'r', encoding='ascii') as fh:
            for line in fh:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024
    except Exception:  # pragma: no cover - platform guard
        return None
    return None


def _enough_free_memory() -> bool:
    """True when at least 1 GiB is free (unknown platforms proceed anyway)."""
    free = _free_mem_bytes()
    return True if free is None else free >= _MIN_FREE_BYTES


def _peak_rss_mb() -> float:
    """Peak resident set size of this process in MiB (NaN if unknown)."""
    if sys.platform.startswith('linux'):
        try:
            with open('/proc/self/status', 'r', encoding='ascii') as fh:
                for line in fh:
                    if line.startswith('VmHWM:'):
                        return float(line.split()[1]) / 1024.0
        except Exception:  # pragma: no cover
            pass
    if sys.platform.startswith('win'):
        try:

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ('cb', ctypes.c_ulong),
                    ('PageFaultCount', ctypes.c_ulong),
                    ('PeakWorkingSetSize', ctypes.c_size_t),
                    ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t),
                    ('PeakPagefileUsage', ctypes.c_size_t),
                ]

            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
        except Exception:  # pragma: no cover
            pass
    try:
        import resource

        ru_maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == 'darwin':  # bytes on macOS, KiB on other Unix
            return ru_maxrss / (1024.0 * 1024.0)
        return ru_maxrss / 1024.0
    except Exception:  # pragma: no cover
        return float('nan')


# ---------------------------------------------------------------------------
# Config resolution and small helpers
# ---------------------------------------------------------------------------

def _resolve_cfg(df: pd.DataFrame, cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Fill defaults, coerce types and resolve the season lists."""
    resolved: dict[str, Any] = dict(_CFG_DEFAULTS)
    if cfg:
        resolved.update({key: value for key, value in cfg.items() if key in _CFG_DEFAULTS})
    for key in _INT_CFG_KEYS:
        resolved[key] = int(resolved[key])
    for key in _BOOL_CFG_KEYS:
        resolved[key] = bool(resolved[key])
    resolved['dataset'] = str(resolved['dataset'])
    resolved['variant'] = str(resolved['variant'])

    # Training universe: every season present in df.  cfg['seasons'] selects
    # the target (evaluation) seasons only.
    all_seasons = sorted({int(s) for s in pd.unique(df['season'])})
    if resolved['seasons'] is None:
        resolved['seasons'] = list(all_seasons)
    else:
        resolved['seasons'] = sorted({int(s) for s in resolved['seasons']})
    resolved['all_seasons'] = all_seasons
    return resolved


def _batter_column(df: pd.DataFrame) -> str:
    """Delivery-level batter-name column used by the slow-effect filter."""
    for candidate in ('batter', 'striker'):
        if candidate in df.columns:
            return candidate
    raise ValueError(
        "slow_remove_match_eff=True requires a batter-name column "
        "('batter' or 'striker') in df"
    )


def _match_won_map(df: pd.DataFrame, season: int) -> dict[str, float]:
    """Match outcome from the last delivery: win=1.0, tie=0.5, loss=0.0."""
    sub = df[df['season'] == season]
    sort_cols = [col for col in ('over', 'ball') if col in sub.columns]
    won: dict[str, float] = {}
    for match_id, grp in sub.groupby('match_id', sort=False):
        ordered = grp.sort_values(sort_cols, kind='stable') if sort_cols else grp
        final = ordered.iloc[-1]
        rem = float(final['runs_needed']) - float(final['runs_total'])
        won[str(match_id)] = 1.0 if rem <= 0 else (0.5 if rem == 1 else 0.0)
    return won


def _normalise_outputs(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Reindex to *columns* and enforce stable dtypes for CSV writing."""
    out = frame.reindex(columns=columns).copy()
    out['match_id'] = out['match_id'].astype(str)
    for col in columns:
        if col == 'match_id':
            continue
        if len(out):
            numeric = pd.to_numeric(out[col], errors='coerce')
        else:
            numeric = pd.Series(dtype=float, index=out.index)
        out[col] = numeric.astype('Int64') if col in ('season', 'over') else numeric.astype(float)
    return out


# ---------------------------------------------------------------------------
# Per-season artefacts
# ---------------------------------------------------------------------------

def _finish_season(season_dir: Path, gains: pd.DataFrame, gate: pd.DataFrame | None,
                   cfg: dict[str, Any], code_hash: str, season: int,
                   steps: dict[str, float]) -> None:
    """Atomically write gains.csv, gate_a.csv, meta.json and DONE."""
    started = time.perf_counter()
    _atomic_write_csv(season_dir / 'gains.csv', gains)
    if not cfg['skip_gate_a']:
        gate_out = gate if gate is not None else pd.DataFrame(columns=GATE_A_COLUMNS)
        _atomic_write_csv(season_dir / 'gate_a.csv', gate_out)
    meta = {
        'hash': code_hash,
        'dataset': cfg['dataset'],
        'season': int(season),
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'cfg': {key: cfg.get(key) for key in _HASH_KEYS},
    }
    _atomic_write_json(season_dir / 'meta.json', meta)
    _atomic_write_text(season_dir / 'DONE', code_hash + '\n')
    steps['write_outputs'] = steps.get('write_outputs', 0.0) + (time.perf_counter() - started)


def _run_season(df: pd.DataFrame, squads: pd.DataFrame, cfg: dict[str, Any],
                code_hash: str, all_seasons: list[int], season: int) -> dict[str, Any]:
    """Compute (or resume) every artefact for one target season."""
    season_started = time.perf_counter()
    steps: dict[str, float] = {}
    dataset = cfg['dataset']
    skip_gate_a = bool(cfg['skip_gate_a'])
    season_dir = Path(cfg['out_dir']) / dataset / str(season)
    season_dir.mkdir(parents=True, exist_ok=True)

    # ---- resume: honour DONE only when the config+code hash still matches ---
    if (season_dir / 'DONE').exists():
        load_started = time.perf_counter()
        meta_path = season_dir / 'meta.json'
        if not meta_path.exists():
            raise RuntimeError(
                f'season {season}: DONE marker exists but meta.json is missing; '
                'refusing to resume from an unverifiable state'
            )
        try:
            with open(meta_path, 'r', encoding='utf-8') as fh:
                meta = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f'season {season}: DONE marker exists but meta.json is unreadable: {exc}'
            ) from exc
        found_hash = meta.get('hash') if isinstance(meta, dict) else None
        if found_hash != code_hash:
            raise RuntimeError(
                f'season {season}: refusing to resume with mismatched config+code '
                f'hash (found {found_hash!r}, expected {code_hash!r})'
            )
        try:
            gains = pd.read_csv(season_dir / 'gains.csv',
                                dtype={'match_id': str}, keep_default_na=False)
        except OSError as exc:
            raise RuntimeError(
                f'season {season}: run marked DONE but gains.csv is unreadable: {exc}'
            ) from exc
        gate: pd.DataFrame | None = None
        if not skip_gate_a:
            try:
                gate = pd.read_csv(season_dir / 'gate_a.csv',
                                   dtype={'match_id': str}, keep_default_na=False)
            except OSError as exc:
                raise RuntimeError(
                    f'season {season}: run marked DONE but gate_a.csv is unreadable: {exc}'
                ) from exc
        gains = gains.reindex(columns=GAINS_COLUMNS)
        steps['resume_load'] = time.perf_counter() - load_started
        n_points = int(len(gains))
        n_screened = int(pd.to_numeric(gains['p5'], errors='coerce').notna().sum()) if n_points else 0
        return {
            'season': int(season),
            'gains': gains,
            'gate_a': None if gate is None else gate.reindex(columns=GATE_A_COLUMNS),
            'resumed': True,
            'n_points': n_points,
            'n_screened': n_screened,
            'step_times': steps,
            'peak_rss_mb': _peak_rss_mb(),
            'runtime_sec': time.perf_counter() - season_started,
        }

    # ---- training seasons ----------------------------------------------------
    if cfg['forward_chaining']:
        train_seasons = [s for s in all_seasons if s < season]
    else:
        train_seasons = [s for s in all_seasons if s != season]

    if not train_seasons:
        # Nothing to train on (e.g. earliest season under forward chaining):
        # skip the season cleanly with empty outputs.
        gains = pd.DataFrame(columns=GAINS_COLUMNS)
        gate = None if skip_gate_a else pd.DataFrame(columns=GATE_A_COLUMNS)
        _finish_season(season_dir, gains, gate, cfg, code_hash, season, steps)
        return {
            'season': int(season), 'gains': gains, 'gate_a': gate, 'resumed': False,
            'n_points': 0, 'n_screened': 0, 'step_times': steps,
            'peak_rss_mb': _peak_rss_mb(),
            'runtime_sec': time.perf_counter() - season_started,
        }

    # ---- models ----------------------------------------------------------------
    started = time.perf_counter()
    m = model.fit(df, train_seasons, variant=cfg['variant'])
    steps['fit_model'] = steps.get('fit_model', 0.0) + (time.perf_counter() - started)

    base_model = None
    if not skip_gate_a:
        started = time.perf_counter()
        base_model = baseline.fit(df, train_seasons)
        steps['fit_baseline'] = steps.get('fit_baseline', 0.0) + (time.perf_counter() - started)

    # ---- decision points ---------------------------------------------------------
    started = time.perf_counter()
    pts_s = points.decision_points(df[df['season'] == season])
    train_pts = points.decision_points(df[df['season'].isin(train_seasons)])
    steps['decision_points'] = steps.get('decision_points', 0.0) + (time.perf_counter() - started)

    if pts_s is None or len(pts_s) == 0:
        gains = pd.DataFrame(columns=GAINS_COLUMNS)
        gate = None if skip_gate_a else pd.DataFrame(columns=GATE_A_COLUMNS)
        _finish_season(season_dir, gains, gate, cfg, code_hash, season, steps)
        return {
            'season': int(season), 'gains': gains, 'gate_a': gate, 'resumed': False,
            'n_points': 0, 'n_screened': 0, 'step_times': steps,
            'peak_rss_mb': _peak_rss_mb(),
            'runtime_sec': time.perf_counter() - season_started,
        }

    # ---- policy fit on (deterministically sub-sampled) training points -----------
    if cfg['max_items'] and len(train_pts) > int(cfg['max_items']):
        rng = np.random.default_rng(
            make_seed(cfg['seed'], dataset, season, '', 0, 0, 'policy_sub'))
        keep = np.sort(rng.choice(len(train_pts), size=int(cfg['max_items']), replace=False))
        train_pts = train_pts.iloc[keep]

    started = time.perf_counter()
    train_items = [
        points.context(df, squads, m, row, train_seasons)
        for _, row in train_pts.iterrows()
    ]
    steps['policy_context'] = steps.get('policy_context', 0.0) + (time.perf_counter() - started)

    started = time.perf_counter()
    pol = policy.fit_policy(
        m, train_items,
        seed=make_seed(cfg['seed'], dataset, season, '', 0, 0, 'policy'),
        n_pilot=int(cfg['n_pilot']),
        max_items=int(cfg['max_items']),
    )
    steps['fit_policy'] = steps.get('fit_policy', 0.0) + (time.perf_counter() - started)

    won_map = _match_won_map(df, season)
    batter_col = _batter_column(df) if cfg['slow_remove_match_eff'] else None

    rows: list[dict[str, Any]] = []
    gate_rows: list[dict[str, Any]] = []
    screened: list[dict[str, Any]] = []

    for _, row in pts_s.iterrows():
        ctx, pt = points.context(df, squads, m, row, train_seasons)
        pre_df = df[(df['match_id'] == pt['match_id']) & (df['over'] < pt['over'])]
        if batter_col is not None:
            # Drop the slow batter's deliveries before re-estimating the match
            # effect so the slow player cannot deflate his own match mean.
            slow_name = ctx['players'][pt['striker'] if pt['slow_slot'] == 0 else pt['non_striker']]
            pre_eff = pre_df[pre_df[batter_col] != slow_name]
            ctx['match_mean'], ctx['match_sd'] = m.match_effect(pre_eff)
        else:
            pre_eff = pre_df

        started = time.perf_counter()
        val = policy.values(
            m, pol, ctx, pt, int(cfg['n_sims']),
            seed=make_seed(cfg['seed'], dataset, season,
                           pt['match_id'], pt['over'], 0, 'main'),
        )
        steps['main_values'] = steps.get('main_values', 0.0) + (time.perf_counter() - started)

        row_out = {
            'match_id': str(pt['match_id']),
            'season': int(pt['season']),
            'over': int(pt['over']),
            'p_swap': float(val['p_swap']),
            'p_keep': float(val['p_keep']),
            'p_never': float(val['p_never']),
            'gain': float(val['gain']),
            'gain_never': float(val['gain_never']),
            'se': float(val['se']),
            'p5': np.nan,
        }
        rows.append(row_out)

        if not skip_gate_a:
            p_base = float(baseline.predict(
                base_model,
                int(pt['runs_needed']), int(pt['balls_left']), int(pt['wkts']),
            )[0])
            gate_rows.append({
                'match_id': str(pt['match_id']),
                'season': int(pt['season']),
                'over': int(pt['over']),
                'p_model': float(val['p_never']),
                'p_base': p_base,
                'won': float(won_map[str(pt['match_id'])]),
            })

        if row_out['gain'] >= _GAIN_SCREEN:
            screened.append({
                'pt': pt,
                'row': row_out,
                'players': ctx['players'],
                'order': ctx['order'],
                'replacement': ctx['replacement'],
                'pre_df': pre_eff,  # kept only for screened points (memory)
                'gains': [],
            })

    # ---- bootstrap refits (screened points only) ---------------------------------
    boot = int(cfg['boot'])
    if screened and boot > 0:
        started = time.perf_counter()
        train_match_ids = sorted(
            df.loc[df['season'].isin(train_seasons), 'match_id']
            .astype(str).unique().tolist()
        )
        for b in range(boot):
            weights = bootstrap.weights(
                train_match_ids, b,
                seed=int(make_seed(cfg['seed'], dataset, season, '', 0, b, 'boot_w')[0]),
            )
            m_b = model.fit(df, train_seasons, match_weights=weights,
                            variant=cfg['variant'], warm=m)
            for item in screened:
                # Reuse everything from the main fit; refresh only the two
                # quantities the refit actually changes.
                ctx_b: dict[str, Any] = {
                    'players': item['players'],
                    'order': item['order'],
                    'replacement': item['replacement'],
                    'batter_eff': np.asarray(m_b.batter_effect(item['players']), dtype=float),
                }
                ctx_b['match_mean'], ctx_b['match_sd'] = m_b.match_effect(item['pre_df'])
                pt_b = item['pt']
                val_b = policy.values(
                    m_b, pol, ctx_b, pt_b, int(cfg['boot_sims']),
                    seed=make_seed(cfg['seed'], dataset, season,
                                   pt_b['match_id'], pt_b['over'], b + 1, 'boot_val'),
                )
                item['gains'].append(float(val_b['gain']))
        for item in screened:
            item['row']['p5'] = bootstrap.p5(item['gains'])
        steps['bootstrap'] = steps.get('bootstrap', 0.0) + (time.perf_counter() - started)

    # ---- write season artefacts ----------------------------------------------------
    gains = pd.DataFrame(rows, columns=GAINS_COLUMNS)
    gate = pd.DataFrame(gate_rows, columns=GATE_A_COLUMNS) if not skip_gate_a else None
    _finish_season(season_dir, gains, gate, cfg, code_hash, season, steps)

    return {
        'season': int(season),
        'gains': gains,
        'gate_a': gate,
        'resumed': False,
        'n_points': int(len(gains)),
        'n_screened': int(len(screened)),
        'step_times': steps,
        'peak_rss_mb': _peak_rss_mb(),
        'runtime_sec': time.perf_counter() - season_started,
    }


# ---------------------------------------------------------------------------
# Parallel-season worker plumbing
# ---------------------------------------------------------------------------

_WORKER_CTX: dict[str, Any] = {}


def _season_worker_init(df: pd.DataFrame, squads: pd.DataFrame,
                        cfg: dict[str, Any], code_hash: str) -> None:
    """Pool initializer: pin BLAS threads and stage the shared payloads."""
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    _WORKER_CTX['df'] = df
    _WORKER_CTX['squads'] = squads
    _WORKER_CTX['cfg'] = cfg
    _WORKER_CTX['code_hash'] = code_hash


def _season_task(season: int) -> dict[str, Any]:
    """Run one season inside a pool worker using the staged payloads."""
    ctx = _WORKER_CTX
    return _run_season(ctx['df'], ctx['squads'], ctx['cfg'], ctx['code_hash'],
                       ctx['cfg']['all_seasons'], season)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run(df: pd.DataFrame, squads: pd.DataFrame, cfg: dict[str, Any] | None = None,
        out_dir: str | Path = '.') -> dict[str, Any]:
    """Run the full Swap Point pipeline over the target seasons.

    Parameters
    ----------
    df:
        Delivery-level dataset; ``match_id`` is coerced to ``str`` and
        ``season`` to plain integers.
    squads:
        Squad table; ``match_id`` is coerced to ``str``.
    cfg:
        Optional overrides of the configuration keys (defaults shown):
        ``n_sims=20000``, ``boot=100``, ``boot_sims=4000``, ``n_pilot=200``,
        ``max_items=1000``, ``seed=20261222``, ``dataset='real'``,
        ``variant='full'``, ``seasons=None`` (every season in ``df``),
        ``skip_gate_a=False``, ``jobs=1``, ``quick=False``,
        ``slow_remove_match_eff=False`` and ``forward_chaining=False``.
        Training always uses the seasons present in ``df`` (all-but-``S``, or
        strictly-before-``S`` under ``forward_chaining``).
    out_dir:
        Output directory.  Per-season artefacts are written to
        ``<out_dir>/<dataset>/<season>/`` (``gains.csv``, ``gate_a.csv``,
        ``meta.json``, ``DONE``) and combined artefacts to
        ``<out_dir>/gains.csv`` and ``<out_dir>/gate_a.csv``.  Completed
        seasons are resumed only when the recorded config+code hash still
        matches; a mismatch raises ``RuntimeError``.

    Returns
    -------
    dict
        ``gains_path``, ``gate_a_path`` (``None`` when ``skip_gate_a``),
        ``n_points``, ``n_screened``, ``seasons``, ``runtime_sec``,
        ``peak_rss_mb`` and ``step_times``.
    """
    run_started = time.perf_counter()
    for name, frame in (('df', df), ('squads', squads)):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f'{name} must be a pandas DataFrame')
        if 'match_id' not in frame.columns:
            raise KeyError(f"{name} is missing the required 'match_id' column")
    if 'season' not in df.columns:
        raise KeyError("df is missing the required 'season' column")

    resolved = _resolve_cfg(df, cfg)

    # Ids are strings everywhere; seasons are plain ints.
    df = df.copy()
    squads = squads.copy()
    df['match_id'] = df['match_id'].astype(str)
    squads['match_id'] = squads['match_id'].astype(str)
    if not is_integer_dtype(df['season']):
        df['season'] = pd.to_numeric(df['season']).astype('int64')

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    resolved['out_dir'] = str(out_path)

    code_hash = _cfg_code_hash(resolved)
    target_seasons: list[int] = list(resolved['seasons'])
    all_seasons: list[int] = list(resolved['all_seasons'])

    # ---- season execution (memory-aware parallel or sequential) --------------
    results: list[dict[str, Any]] = []
    use_pool = (int(resolved['jobs']) > 1
                and len(target_seasons) > 1
                and _enough_free_memory())
    if use_pool:
        # Pin BLAS threads before workers are created (forked children inherit
        # the environment) and again inside each worker via the initializer.
        os.environ['OMP_NUM_THREADS'] = '1'
        os.environ['OPENBLAS_NUM_THREADS'] = '1'
        with ProcessPoolExecutor(
                max_workers=min(int(resolved['jobs']), _MAX_WORKERS),
                initializer=_season_worker_init,
                initargs=(df, squads, resolved, code_hash)) as pool:
            results = list(pool.map(_season_task, target_seasons))
    else:
        for season in target_seasons:
            results.append(_run_season(df, squads, resolved, code_hash,
                                       all_seasons, season))

    # ---- combine season outputs ------------------------------------------------
    combine_started = time.perf_counter()
    gains_frames = [res['gains'] for res in results]
    combined_gains = (pd.concat(gains_frames, ignore_index=True)
                      if gains_frames else pd.DataFrame(columns=GAINS_COLUMNS))
    combined_gains = _normalise_outputs(combined_gains, GAINS_COLUMNS)
    gains_path = out_path / 'gains.csv'
    _atomic_write_csv(gains_path, combined_gains)

    gate_path: Path | None = None
    if not resolved['skip_gate_a']:
        gate_frames = [res['gate_a'] for res in results if res['gate_a'] is not None]
        combined_gate = (pd.concat(gate_frames, ignore_index=True)
                         if gate_frames else pd.DataFrame(columns=GATE_A_COLUMNS))
        combined_gate = _normalise_outputs(combined_gate, GATE_A_COLUMNS)
        gate_path = out_path / 'gate_a.csv'
        _atomic_write_csv(gate_path, combined_gate)

    if resolved['quick']:
        stamp = (
            'NOT A GATE RESULT\n'
            'Produced with quick=True: smoke-test output only, not for '
            'gating decisions.\n'
            f'created_utc: {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}\n'
            f'config+code hash: {code_hash}\n'
        )
        _atomic_write_text(out_path / 'STAMP.txt', stamp)

    step_times: dict[str, float] = {}
    for res in results:
        for key, value in (res.get('step_times') or {}).items():
            step_times[key] = step_times.get(key, 0.0) + float(value)
    step_times['combine'] = time.perf_counter() - combine_started

    peaks = [_peak_rss_mb()]
    peaks.extend(float(res['peak_rss_mb']) for res in results
                 if res.get('peak_rss_mb') is not None)
    finite = [p for p in peaks if p == p]
    peak_rss_mb = max(finite) if finite else float('nan')

    return {
        'gains_path': str(gains_path),
        'gate_a_path': str(gate_path) if gate_path is not None else None,
        'n_points': int(sum(int(res.get('n_points', 0) or 0) for res in results)),
        'n_screened': int(sum(int(res.get('n_screened', 0) or 0) for res in results)),
        'seasons': [int(s) for s in target_seasons],
        'runtime_sec': time.perf_counter() - run_started,
        'peak_rss_mb': peak_rss_mb,
        'step_times': step_times,
    }
