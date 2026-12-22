"""Swap Point CLI: gate / null / sensitivity / report stages.

Fixed configuration, committed before the first real run [O8]:
n_sims=20000, boot=100, boot_sims=4000, n_pilot=2000, max_items=1000,
seed=20261222. Quick runs (seasons 2015+2024, 500 sims, 3 boots) are
stamped NOT A GATE RESULT and never share a directory with full outputs.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from swappoint import null as null_mod
from swappoint import pipeline as pipeline_mod
from swappoint.points import load_squads

DELIVERIES = Path("data/processed/deliveries.csv.gz")
RAW_DIR = "data/raw"
FULL_OUT = Path("data/out/gate_run")
QUICK_OUT = Path("data/out/quick")
REPORT_PATH = Path("data/out/report.md")
SCREEN = 0.02
NULL_REPS = 10
QUICK_REPS = 3

BASE_CFG = {
    "n_sims": 20000,
    "boot": 100,
    "boot_sims": 4000,
    "n_pilot": 2000,
    "max_items": 1000,
    "seed": 20261222,
    "dataset": "real",
    "variant": "full",
    "skip_gate_a": False,
    "forward_chaining": False,
    "slow_remove_match_eff": False,
}

QUICK_OVERRIDES = {
    "seasons": [2015, 2024],
    "n_sims": 500,
    "boot": 3,
    "boot_sims": 500,
    "n_pilot": 200,
    "max_items": 100,
}

# (name, kind, fixed cfg overrides, candidate 'variant'/'gen_variant' values tried in order)
SENSITIVITY_ITEMS = (
    ("slow_remove_match_eff", "pipeline", {"slow_remove_match_eff": True, "skip_gate_a": True}, (None,)),
    ("era_x_wickets", "pipeline", {"skip_gate_a": True}, ("era_x_wickets", "era_by_wickets", "era_wicket_interaction")),
    ("forward_chaining", "pipeline", {"forward_chaining": True, "skip_gate_a": True}, (None,)),
    ("next12", "pipeline", {"skip_gate_a": True}, ("next12", "next_12_balls", "next_twelve_balls")),
    ("no_start_no_batter_null", "null", {"gen_variant": "no_start_no_batter"}, (None,)),
)


def _utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _atomic_text(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _atomic_json(path, obj):
    _atomic_text(path, json.dumps(obj, indent=2, sort_keys=True, default=str))


def _load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def _read_csv(path):
    try:
        return pd.read_csv(path, dtype={"match_id": str}, keep_default_na=False)
    except Exception:
        return None


def _strip_gain_cols(frame):
    keep = [c for c in frame.columns if "gain" not in str(c).lower()]
    return frame[keep] if keep else frame


def code_hash():
    import swappoint

    root = Path(swappoint.__file__).parent
    h = hashlib.sha256()
    for p in sorted(root.glob("*.py")):
        h.update(p.name.encode("utf-8"))
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def clean_cfg(cfg):
    return {k: v for k, v in cfg.items() if k not in ("jobs", "out_dir")}


def run_hash(cfg):
    payload = {"cfg": clean_cfg(cfg), "code": code_hash()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def check_resume(out_dir, cfg, label):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = run_hash(cfg)
    rid = out_dir / "RUN_ID.json"
    if rid.exists():
        old = _load_json(rid) or {}
        if old.get("hash") != digest:
            sys.exit(
                f"[run] {label}: refusing to resume — config or code hash differs from {rid}; "
                "delete the run directory to start fresh."
            )
        print(f"[run] {label}: resuming run {digest[:12]}")
    else:
        _atomic_json(rid, {"hash": digest, "code_hash": code_hash(), "cfg": clean_cfg(cfg), "created_utc": _utcnow()})
        print(f"[run] {label}: new run {digest[:12]}")


def free_mem_gb():
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1e6
    except Exception:
        pass
    return None


def ensure_memory(jobs, min_gb=1.0, timeout_s=300.0):
    if jobs <= 1:
        return jobs
    t0 = time.perf_counter()
    while True:
        avail = free_mem_gb()
        if avail is None or avail >= min_gb:
            return jobs
        if time.perf_counter() - t0 > timeout_s:
            print(f"[run] free memory stayed below {min_gb} GB; falling back to --jobs 1")
            return 1
        print(f"[run] free memory {avail:.2f} GB < {min_gb} GB; waiting 10s")
        time.sleep(10.0)


def peak_mem_mb():
    try:
        import resource

        rss = max(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        )
        return round(rss / 1024.0, 1)
    except Exception:
        return float("nan")


def log_timing(base, stage, item, t0, quick):
    rec = {
        "stage": stage,
        "item": item,
        "utc": _utcnow(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "quick": bool(quick),
        "peak_rss_mb": peak_mem_mb(),
    }
    path = Path(base) / "timings.json"
    data = _load_json(path)
    if not isinstance(data, list):
        data = []
    data.append(rec)
    _atomic_json(path, data)


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items() if "gain" not in str(k).lower()}
    if isinstance(obj, (list, tuple)):
        vals = [jsonable(v) for v in obj]
        return vals if len(vals) <= 64 else f"<{len(vals)} items>"
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist() if obj.size <= 64 else f"<array shape={list(obj.shape)}>"
    if isinstance(obj, pd.DataFrame):
        return f"<DataFrame shape={obj.shape}>"
    if isinstance(obj, pd.Series):
        return f"<Series len={len(obj)}>"
    return str(obj)


def save_result(path, res):
    try:
        _atomic_json(path, jsonable(res))
    except Exception as exc:
        print(f"[run] warning: could not save result summary to {path}: {exc}")


def find_csv(base, name):
    base = Path(base)
    root = base / name
    if root.exists():
        return _read_csv(root)
    frames = []
    for p in sorted(base.rglob(name)):
        rel = p.relative_to(base).parts[:-1]
        if any(part in ("sensitivity", "null") for part in rel):
            continue
        frame = _read_csv(p)
        if frame is not None:
            frames.append(frame)
    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    keys = [c for c in ("match_id", "season", "over") if c in out.columns]
    if keys:
        out = out.drop_duplicates(subset=keys, keep="first")
    return out


def verdict_pairs(frame):
    for col in frame.columns:
        lc = str(col).lower()
        if "verdict" in lc or "pass" in lc or "decision" in lc:
            vals = frame[col].astype(str).str.strip().str.upper()
            if len(frame) and vals.isin(["PASS", "FAIL"]).all():
                if "season" in frame.columns:
                    keys = frame["season"].astype(str)
                else:
                    keys = pd.Series([str(i) for i in range(len(frame))])
                return list(zip(keys, vals)), str(col)
    return [], None


def overall_verdict(pairs):
    if not pairs:
        return None
    return "FAIL" if any(v == "FAIL" for _, v in pairs) else "PASS"


def _scan_verdict(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            lk = str(k).lower()
            tell = "gate" in lk or "verdict" in lk or "pass" in lk
            if tell and isinstance(v, str) and v.strip().upper() in ("PASS", "FAIL"):
                return v.strip().upper(), f"{path}{k}"
            if tell and isinstance(v, bool):
                return ("PASS" if v else "FAIL"), f"{path}{k}"
            hit = _scan_verdict(v, f"{path}{k}.")
            if hit:
                return hit
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:16]):
            hit = _scan_verdict(v, f"{path}{i}.")
            if hit:
                return hit
    return None


def gate_b_verdict(base):
    base = Path(base)
    res = _load_json(base / "null" / "null_result.json")
    if res:
        hit = _scan_verdict(res, "null_result.json:")
        if hit:
            return hit
    for p in sorted(base.rglob("*gate_b*")):
        if p.suffix == ".json":
            payload = _load_json(p)
            if payload:
                hit = _scan_verdict(payload, f"{p.name}:")
                if hit:
                    return hit
        elif p.suffix == ".csv":
            frame = _read_csv(p)
            if frame is not None:
                pairs, col = verdict_pairs(frame)
                if pairs:
                    return overall_verdict(pairs), f"{p.name}:{col}"
    return None, None


def md_table(frame, max_rows=200):
    if frame is None or len(frame) == 0:
        return "_no data_"
    show = frame.head(max_rows)
    lines = ["| " + " | ".join(str(c) for c in show.columns) + " |", "|" + "---|" * len(show.columns)]
    for _, row in show.iterrows():
        cells = []
        for v in row:
            try:
                cells.append("" if pd.isna(v) else str(v))
            except (TypeError, ValueError):
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    out = "\n".join(lines)
    if len(frame) > max_rows:
        out += f"\n_({len(frame)} rows, showing first {max_rows})_"
    return out


def screen_counts(res, base, quick):
    frame = find_csv(base, "gains.csv")
    total = int(len(frame)) if frame is not None else None
    kept = None
    if isinstance(res, dict):
        for k, v in res.items():
            lk = str(k).lower()
            if ("screen" in lk or "kept" in lk) and isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                kept = int(v)
                break
    if kept is None and quick and frame is not None and "gain" in frame.columns:
        g = pd.to_numeric(frame["gain"], errors="coerce")
        kept = int((g >= SCREEN).sum())
    return total, kept


def announce_gate_a(base):
    frame = find_csv(base, "gate_a.csv")
    if frame is None or frame.empty:
        print("[gate] gate_a.csv not found — gate A verdict unavailable")
        return
    pairs, col = verdict_pairs(_strip_gain_cols(frame))
    if not pairs:
        print(f"[gate] gate_a.csv written ({len(frame)} rows); no PASS/FAIL column detected — see report")
        return
    for key, v in pairs:
        print(f"[gate] GATE A [{col}] season {key}: {v}")
    print(f"[gate] GATE A overall: {overall_verdict(pairs)}")


def point_summary(frame):
    out = {"n_points": int(len(frame))}
    if len(frame) and "gain" in frame.columns and "gain_never" in frame.columns:
        g = pd.to_numeric(frame["gain"], errors="coerce")
        n = pd.to_numeric(frame["gain_never"], errors="coerce")
        out["n_gain_gt_never"] = int((g > n).sum())
        out["mean_gain"] = round(float(g.mean()), 5) if g.notna().any() else ""
        out["mean_gain_never"] = round(float(n.mean()), 5) if n.notna().any() else ""
    return out


def first_point_frame(frame):
    if not {"match_id", "over"} <= set(frame.columns):
        return None
    f = frame.copy()
    f["_over"] = pd.to_numeric(f["over"], errors="coerce")
    f = f.sort_values(["match_id", "_over"], kind="mergesort")
    first = f.groupby("match_id", sort=False).head(1)
    return first.drop(columns=["_over"])


def collect_sensitivity(base):
    base = Path(base)
    rows = []
    sbase = base / "sensitivity"
    if sbase.exists():
        for d in sorted(p for p in sbase.iterdir() if p.is_dir()):
            st = _load_json(d / "status.json") or {}
            row = {
                "item": d.name,
                "status": st.get("status", "?"),
                "config": st.get("config_used", ""),
                "elapsed_s": st.get("elapsed_s", ""),
            }
            if st.get("error"):
                row["error"] = str(st["error"])[:160]
            gains = find_csv(d, "gains.csv")
            if gains is not None:
                row.update(point_summary(gains))
            rows.append(row)
    gains = find_csv(base, "gains.csv")
    if gains is not None:
        rows.append({"item": "gain_vs_never", "status": "ok", "config": "main gains.csv, all points", **point_summary(gains)})
        fp = first_point_frame(gains)
        if fp is not None:
            rows.append({"item": "first_point_only", "status": "ok", "config": "main gains.csv, first decision point per match", **point_summary(fp)})
    return rows


def load_data():
    t0 = time.perf_counter()
    df = pd.read_csv(DELIVERIES, dtype={"match_id": str}, keep_default_na=False)
    squads = load_squads(RAW_DIR)
    print(f"[run] data loaded in {time.perf_counter() - t0:.1f}s (deliveries {df.shape}, squads {getattr(squads, 'shape', 'ok')})")
    return df, squads


def null_cfg_from(cfg, gen_variant=None):
    keys = ("dataset", "max_items", "n_pilot", "n_sims", "seasons", "seed", "variant")
    ncfg = {k: cfg[k] for k in keys if k in cfg}
    ncfg["skip_gate_a"] = True
    if gen_variant is not None:
        ncfg["gen_variant"] = gen_variant
    return ncfg


def stage_gate(df, squads, base, cfg, quick):
    check_resume(base, cfg, "gate")
    t0 = time.perf_counter()
    res = pipeline_mod.run(df, squads, cfg=cfg, out_dir=str(base))
    print(f"[gate] pipeline finished in {time.perf_counter() - t0:.1f}s (peak RSS {peak_mem_mb()} MB)")
    log_timing(base, "gate", "", t0, quick)
    save_result(Path(base) / "gate_result.json", res)
    total, kept = screen_counts(res, base, quick)
    if total is not None:
        print(f"[gate] points fitted: {total}; passing {SCREEN} screen: {kept if kept is not None else 'n/a'}")
    announce_gate_a(base)
    print(f"[gate] outputs under {base}")


def stage_null(df, squads, base, cfg, reps, quick):
    ndir = Path(base) / "null"
    ncfg = null_cfg_from(cfg)
    check_resume(ndir, ncfg, "null")
    t0 = time.perf_counter()
    res = null_mod.run(df, squads, cfg=ncfg, out_dir=str(ndir), reps=reps)
    print(f"[null] {reps} replica(s) finished in {time.perf_counter() - t0:.1f}s (peak RSS {peak_mem_mb()} MB)")
    log_timing(base, "null", "", t0, quick)
    save_result(ndir / "null_result.json", res)
    verdict, where = gate_b_verdict(base)
    if verdict:
        print(f"[null] GATE B [{where}]: {verdict}")
    else:
        print("[null] gate B verdict not detected in null outputs — see report")


def stage_sensitivity(df, squads, base, cfg, reps, quick):
    sbase = Path(base) / "sensitivity"
    for name, kind, overrides, candidates in SENSITIVITY_ITEMS:
        out = sbase / name
        status = _load_json(out / "status.json")
        if isinstance(status, dict) and status.get("status") == "ok":
            print(f"[sens] {name}: already complete, skipping")
            continue
        last_error = "no attempt made"
        succeeded = False
        for cand in candidates:
            if kind == "pipeline":
                icfg = dict(cfg)
                icfg.update(overrides)
                icfg["out_dir"] = str(out)
                if cand is not None:
                    icfg["variant"] = cand
                label = cand if cand is not None else "default"
            else:
                icfg = null_cfg_from(cfg, gen_variant=overrides.get("gen_variant"))
                label = icfg.get("gen_variant", "default")
            rid = out / "RUN_ID.json"
            if rid.exists() and (_load_json(rid) or {}).get("hash") != run_hash(icfg):
                rid.unlink()
                (out / "status.json").unlink(missing_ok=True)
            check_resume(out, icfg, f"sens/{name}")
            t0 = time.perf_counter()
            try:
                if kind == "pipeline":
                    res = pipeline_mod.run(df, squads, cfg=icfg, out_dir=str(out))
                    save_result(out / "run_result.json", res)
                else:
                    res = null_mod.run(df, squads, cfg=icfg, out_dir=str(out), reps=reps)
                    save_result(out / "null_result.json", res)
                _atomic_json(out / "status.json", {"status": "ok", "item": name, "kind": kind, "config_used": label, "elapsed_s": round(time.perf_counter() - t0, 1), "utc": _utcnow()})
                log_timing(base, "sensitivity", name, t0, quick)
                print(f"[sens] {name}: ok in {time.perf_counter() - t0:.1f}s")
                succeeded = True
                break
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                print(f"[sens] {name} [{label}] failed: {last_error}")
        if not succeeded:
            _atomic_json(out / "status.json", {"status": "failed", "item": name, "error": last_error, "utc": _utcnow()})
    print("[sens] sensitivity stage complete (reported only; never changes a verdict)")


def stage_report(base, quick):
    base = Path(base)
    rid = _load_json(base / "RUN_ID.json") or {}
    cfg = {**BASE_CFG, **(rid.get("cfg") or {})}
    lines = [
        "# Swap Point gate report",
        "",
        f"Generated: {_utcnow()}",
        f"Run directory: `{base}`",
        f"Seed: {cfg.get('seed')} — per-point seeds via `pipeline.make_seed(seed, dataset, season, match, over, refit, purpose)`",
        f"Run hash: `{rid.get('hash', 'n/a')}`",
        f"Deliveries: `{DELIVERIES}` (dtype match_id=str, keep_default_na=False); squads: `points.load_squads('{RAW_DIR}')`",
    ]
    if quick:
        lines += ["", "**NOT A GATE RESULT** — quick smoke run (seasons 2015 & 2024, 500 sims, 3 boots)."]
    lines += ["", "## Configuration"]
    lines += [f"- {k}: {v}" for k, v in sorted(cfg.items())]

    timings = _load_json(base / "timings.json")
    lines += ["", "## Runtime"]
    lines.append(md_table(pd.DataFrame(timings)) if isinstance(timings, list) and timings else "_no timings recorded_")

    gate_a = find_csv(base, "gate_a.csv")
    gate_a_verdict = None
    lines += ["", "## Gate A"]
    if gate_a is None or gate_a.empty:
        lines.append("_gate_a.csv not found_")
    else:
        ga = _strip_gain_cols(gate_a)
        pairs, col = verdict_pairs(ga)
        lines.append(md_table(ga))
        gate_a_verdict = overall_verdict(pairs)
        if pairs:
            lines += ["", f"Verdict column `{col}` — overall: **{gate_a_verdict}**"]

    lines += ["", "## Gate B (null-world replicas)"]
    null_res = _load_json(base / "null" / "null_result.json")
    if null_res:
        lines += ["Null result summary (gain-named keys stripped):", "```json",
                  json.dumps(null_res, indent=2, sort_keys=True, default=str)[:4000], "```"]
    for p in sorted(base.rglob("*gate_b*.csv"))[:3]:
        frame = _read_csv(p)
        if frame is not None and len(frame):
            lines += [f"From `{p.relative_to(base)}`:", md_table(_strip_gain_cols(frame))]
    gate_b, where = gate_b_verdict(base)
    lines.append(f"Gate B verdict: **{gate_b or 'NOT AVAILABLE'}**" + (f" (from `{where}`)" if where else ""))

    next12 = [p for p in sorted(base.rglob("*next12*")) + sorted(base.rglob("*next_12*"))
              if p.is_file() and p.suffix in (".csv", ".json")][:3]
    if next12:
        lines += ["", "### Next-12-balls diagnostic (predicted vs observed)"]
        for p in next12:
            if p.suffix == ".csv":
                frame = _read_csv(p)
                if frame is not None and len(frame):
                    lines.append(md_table(frame.head(50)))
            else:
                payload = _load_json(p)
                if payload:
                    lines += ["```json", json.dumps(jsonable(payload), indent=2, sort_keys=True, default=str)[:2000], "```"]

    lines += ["", "## Sensitivity (reported only; never changes a verdict)"]
    rows = collect_sensitivity(base)
    lines.append(md_table(pd.DataFrame(rows)) if rows else "_no sensitivity outputs_")

    lines += [
        "",
        "## Verdicts",
        f"- GATE A: **{gate_a_verdict or 'NOT AVAILABLE'}**",
        f"- GATE B: **{gate_b or 'NOT AVAILABLE'}**",
        "",
        "A FAIL stops work for the owner. Sensitivity numbers never change a verdict.",
    ]
    out_path = base / "report.md" if quick else REPORT_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_text(out_path, "\n".join(lines) + "\n")
    print(f"[report] written {out_path}")
    print(f"[report] GATE A: {gate_a_verdict or 'NOT AVAILABLE'}; GATE B: {gate_b or 'NOT AVAILABLE'}")


def build_cfg(args):
    base = QUICK_OUT if args.quick else FULL_OUT
    cfg = dict(BASE_CFG)
    cfg.update({"out_dir": str(base), "jobs": int(args.jobs), "quick": bool(args.quick), "seasons": None})
    reps = NULL_REPS
    if args.quick:
        cfg.update(QUICK_OVERRIDES)
        reps = QUICK_REPS
    return base, cfg, reps


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m swappoint.run", description="Swap Point gate orchestration; fixed cfg; never prints gain values.")
    ap.add_argument("--stage", required=True, choices=["gate", "null", "sensitivity", "report"])
    ap.add_argument("--quick", action="store_true", help="smoke run: seasons 2015+2024, 500 sims, 3 boots; outputs stamped NOT A GATE RESULT")
    ap.add_argument("--jobs", type=int, default=1, choices=(1, 2), help="worker processes (default 1, 2 allowed)")
    args = ap.parse_args(argv)

    base, cfg, reps = build_cfg(args)
    base.mkdir(parents=True, exist_ok=True)
    if args.quick:
        _atomic_text(base / "NOT_A_GATE_RESULT.txt",
                     "NOT A GATE RESULT\nQuick smoke run: seasons 2015+2024, n_sims=500, boot=3, boot_sims=500, "
                     "n_pilot=200, max_items=100.\n")
    if args.stage != "report":
        cfg["jobs"] = ensure_memory(cfg["jobs"])
    print(f"[run] stage={args.stage} quick={args.quick} base={base} jobs={cfg['jobs']} reps={reps}")
    if args.quick:
        print("[run] *** NOT A GATE RESULT (quick smoke run) ***")
    print("[run] fixed cfg: " + ", ".join(f"{k}={v}" for k, v in sorted(clean_cfg(cfg).items())))

    t_start = time.perf_counter()
    if args.stage == "gate":
        df, squads = load_data()
        stage_gate(df, squads, base, cfg, args.quick)
    elif args.stage == "null":
        df, squads = load_data()
        stage_null(df, squads, base, cfg, reps, args.quick)
    elif args.stage == "sensitivity":
        df, squads = load_data()
        stage_sensitivity(df, squads, base, cfg, reps, args.quick)
    else:
        stage_report(base, args.quick)

    print(f"[run] stage {args.stage} total {time.perf_counter() - t_start:.1f}s, peak RSS {peak_mem_mb()} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
