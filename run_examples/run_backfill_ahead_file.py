#!/usr/bin/env python
"""
Clear astrometry.ahead_file in the existing science configs.

The key held a path outside the source tree that no code read. Astrometry.run_scamp now passes a set value to
SCAMP as -AHEADER_GLOBAL, so a config that still carries the old path would be solved with that file.

Configs come from process_status, the scheduler table and the ToO request directories; a path under /home is left
alone. Only the value of the key changes: the yml is edited as text, not loaded through SciProcConfiguration, whose
write stamps info.runtime_version and info.last_update_datetime. A file is rewritten only when its parsed content
then differs from the original in astrometry.ahead_file alone; its mode and times are kept, its owner becomes the
user who runs this. A config written within --min-age minutes, or one that changes during the edit, is left for a
later run. Idempotent.

A checkout whose ref/sciproc_base.yml still holds a value puts it back into every config it loads
(fill_missing_from_yaml fills a null key). --since reads only the configs written after a given time; this script
keeps the mtime of what it rewrites, so those are the configs something else has written since.

Usage:
    python run_backfill_ahead_file.py --dry-run --limit 200
    python run_backfill_ahead_file.py --limit 20                     # a real first slice
    python run_backfill_ahead_file.py                                # the rest
    python run_backfill_ahead_file.py --since "2026-12-11 22:17"     # only configs written after the first run
"""

from __future__ import annotations

import argparse
import copy
import glob
import os
import re
import sqlite3
import stat
import sys
import time
from collections import Counter
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

MAX_WORKERS = 8  # writes over NFS
DEFAULT_WORKERS = 8
DEFAULT_MIN_AGE = 120  # minutes
DEFAULT_LOG = "/var/log/pipeline/backfill_ahead_file.log"
AHEAD_VALUE = re.compile(r"^  ahead_file:[^\n]*(?:\n {3,}\S[^\n]*)*", re.M)  # the key line and a value wrapped below it
ROUTINE = ("cleared", "would_clear", "already", "older")

_log_fh = None


def _log(msg: str) -> None:
    print(msg, flush=True)
    if _log_fh is not None:
        _log_fh.write(msg + "\n")
        _log_fh.flush()


def _select_configs(limit: int | None) -> list[str]:
    from pipeline.const import CONFIG_TYPE_MULTI_EPOCH, CONFIG_TYPE_SCIENCE
    from pipeline.const.environ import SCHEDULER_DB_PATH, TOO_DB_PATH
    from pipeline.services.database.process_status import ProcessStatus

    sql = (
        "SELECT DISTINCT config_file FROM process_status "
        "WHERE config_type = %s AND config_file IS NOT NULL AND config_file != ''"
    )
    recorded = [row[0] for row in ProcessStatus().execute_query(sql, (CONFIG_TYPE_SCIENCE,))]

    con = sqlite3.connect(f"file:{SCHEDULER_DB_PATH}?mode=ro", uri=True)
    sql = "SELECT DISTINCT config FROM scheduler WHERE config_type IN (?, ?) AND config IS NOT NULL"
    recorded += [row[0] for row in con.execute(sql, (CONFIG_TYPE_SCIENCE, CONFIG_TYPE_MULTI_EPOCH))]
    con.close()

    # a record can hold two paths joined by a space, and an object name can hold a space
    paths = {path for record in recorded for path in re.split(r" (?=/)", record)}

    con = sqlite3.connect(f"file:{TOO_DB_PATH}?mode=ro", uri=True)
    for (base_path,) in con.execute("SELECT DISTINCT base_path FROM too_requests WHERE base_path IS NOT NULL"):
        paths.update(glob.glob(os.path.join(base_path, "*", "*.yml")))
    con.close()

    paths = sorted(paths)
    return paths[:limit] if limit is not None else paths


def _clear(args: tuple[str, bool, float, float]) -> tuple[str, str, str]:
    """(config, outcome, old value or error)"""
    config_file, dry_run, min_age, since = args
    tmp = f"{config_file}.ahead_backfill.{os.getpid()}.part"
    try:
        if config_file.startswith("/home/"):
            return config_file, "outside", ""
        try:
            before_stat = os.stat(config_file)
        except FileNotFoundError:
            return config_file, "missing", ""
        if before_stat.st_mtime < since:
            return config_file, "older", ""
        if time.time() - before_stat.st_mtime < min_age * 60:
            return config_file, "recent", ""
        with open(config_file, "rb") as f:
            raw = f.read()
        if not raw:
            return config_file, "empty", ""
        text = raw.decode()
        before = yaml.load(text, Loader=yaml.FullLoader)
        if not isinstance(before, dict) or "ahead_file" not in (before.get("astrometry") or {}):
            return config_file, "no_key", ""
        old = before["astrometry"]["ahead_file"]
        if old is None:
            return config_file, "already", ""

        matches = list(AHEAD_VALUE.finditer(text))
        if len(matches) != 1 or "#" in matches[0].group(0) or "\r" in text:
            return config_file, "unexpected", str(old)
        new_text = text[: matches[0].start()] + "  ahead_file: null" + text[matches[0].end() :]
        expected = copy.deepcopy(before)
        expected["astrometry"]["ahead_file"] = None
        if yaml.load(new_text, Loader=yaml.FullLoader) != expected:
            return config_file, "unexpected", str(old)
        if dry_run:
            return config_file, "would_clear", str(old)

        with open(tmp, "wb") as f:
            f.write(new_text.encode())
        os.chmod(tmp, stat.S_IMODE(before_stat.st_mode))
        os.utime(tmp, ns=(before_stat.st_atime_ns, before_stat.st_mtime_ns))
        with open(config_file, "rb") as f:
            if f.read() != raw:
                return config_file, "changed", str(old)
        os.replace(tmp, config_file)
        return config_file, "cleared", str(old)
    except Exception as e:
        return config_file, "error", f"{type(e).__name__}: {e}"
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def main() -> int:
    global _log_fh
    parser = argparse.ArgumentParser(description="Clear astrometry.ahead_file in existing science configs.")
    parser.add_argument("--dry-run", action="store_true", help="Report what would be cleared; write nothing.")
    parser.add_argument("--limit", type=int, default=None, help="Max configs to process.")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help=f"Parallel workers (max {MAX_WORKERS}).")
    parser.add_argument(
        "--min-age", type=float, default=DEFAULT_MIN_AGE, help="Skip configs written within this many minutes."
    )
    parser.add_argument("--since", type=str, default=None, help="Only configs written at or after this local time.")
    parser.add_argument("--chunk", type=int, default=20000, help="Configs per progress report.")
    parser.add_argument("--log", type=str, default=DEFAULT_LOG, help="Append progress and every other outcome here.")
    args = parser.parse_args()

    try:
        _log_fh = open(args.log, "a")
    except OSError as e:
        print(f"Cannot open log {args.log}: {e}; continuing with stdout only", flush=True)

    since = datetime.fromisoformat(args.since).timestamp() if args.since else 0.0
    configs = _select_configs(args.limit)
    workers = max(1, min(args.workers, MAX_WORKERS))
    _log(
        f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} start: {len(configs)} config(s), dry_run={args.dry_run} "
        f"min_age={args.min_age} min since={args.since} workers={workers} ==="
    )

    counts, old_values = Counter(), Counter()
    started = time.time()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for start in range(0, len(configs), args.chunk):
            jobs = [(config, args.dry_run, args.min_age, since) for config in configs[start : start + args.chunk]]
            for config_file, outcome, detail in executor.map(_clear, jobs, chunksize=200):
                counts[outcome] += 1
                if outcome in ("cleared", "would_clear"):
                    old_values[detail] += 1
                if outcome not in ROUTINE:
                    _log(f"[{outcome}] {config_file} :: {detail}")
            done = min(start + args.chunk, len(configs))
            rate = done / max(time.time() - started, 1e-9)
            eta = (len(configs) - done) / rate / 60
            _log(f"  {done}/{len(configs)} configs  {rate:.0f} cfg/s  eta {eta:.1f} min  {dict(counts)}")

    for value, n in old_values.most_common():
        _log(f"  old value x{n}: {value}")
    _log(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} done in {(time.time() - started) / 60:.1f} min: {dict(counts)} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
