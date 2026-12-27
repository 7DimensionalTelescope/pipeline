import json
import sqlite3
import socket
import os
import signal
import threading
import numpy as np
from contextlib import contextmanager
from datetime import datetime
from astropy.table import Table, vstack


from ..const import (
    SCRIPTS_DIR,
    MAIN_HOST,
    SCHEDULER_DB_PATH,
    QUEUE_SOCKET_PATH,
    AUTO_RECORD_PROCESS_STATUS_DEPENDENCIES,
    CONFIG_TYPE_PREPROCESS,
    CONFIG_TYPE_SCIENCE,
    CONFIG_TYPE_CROSSFILTER,
    CONFIG_TYPE_DEBUG,
    CONFIG_TYPE_MULTI_EPOCH,
    SCRATCH_DISK,
    SCRATCH_RESERVE_GB,
    SCRATCH_SAFETY,
    INPUT_TYPE_TOO,
    INPUT_TYPE_REPROCESS,
    INPUT_TYPE_USER,
    TASK_STATUS_READY,
    TASK_STATUS_PENDING,
    TASK_STATUS_PROCESSING,
    TASK_STATUS_COMPLETED,
    TASK_STATUS_FAILED,
    TASK_STATUS_REJECTED,
    TASK_STATUS_PAUSED,
    TASK_STATUS_STASHED,
)
from ..const import SUCCESS_RETURN_CODE, FAILURE_RETURN_CODE, EMPTY_INPUT_AFTER_SANITY_REJECTION_RETURN_CODE
from ..const import DEFERRED_RETURN_CODE, DEFAULT_SCIDATA_PROCESSES
from ..const.sciproc import COADD_SPEC
from .logger import get_high_level_task_logger, log_orchestration_stop
from .utils import factory_bytes, stage_bytes


class Scheduler:

    _empty_schedule = Table(
        dtype=[
            ("index", int),
            ("config", object),
            ("config_type", object),
            ("input_type", object),
            ("is_ready", bool),
            ("priority", int),
            ("readiness", int),
            ("status", object),
            ("dependent_idx", list),
            ("pid", int),
            ("dispatch", object),
            ("kwargs", object),
            ("process_start", object),
            ("process_end", object),
        ]
    )

    # SQL ordering clause used consistently throughout
    # multi-epoch rows of equal priority go largest first: a host takes the biggest coadd its scratch budget admits,
    # leaving the small ones for the hosts with small scratch
    _ORDER_HEAD = "ORDER BY is_ready DESC, priority DESC"
    _ORDER_TAIL = (
        f", CASE WHEN config_type = '{CONFIG_TYPE_MULTI_EPOCH}' THEN stage_gb END DESC, " 'readiness DESC, "index" ASC'
    )
    _ORDER_BY = _ORDER_HEAD + _ORDER_TAIL

    # Explicit column list — safe regardless of ALTER TABLE column order in existing DBs.
    _DB_COLUMNS = (
        "index",
        "config",
        "config_type",
        "input_type",
        "is_ready",
        "priority",
        "readiness",
        "status",
        "dependent_idx",
        "pid",
        "dispatch",
        "kwargs",
        "process_start",
        "process_end",
    )
    _SELECT_COLUMNS = ", ".join(f'"{col}"' if col == "index" else col for col in _DB_COLUMNS)
    # dispatch = the host a row's work belongs to (a whole crossfilter group is stamped at its first claim); '' = unclaimed
    _LOCAL_DISPATCH = MAIN_HOST
    _UNCLAIMED = ""
    # Rows whose pid, if any, lives on this host; legacy rows predate the origin stamping its own name.
    _LOCAL_TASK_FILTER = f"COALESCE(dispatch, '') IN ('', '{MAIN_HOST}')"
    _AFFINITY_FILTER = "COALESCE(dispatch, '') = ?"
    # `= 1` is what lets ix_scheduler_foreign match; a bare NOT IN full-scans the Ready partition.
    _FOREIGN_FILTER = f"(COALESCE(dispatch, '') NOT IN ('', '{MAIN_HOST}')) = 1"
    _FOREIGN = object()  # _select_ready_index tier meaning "owned by some other host"
    # Statuses that prove a host ran or is running a row; a Paused or Stashed row may never have been claimed.
    _CLAIMED_STATES = (TASK_STATUS_PROCESSING, TASK_STATUS_COMPLETED, TASK_STATUS_FAILED, TASK_STATUS_REJECTED)
    _STASHABLE_STATES = (TASK_STATUS_READY, TASK_STATUS_PENDING, TASK_STATUS_FAILED)

    # Constants
    DEFAULT_MAX_PREPROCESS = 3
    DEFAULT_FALLBACK_EVERY = 10
    DEFAULT_MAX_MULTI_EPOCH = 1
    DEFAULT_MAX_MULTI_EPOCH_PER_HOST = 1
    # Counts Processing preprocess rows across EVERY host, so it is an origin-side gate:
    # set QUEUE_MAX_PREPROCESS in the origin's .env, where the claim actually runs.
    MAX_PREPROCESS = int(os.environ.get("QUEUE_MAX_PREPROCESS") or DEFAULT_MAX_PREPROCESS)
    MAX_MULTI_EPOCH = int(os.environ.get("QUEUE_MAX_MULTI_EPOCH") or DEFAULT_MAX_MULTI_EPOCH)
    # Per claiming host, on top of the per-disk cap: a host's scratch stages one coadd at a time, and the origin
    # otherwise refills every freed slot itself before a worker's next poll.
    MAX_MULTI_EPOCH_PER_HOST = int(os.environ.get("QUEUE_MAX_MULTI_EPOCH_PER_HOST") or DEFAULT_MAX_MULTI_EPOCH_PER_HOST)
    # QUEUE_MAX_PREPROCESS_PER_HOST: the preprocess cap per claiming host on each disk; unset, it is QUEUE_MAX_PREPROCESS.
    MAX_PREPROCESS_PER_HOST = int(os.environ.get("QUEUE_MAX_PREPROCESS_PER_HOST") or MAX_PREPROCESS)
    # Every Nth origin claim looks at other hosts' rows first, so a down worker's rows are not stranded.
    FALLBACK_EVERY = int(os.environ.get("QUEUE_FALLBACK_EVERY") or DEFAULT_FALLBACK_EVERY)
    HIGH_PRIORITY_THRESHOLD = 10
    AUTOSTASH_INTERVAL = 300  # seconds between autostash runs while nothing is claimable
    # Seconds a statement waits for a competing writer before raising "database is locked".
    # A bulk submission must never make the queue daemon drop a completion.
    DB_BUSY_TIMEOUT = 30.0
    # Serializes sqlite3.connect()/close() across threads. libsqlite3 (seen on 3.51.1) can
    # ABBA-deadlock in its unix VFS when one thread opens a WAL db while another closes it
    # (unixOpen/findReusableFd vs sqlite3WalClose/unixLock, gdb-verified 2026-08-08) — it
    # froze the queue daemon whole. Guards only open/close, never the transaction body.
    _SQLITE_OPEN_CLOSE_LOCK = threading.Lock()

    def __init__(
        self,
        schedule=None,
        use_system_queue=False,
        overwrite_schedule=False,
        db_path=None,
        link_crossfilter=True,
        crossfilter_affinity=True,
        **kwargs,
    ):
        self._db_path = db_path or SCHEDULER_DB_PATH
        self.use_system_queue = use_system_queue and self._db_path is not None

        self.overwrite_schedule = overwrite_schedule
        self.skipped_duplicates = []
        self._link_crossfilter = link_crossfilter
        self._crossfilter_affinity = crossfilter_affinity

        self._kwargs = kwargs
        self._claim_tick = 0
        self._autostash_at = 0.0

        if self.use_system_queue:
            self._schedule = None
            self._connection_check()
            if schedule is not None:
                self._save_table_to_db(self._validate_and_get_table(schedule), link_crossfilter, crossfilter_affinity)
            # Initialize processing_preprocess from database
            self.processing_preprocess = 0
        else:
            self._schedule = self._validate_and_get_table(schedule) if schedule is not None else self._empty_schedule
            self._top_index = max(self._schedule["index"]) if len(self._schedule) > 0 else -1
            # Initialize processing_preprocess from current schedule
            if schedule is not None:
                self.processing_preprocess = len(
                    self._schedule[
                        (self._schedule["status"] == TASK_STATUS_PROCESSING)
                        & (self._schedule["config_type"] == CONFIG_TYPE_PREPROCESS)
                    ]
                )
            else:
                self.processing_preprocess = 0

    @classmethod
    def from_list(
        cls,
        list_of_configs,
        base_priority=1,
        use_system_queue=False,
        overwrite_schedule=False,
        overwrite=False,
        overwrite_data=False,
        overwrite_preprocess=False,
        overwrite_science=False,
        overwrite_crossfilter=False,
        overwrite_config_sections=None,
        input_type=None,
        processes=None,
        crossfilter_processes=None,
        extra_kwargs=None,
        link_crossfilter=True,
        crossfilter_affinity=True,
        dispatch=None,
        **kwargs,
    ):
        """Scheduler from config paths; extra_kwargs plain flags, never JSON; link_crossfilter; crossfilter_affinity=False
        lets any host claim each parent of a white; dispatch owner host."""
        import copy
        from ..path.name import NameHandler

        list_of_configs = np.atleast_1d(list_of_configs)

        table = copy.deepcopy(cls._empty_schedule)

        for idx, config in enumerate(list_of_configs):
            if not (os.path.exists(config)):
                print(f"Warning: Config file {config} does not exist")
                continue

            properties = NameHandler(config).config_properties
            task_type = properties["config_type"]
            if task_type == CONFIG_TYPE_SCIENCE and properties["nightdate"] is None:
                task_type = CONFIG_TYPE_MULTI_EPOCH
            priority = base_priority + 1 if task_type == CONFIG_TYPE_PREPROCESS else base_priority

            if task_type == CONFIG_TYPE_PREPROCESS:
                scheduler_kwargs = ["-overwrite"] if (overwrite or overwrite_data or overwrite_preprocess) else []
            elif task_type in (CONFIG_TYPE_SCIENCE, CONFIG_TYPE_MULTI_EPOCH):
                scheduler_kwargs = ["-processes"] + list(processes) if processes is not None else []
                if overwrite or overwrite_data or overwrite_science:
                    scheduler_kwargs.append("-overwrite")
                if overwrite_config_sections:
                    scheduler_kwargs += ["-overwrite_config_sections"] + list(overwrite_config_sections)
            elif task_type == CONFIG_TYPE_CROSSFILTER:
                if dispatch:
                    raise ValueError(
                        f"from_list(dispatch={dispatch!r}) pins ungrouped rows only; {config} is crossfilter"
                    )
                scheduler_kwargs = (
                    ["-processes"] + list(crossfilter_processes) if crossfilter_processes is not None else []
                )
                if overwrite or overwrite_data or overwrite_crossfilter:
                    scheduler_kwargs.append("-overwrite")
            else:
                raise ValueError(f"Unsupported config type: {task_type}")

            if extra_kwargs:
                scheduler_kwargs = scheduler_kwargs + list(extra_kwargs)

            table.add_row(
                [
                    idx,
                    config,
                    task_type,
                    input_type or INPUT_TYPE_USER,
                    True,
                    priority,
                    100,
                    TASK_STATUS_READY,
                    [],
                    0,
                    dispatch or "",
                    scheduler_kwargs,
                    "",
                    "",
                ]
            )

        if link_crossfilter:
            cls._link_crossfilter_rows(table)

        return cls(
            schedule=table,
            use_system_queue=use_system_queue,
            overwrite_schedule=overwrite_schedule,
            link_crossfilter=link_crossfilter,
            crossfilter_affinity=crossfilter_affinity,
            **kwargs,
        )

    @classmethod
    def submit_in_batches(cls, groups, sizes=(10, 100, 1000, 10000), **from_list_kwargs):
        """Submit `groups` of configs (a target-night's science configs plus its white) in batches that grow by `sizes`, the
        last size repeating, so the queue starts within minutes of a large campaign; `groups` may be a generator that builds
        each white only when its batch is formed. `from_list_kwargs` are those of `from_list`. Returns the configs submitted.
        """
        import itertools

        groups, sizes = iter(groups), iter(sizes)
        size, submitted = next(sizes), 0
        while batch := [config for group in itertools.islice(groups, size) for config in group]:
            cls.from_list(batch, **from_list_kwargs).start_system_queue()
            submitted += len(batch)
            size = next(sizes, size)
        return submitted

    @classmethod
    def _link_crossfilter_rows(cls, table):
        """Pending at 100 - N behind the N science rows of the same target-night directory (_night_dir), no I/O."""
        if len(table) == 0:
            return
        position = {int(row["index"]): i for i, row in enumerate(table)}
        science = {}
        for row in table:
            if str(row["config_type"]) in (CONFIG_TYPE_SCIENCE, CONFIG_TYPE_MULTI_EPOCH):
                science.setdefault(cls._night_dir(row["config"]), []).append(int(row["index"]))
        for i, row in enumerate(table):
            if str(row["config_type"]) != CONFIG_TYPE_CROSSFILTER:
                continue
            parents = science.get(cls._night_dir(row["config"]), [])
            if not parents:
                continue
            table["is_ready"][i] = False
            table["status"][i] = TASK_STATUS_PENDING
            table["readiness"][i] = 100 - len(parents)
            for parent in parents:
                table["dependent_idx"][position[parent]].append(int(row["index"]))

    def _connection_check(self):
        """Create scheduler table if it doesn't exist."""

        with self._db_connection() as conn:
            # WAL so a bulk submission's writes never lock out the daemon's readers.
            # Persists in the file itself; best-effort because it needs a moment with no other writer.
            try:
                conn.execute("PRAGMA journal_mode=WAL").fetchone()
            except sqlite3.Error as e:
                get_high_level_task_logger(__name__).debug(f"Could not set journal_mode=WAL: {e}")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scheduler (
                    "index" INTEGER PRIMARY KEY,
                    config TEXT NOT NULL,
                    config_type TEXT NOT NULL,
                    input_type TEXT NOT NULL,
                    is_ready INTEGER NOT NULL,
                    priority INTEGER NOT NULL,
                    readiness INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    dependent_idx TEXT,
                    pid INTEGER,
                    dispatch TEXT,
                    kwargs TEXT,
                    process_start TEXT,
                    process_end TEXT,
                    group_idx INTEGER,
                    stash TEXT,
                    stashed_from TEXT,
                    disk TEXT,
                    stage_gb REAL
                )
            """
            )

            # Migrate existing tables to add new columns if they don't exist
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(scheduler)")
            columns = [row[1] for row in cursor.fetchall()]
            if "dispatch" not in columns:
                if "external" in columns:
                    cursor.execute("ALTER TABLE scheduler RENAME COLUMN external TO dispatch")
                else:
                    cursor.execute("ALTER TABLE scheduler ADD COLUMN dispatch TEXT")
            if "group_idx" not in columns:
                self._add_group_idx(conn)
            if "disk" not in columns:
                self._add_disk_columns(conn)
            for column in ("stash", "stashed_from"):
                if column not in columns:
                    try:
                        cursor.execute(f"ALTER TABLE scheduler ADD COLUMN {column} TEXT")
                    except sqlite3.OperationalError as e:
                        if "duplicate column" not in str(e):  # lost the race to another first caller
                            raise
            # whoever takes a row out of Stashed (old code, the web tool, raw SQL) takes it out of its named stash too
            cursor.execute(
                "CREATE TRIGGER IF NOT EXISTS tr_scheduler_unstash AFTER UPDATE OF status ON scheduler "
                f"WHEN NEW.status <> '{TASK_STATUS_STASHED}' "
                "AND (NEW.stash IS NOT NULL OR NEW.stashed_from IS NOT NULL) "
                'BEGIN UPDATE scheduler SET stash = NULL, stashed_from = NULL WHERE "index" = NEW."index"; END'
            )

            self._create_indexes(cursor)

            conn.commit()
            self._repair_group_idx(conn)

    @staticmethod
    def _create_indexes(cursor):
        """Without these the claim scans the whole table under the write lock."""
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS ix_scheduler_claim "
            'ON scheduler(status, is_ready DESC, priority DESC, readiness DESC, "index")'
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS ix_scheduler_gate " "ON scheduler(status, config_type, priority, input_type)"
        )
        # Expressions must match _AFFINITY_FILTER / _FOREIGN_FILTER verbatim or those tiers fall back to a scan.
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS ix_scheduler_affinity "
            "ON scheduler(status, COALESCE(dispatch, ''), is_ready DESC, priority DESC, readiness DESC, \"index\")"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS ix_scheduler_foreign "
            f"ON scheduler(status, COALESCE(dispatch, '') NOT IN ('', '{MAIN_HOST}'), group_idx, "
            'is_ready DESC, priority DESC, readiness DESC, "index")'
        )
        cursor.execute("CREATE INDEX IF NOT EXISTS ix_scheduler_group ON scheduler(group_idx)")

    def _add_group_idx(self, conn):
        """One-time migration: derive group_idx from dependent_idx and stamp every single-owner group on all its rows."""
        cursor = conn.cursor()
        cursor.execute("BEGIN IMMEDIATE")
        try:
            cursor.execute("PRAGMA table_info(scheduler)")
            if "group_idx" in [row[1] for row in cursor.fetchall()]:
                conn.rollback()
                return
            cursor.execute("ALTER TABLE scheduler ADD COLUMN group_idx INTEGER")
            cursor.execute(
                "SELECT \"index\", config_type, dependent_idx, status, COALESCE(dispatch, '') FROM scheduler"
            )
            rows = cursor.fetchall()
            config_types = {row[0]: row[1] for row in rows}
            groups = {}
            for index, config_type, dependent_idx, status, dispatch in rows:
                group = self._group_index(index, config_type, dependent_idx, config_types)
                if group is not None:
                    groups.setdefault(group, []).append((index, status, dispatch))
            cursor.executemany(
                'UPDATE scheduler SET group_idx = ? WHERE "index" = ?',
                [(group, index) for group, members in groups.items() for index, _, _ in members],
            )
            cursor.execute("DROP INDEX IF EXISTS ix_scheduler_foreign")  # its expression predates the origin's name
            self._create_indexes(cursor)  # inside the transaction: the stamps below seek ix_scheduler_group
            # before this column the origin wrote '' for itself, so a claimed '' row is the origin's
            for group, members in groups.items():
                owners = {
                    dispatch or self._LOCAL_DISPATCH
                    for _, status, dispatch in members
                    if dispatch or status in self._CLAIMED_STATES
                }
                if len(owners) == 1:
                    cursor.execute(
                        f"UPDATE scheduler SET dispatch = ? WHERE group_idx = ? AND {self._AFFINITY_FILTER}",
                        (owners.pop(), group, self._UNCLAIMED),
                    )
            cursor.execute(f"PRAGMA user_version = {max(config_types, default=0)}")
            conn.commit()
        except sqlite3.OperationalError as e:
            conn.rollback()
            if "duplicate column" not in str(e):  # lost the race to another first caller
                raise

    def _add_disk_columns(self, conn):
        """One-time migration: config_type, disk, stage_gb for every row."""
        cursor = conn.cursor()
        query = 'SELECT "index", config, config_type FROM scheduler'
        derived = self._derive_rows(cursor.execute(query).fetchall())
        cursor.execute("BEGIN IMMEDIATE")
        try:
            cursor.execute("PRAGMA table_info(scheduler)")
            if "disk" in [row[1] for row in cursor.fetchall()]:
                conn.rollback()
                return
            cursor.execute("ALTER TABLE scheduler ADD COLUMN disk TEXT")
            cursor.execute("ALTER TABLE scheduler ADD COLUMN stage_gb REAL")
            self._write_derived(cursor, cursor.execute(query).fetchall(), derived)
            conn.commit()
        except sqlite3.OperationalError as e:
            conn.rollback()
            if "duplicate column" not in str(e):  # lost the race to another first caller
                raise

    @staticmethod
    def _group_index(index, config_type, dependent_idx, config_types):
        """Crossfilter row -> its own index; science row -> its crossfilter child's index; anything else -> None."""
        if str(config_type) == CONFIG_TYPE_CROSSFILTER:
            return int(index)
        if isinstance(dependent_idx, str):
            dependent_idx = json.loads(dependent_idx)
        for child in dependent_idx or []:
            if config_types.get(int(child)) == CONFIG_TYPE_CROSSFILTER:
                return int(child)
        return None

    @classmethod
    def _derive_rows(cls, rows, derived=None):
        """{("index", config): (config_type, disk, stage_gb)}; rows already in `derived` reused."""
        derived = dict(derived or {})
        missing = [row for row in rows if (row[0], row[1]) not in derived]
        columns = cls._derive_columns([row[1] for row in missing], [row[2] for row in missing])
        derived.update(zip([(row[0], row[1]) for row in missing], columns))
        return derived

    def _write_derived(self, cursor, rows, derived):
        """UPDATE config_type, disk, stage_gb keyed on ("index", config)."""
        derived = self._derive_rows(rows, derived)
        cursor.executemany(
            'UPDATE scheduler SET config_type = ?, disk = ?, stage_gb = ? WHERE "index" = ? AND config = ?',
            [(*derived[(row[0], row[1])], row[0], row[1]) for row in rows],
        )

    @classmethod
    def _derive_columns(cls, configs, config_types):
        """(config_type, disk, stage_gb) per row; dateless science -> multi-epoch."""
        from ..path.name import NameHandler

        config_types = [str(config_type) for config_type in config_types]
        science = [i for i, config_type in enumerate(config_types) if config_type == CONFIG_TYPE_SCIENCE]
        names = [str(configs[i]) for i in science]
        try:
            properties = NameHandler(names).config_properties if names else []
        except ValueError:  # one unparsable name fails the batch; such a row keeps its type
            properties = []
            for name in names:
                try:
                    properties.append(NameHandler(name).config_properties)
                except ValueError:
                    properties.append({})
        properties = [properties] if isinstance(properties, dict) else properties
        for i, prop in zip(science, properties):
            if prop.get("config_type") == CONFIG_TYPE_SCIENCE and prop.get("nightdate") is None:
                config_types[i] = CONFIG_TYPE_MULTI_EPOCH
        derived = []
        for config, config_type in zip(configs, config_types):
            if config_type == CONFIG_TYPE_MULTI_EPOCH:
                derived.append((config_type, *cls._multi_epoch_columns(config)))
            else:
                derived.append((config_type, cls._disk(config), None))
        return derived

    @staticmethod
    def _disk(path):
        """Storage root a path lies on: its first two components (/lyman/data2)."""
        return os.sep.join(os.path.abspath(str(path)).split(os.sep)[:3])

    @classmethod
    def _multi_epoch_columns(cls, config):
        """(disk, stage_gb): factory root, or SCRATCH_DISK for auto; factory planes on scratch, else staged planes."""
        from ..config.base import BaseConfig
        from ..path import PathHandler

        try:
            node = BaseConfig.read_config(str(config))
            images = node["input"]["calibrated_images"] or []
            images = [images] if isinstance(images, str) else list(images)
            settings = node.get("settings") or {}
            scratch = settings.get("factory_scratch")
            if str(scratch).lower() == "auto":
                return SCRATCH_DISK, factory_bytes(len(images)) / 1e9
            path = PathHandler(
                images[:1],
                is_pipeline=settings.get("is_pipeline", False),
                is_multi_epoch=settings.get("is_multi_epoch", False),
                factory_scratch=scratch,
                config_file=str(config),
            )
            factory = path._factory_dir[0]  # the private attribute: reading the public one creates the directory
        except Exception:
            return cls._disk(config), None
        # upper bound: every input on the full SWarp grid; the stage copies only selected frames, each on its footprint
        return cls._disk(factory), (factory_bytes if scratch else stage_bytes)(len(images)) / 1e9

    def _repair_group_idx(self, conn):
        """group_idx, config_type, disk, stage_gb for rows older code inserted above the user_version watermark."""
        cursor = conn.cursor()
        watermark = cursor.execute("PRAGMA user_version").fetchone()[0]
        top = cursor.execute('SELECT COALESCE(MAX("index"), 0) FROM scheduler').fetchone()[0]
        if top <= watermark:
            return
        stale = 'SELECT "index", config, config_type FROM scheduler WHERE "index" > ? AND "index" <= ? AND disk IS NULL'
        derived = self._derive_rows(cursor.execute(stale, (watermark, top)).fetchall())
        cursor.execute("BEGIN IMMEDIATE")
        cursor.execute(
            'SELECT "index", config_type, dependent_idx, group_idx FROM scheduler WHERE "index" > ?', (watermark,)
        )
        rows = cursor.fetchall()
        config_types = {row[0]: row[1] for row in rows}
        updates = []
        for index, config_type, dependent_idx, group_idx in rows:
            group = self._group_index(index, config_type, dependent_idx, config_types) if group_idx is None else None
            if group is not None:
                updates.append((group, index))
        cursor.executemany('UPDATE scheduler SET group_idx = ? WHERE "index" = ?', updates)
        self._write_derived(cursor, cursor.execute(stale, (watermark, top)).fetchall(), derived)
        cursor.execute(f"PRAGMA user_version = {int(top)}")
        conn.commit()

    def start_system_queue(self):
        """Send wake message to queue socket."""
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(QUEUE_SOCKET_PATH)
            sock.sendall(b"wake\n")
            sock.close()
        except (FileNotFoundError, ConnectionRefusedError, OSError):
            # Socket might not exist yet or queue manager not running - this is OK
            pass

    def _validate_and_get_table(self, schedule):
        """Validate and extract Table from various input types."""
        if isinstance(schedule, Table):
            if schedule.colnames == self._empty_schedule.colnames:
                return schedule
            raise ValueError("Invalid schedule type")
        elif isinstance(schedule, Scheduler):
            return schedule.schedule
        raise ValueError("Invalid schedule type")

    @contextmanager
    def _db_connection(self, timeout=None):
        """Context manager for database connections. `timeout` overrides DB_BUSY_TIMEOUT."""
        with Scheduler._SQLITE_OPEN_CLOSE_LOCK:
            conn = sqlite3.connect(self._db_path, timeout=self.DB_BUSY_TIMEOUT if timeout is None else timeout)
            conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            with Scheduler._SQLITE_OPEN_CLOSE_LOCK:
                conn.close()

    @staticmethod
    def _parse_kwargs(kwargs_raw):
        if kwargs_raw is None:
            return []
        if isinstance(kwargs_raw, list):
            return kwargs_raw
        if isinstance(kwargs_raw, str):
            try:
                return json.loads(kwargs_raw.replace("'", '"'))
            except json.JSONDecodeError:
                return []
        return []

    def _row_to_dict(self, row):
        """Convert a sqlite3.Row (or mapping) to dictionary."""
        if row is None:
            return None

        return {
            "index": row["index"],
            "config": row["config"],
            "config_type": row["config_type"],
            "input_type": row["input_type"],
            "is_ready": bool(row["is_ready"]),
            "priority": row["priority"],
            "readiness": row["readiness"],
            "status": row["status"],
            "dependent_idx": json.loads(row["dependent_idx"]) if row["dependent_idx"] else [],
            "pid": row["pid"],
            "dispatch": row["dispatch"] or "",
            "kwargs": self._parse_kwargs(row["kwargs"]),
            "process_start": row["process_start"],
            "process_end": row["process_end"],
        }

    def _rows_to_table(self, rows):
        """Convert database rows to astropy Table."""
        if not rows:
            return self._empty_schedule

        data = {col: [] for col in self._empty_schedule.colnames}
        for row in rows:
            row_dict = self._row_to_dict(row)
            for col in self._empty_schedule.colnames:
                data[col].append(row_dict[col])

        return Table(data, dtype=self._empty_schedule.dtype)

    def _append_ready_task_constraints(self, cursor, query, params, host=None):
        """Shared Ready-task filters: per-disk preprocess and multi-epoch caps, the per-host multi-epoch and preprocess caps, the priority and ToO gates (origin claims only)."""
        for config_type, cap in (
            (CONFIG_TYPE_PREPROCESS, self.MAX_PREPROCESS),
            (CONFIG_TYPE_MULTI_EPOCH, self.MAX_MULTI_EPOCH),
        ):
            if cap <= 0:
                query += " AND config_type != ?"
                params.append(config_type)
                continue
            cursor.execute(
                "SELECT disk FROM scheduler WHERE status = ? AND config_type = ? GROUP BY disk HAVING COUNT(*) >= ?",
                (TASK_STATUS_PROCESSING, config_type, cap),
            )
            for (disk,) in cursor.fetchall():
                query += " AND NOT (config_type = ? AND disk IS ?)"
                params.extend((config_type, disk))

        if host is not None:
            cursor.execute(
                "SELECT COUNT(*) FROM scheduler WHERE status = ? AND config_type = ? AND COALESCE(dispatch, '') = ?",
                (TASK_STATUS_PROCESSING, CONFIG_TYPE_MULTI_EPOCH, host),
            )
            if cursor.fetchone()[0] >= self.MAX_MULTI_EPOCH_PER_HOST:
                query += " AND config_type != ?"
                params.append(CONFIG_TYPE_MULTI_EPOCH)
            if self.MAX_PREPROCESS_PER_HOST <= 0:
                query += " AND config_type != ?"
                params.append(CONFIG_TYPE_PREPROCESS)
            else:
                cursor.execute(
                    "SELECT disk FROM scheduler WHERE status = ? AND config_type = ? AND COALESCE(dispatch, '') = ? "
                    "GROUP BY disk HAVING COUNT(*) >= ?",
                    (TASK_STATUS_PROCESSING, CONFIG_TYPE_PREPROCESS, host, self.MAX_PREPROCESS_PER_HOST),
                )
                for (disk,) in cursor.fetchall():
                    query += " AND NOT (config_type = ? AND disk IS ?)"
                    params.extend((CONFIG_TYPE_PREPROCESS, disk))

        # Origin claims only: a worker never runs a ToO row (_worker_claim_filter), so a ToO episode must not idle it.
        if host in (None, self._LOCAL_DISPATCH):
            cursor.execute(
                "SELECT COUNT(*) FROM scheduler WHERE status = ? AND priority > ?",
                (TASK_STATUS_PROCESSING, self.HIGH_PRIORITY_THRESHOLD),
            )
            if cursor.fetchone()[0] > 0:
                query += " AND priority > ?"
                params.append(self.HIGH_PRIORITY_THRESHOLD)
            else:
                cursor.execute(
                    "SELECT COUNT(*) FROM scheduler WHERE status = ? AND LOWER(input_type) = ?",
                    (TASK_STATUS_PROCESSING, INPUT_TYPE_TOO.lower()),
                )
                if cursor.fetchone()[0] > 0:
                    query += " AND LOWER(input_type) = ?"
                    params.append(INPUT_TYPE_TOO.lower())

        return query, params

    def _tier_top(
        self,
        cursor,
        column,
        affinity,
        host,
        extra_sql="",
        extra_params=(),
        enter_groups=True,
        order_sql="",
        order_params=(),
    ):
        """`column` of the row one tier would claim: rows owned by `affinity` ('' = unclaimed), or _FOREIGN for other hosts'."""
        query = f"SELECT {column} FROM scheduler WHERE status = ?"
        params = [TASK_STATUS_READY]
        if affinity is self._FOREIGN:
            query += f" AND {self._FOREIGN_FILTER} AND group_idx IS NULL"
        else:
            query += f" AND {self._AFFINITY_FILTER}"
            params.append(affinity)
        if affinity == self._UNCLAIMED and not enter_groups:
            query += " AND group_idx IS NULL"
        elif affinity == self._UNCLAIMED:
            # a stray unclaimed row inside a group another host already owns stays that host's
            query += (
                " AND (group_idx IS NULL OR NOT EXISTS (SELECT 1 FROM scheduler g WHERE g.group_idx = scheduler.group_idx"
                " AND COALESCE(g.dispatch, '') NOT IN ('', ?)))"
            )
            params.append(host)
            # a host that runs a group's science rows and holds Pending ones opens no other group that has Pending ones
            states = (TASK_STATUS_PROCESSING, TASK_STATUS_PENDING)
            cursor.execute(
                "SELECT MAX(CASE WHEN status = ? THEN priority END), MAX(CASE WHEN status = ? THEN priority END) "
                f"FROM scheduler WHERE status IN (?, ?) AND {self._AFFINITY_FILTER} "
                "AND group_idx IS NOT NULL AND config_type != ?",
                (*states, *states, host, CONFIG_TYPE_CROSSFILTER),
            )
            running, waiting = cursor.fetchone()
            if running is not None and waiting is not None:
                query += (
                    " AND (group_idx IS NULL OR priority > ? OR NOT EXISTS (SELECT 1 FROM scheduler w "
                    "WHERE w.group_idx = scheduler.group_idx AND w.status = ? AND w.config_type != ? "
                    "AND COALESCE(w.dispatch, '') != ?))"
                )
                params.extend((min(running, waiting), TASK_STATUS_PENDING, CONFIG_TYPE_CROSSFILTER, host))
        query += extra_sql
        params.extend(extra_params)
        query, params = self._append_ready_task_constraints(cursor, query, params, host)
        query += f" {self._ORDER_HEAD}{order_sql}{self._ORDER_TAIL} LIMIT 1"
        params.extend(order_params)
        cursor.execute(query, tuple(params))
        row = cursor.fetchone()
        return row[0] if row else None

    def _select_ready_index(
        self, cursor, affinity, host, extra_sql="", extra_params=(), enter_groups=True, order_sql="", order_params=()
    ):
        """Index of the row one claim tier would take; see _tier_top."""
        return self._tier_top(
            cursor, '"index"', affinity, host, extra_sql, extra_params, enter_groups, order_sql, order_params
        )

    def _claim_tiers(
        self, cursor, host, extra_sql="", extra_params=(), enter_groups=True, order_sql="", order_params=()
    ):
        """Own rows before the unclaimed pool, unless the pool's best row outranks them: the priority ladder still wins."""
        own = self._tier_top(
            cursor, "priority", host, host, extra_sql, extra_params, enter_groups, order_sql, order_params
        )
        pool = self._tier_top(
            cursor, "priority", self._UNCLAIMED, host, extra_sql, extra_params, enter_groups, order_sql, order_params
        )
        if pool is not None and (own is None or pool > own):
            return (self._UNCLAIMED, host)
        return (host, self._UNCLAIMED)

    def _take_foreign_turn(self):
        """True when this origin claim should try other hosts' rows before its own."""
        self._claim_tick += 1
        return self.FALLBACK_EVERY > 0 and self._claim_tick % self.FALLBACK_EVERY == 0

    def reload_settings(self):
        """Re-read the .env-backed claim gates onto this instance (the queue daemon's SIGHUP); returns old -> new."""
        values = {
            name: int(os.environ.get(variable) or default)
            for name, variable, default in (
                ("MAX_PREPROCESS", "QUEUE_MAX_PREPROCESS", self.DEFAULT_MAX_PREPROCESS),
                ("FALLBACK_EVERY", "QUEUE_FALLBACK_EVERY", self.DEFAULT_FALLBACK_EVERY),
                ("MAX_MULTI_EPOCH", "QUEUE_MAX_MULTI_EPOCH", self.DEFAULT_MAX_MULTI_EPOCH),
                ("MAX_MULTI_EPOCH_PER_HOST", "QUEUE_MAX_MULTI_EPOCH_PER_HOST", self.DEFAULT_MAX_MULTI_EPOCH_PER_HOST),
            )
        }
        values["MAX_PREPROCESS_PER_HOST"] = int(
            os.environ.get("QUEUE_MAX_PREPROCESS_PER_HOST") or values["MAX_PREPROCESS"]
        )
        changes = {name: (getattr(self, name), value) for name, value in values.items()}
        for name, value in values.items():
            setattr(self, name, value)
        return changes

    def _scratch_ceiling(self, scratch_total_gb):
        """Largest budget a host's scratch can ever offer: safety x total - reserve; None without a total."""
        return None if scratch_total_gb is None else SCRATCH_SAFETY * float(scratch_total_gb) - SCRATCH_RESERVE_GB

    def _scratch_bound(self, cursor, host, scratch_free_gb, scratch_total_gb=None):
        """Multi-epoch claim bound: stage_gb vs host's scratch budget less its running stage_gb; rows beyond the ceiling pass, to run on the network factory."""
        if scratch_free_gb is None:
            return "", ()
        ceiling = self._scratch_ceiling(scratch_total_gb)
        running_sql = (
            f"SELECT COALESCE(SUM(stage_gb), 0) FROM scheduler WHERE status = ? AND config_type = ? "
            f"AND {self._AFFINITY_FILTER}"
        )
        running_params = [TASK_STATUS_PROCESSING, CONFIG_TYPE_MULTI_EPOCH, host]
        if ceiling is not None:  # a coadd beyond the ceiling runs on the network factory and holds no scratch
            running_sql += " AND stage_gb * 1.1 <= ?"
            running_params.append(ceiling)
        cursor.execute(running_sql, running_params)
        budget = float(scratch_free_gb) - cursor.fetchone()[0]
        # 1.1: coadd_scratch auto (ImCoadd._pick_coadd_scratch) stages only when free > 1.1 x the bytes
        if ceiling is None:
            return " AND (stage_gb IS NULL OR stage_gb * 1.1 <= ?)", (budget,)
        return " AND (stage_gb IS NULL OR stage_gb * 1.1 <= ? OR stage_gb * 1.1 > ?)", (budget, ceiling)

    def _scratch_order(self, scratch_total_gb):
        """Order key placing the multi-epoch rows beyond this host's ceiling after the ones its scratch can hold."""
        ceiling = self._scratch_ceiling(scratch_total_gb)
        if ceiling is None:
            return "", ()
        return f", CASE WHEN config_type = '{CONFIG_TYPE_MULTI_EPOCH}' AND stage_gb * 1.1 > ? THEN 1 ELSE 0 END ASC", (
            ceiling,
        )

    def _claim_group(self, cursor, index, host):
        """Stamp the claimed row's crossfilter group with `host`: every unclaimed row not running elsewhere; no-op if ungrouped."""
        cursor.execute(
            f'UPDATE scheduler SET dispatch = ? WHERE group_idx = (SELECT group_idx FROM scheduler WHERE "index" = ?) '
            f"AND {self._AFFINITY_FILTER} AND status <> ?",
            (host, index, self._UNCLAIMED, TASK_STATUS_PROCESSING),
        )

    @staticmethod
    def _config_stem(config):
        """Config-file path -> process_status.name stem (basename without .yml)."""
        base = os.path.basename(str(config))
        if base.endswith(".yml"):
            return base[:-4]
        if base.endswith(".yaml"):
            return base[:-5]
        return base

    def _dependency_edges(self, table):
        """Extract config-level dependency edges from a schedule table.

        A parent row's ``dependent_idx`` lists the scheduler indices that
        depend on it, so each entry becomes an edge
        ``(derived_name, source_name, source_config_type)``.  Walking every row
        keeps this agnostic to how many config types form the chain (e.g. a
        future type depending on science is mirrored automatically once the
        blueprint records those dependent_idx links).
        """
        edges = []
        if table is None or len(table) == 0:
            return edges

        idx_to_stem = {int(row["index"]): self._config_stem(row["config"]) for row in table}

        for row in table:
            source_stem = self._config_stem(row["config"])
            source_type = str(row["config_type"])
            if source_type == CONFIG_TYPE_MULTI_EPOCH:  # process_status_dependency keeps NameHandler's 'science'
                source_type = CONFIG_TYPE_SCIENCE
            dependents = row["dependent_idx"] if row["dependent_idx"] is not None else []
            for child_idx in dependents:
                derived_stem = idx_to_stem.get(int(child_idx))
                if not derived_stem:
                    continue
                edges.append((derived_stem, source_stem, source_type))
        return edges

    def mirror_dependencies(self):
        """Best-effort mirror of the schedule's config dependencies to postgres.

        The SQLite schedule stays authoritative; this never raises so the
        scheduler keeps working when the database is offline.
        """
        if not AUTO_RECORD_PROCESS_STATUS_DEPENDENCIES:
            return
        try:
            table = self._get_table_from_db() if self.use_system_queue else self._schedule
            edges = self._dependency_edges(table)
            if not edges:
                return
            from .database.process_status_dependency import ProcessStatusDependency

            ProcessStatusDependency().replace_dependencies(edges)
        except Exception as e:
            try:
                get_high_level_task_logger(__name__).debug(f"process_status_dependency mirror skipped: {e}")
            except Exception:
                pass

    def _check_duplicates(self):
        """Check for duplicate configs in database. Logs warning but doesn't raise error."""
        with self._db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT config, COUNT(*) as count 
                FROM scheduler 
                GROUP BY config 
                HAVING COUNT(*) > 1
            """
            )
            duplicates = cursor.fetchall()
            if duplicates:
                dup_configs = [row[0] for row in duplicates]
                print(f"Warning: Duplicate configs exist in the schedule: {dup_configs}")

    def __add__(self, other):
        self.skipped_duplicates = []
        hold = other._link_crossfilter if isinstance(other, Scheduler) else True
        affinity = other._crossfilter_affinity if isinstance(other, Scheduler) else True
        if self.use_system_queue:
            table = other.schedule.copy() if isinstance(other, Scheduler) else other.copy()
            self._save_table_to_db(table, hold, affinity)
            return self._get_table_from_db()

        current_table = self.schedule
        # never hand out an index this object has used before
        offset = max(self._top_index, max(current_table["index"]) if len(current_table) > 0 else -1)

        other_table = other.schedule.copy() if isinstance(other, Scheduler) else other.copy()
        if not isinstance(other_table, Table):
            raise ValueError("Invalid schedule type")

        # Check for overwrite functionality
        overwrite_schedule = self.overwrite_schedule
        plan, ignored = None, {}

        if len(current_table) > 0:
            # Get set of existing configs to filter duplicates
            existing_configs = set(current_table["config"])

            if overwrite_schedule:
                # Remove existing rows with duplicate configs
                duplicate_mask = [config in existing_configs for config in other_table["config"]]

                if any(duplicate_mask):
                    # Stop currently running duplicate tasks before replacement.
                    existing = self._memory_rows(current_table)
                    plan = self._overwrite_plan(
                        existing,
                        other_table,
                        [str(config_type) for config_type in other_table["config_type"]],
                        offset + 1,
                        hold,
                    )
                    self.processing_preprocess = max(
                        0,
                        self.processing_preprocess
                        - sum(
                            existing[index]["status"] == TASK_STATUS_PROCESSING
                            and existing[index]["config_type"] == CONFIG_TYPE_PREPROCESS
                            for index in plan["remap"]
                        ),
                    )

                    # Remove duplicate rows from current_table
                    current_table = current_table[[int(index) not in plan["remap"] for index in current_table["index"]]]
                    for k, index in enumerate(current_table["index"]):
                        if int(index) in plan["links"]:
                            current_table["dependent_idx"][k] = plan["links"][int(index)]
                        if int(index) in plan["recount"]:
                            _, state, readiness = plan["recount"][int(index)]
                            current_table["status"][k], current_table["readiness"][k] = state, readiness
                            current_table["is_ready"][k] = readiness == 100

                    # Recalculate offset after removing duplicates
                    other_table = self._planned_table(other_table, plan)

                    print(f"Replaced {plan['replaced']} existing schedule(s) with new ones")
                    self._report_overwrite(plan)
            else:
                # Filter out rows with duplicate configs (keep existing, ignore new duplicates)
                ignored = self._ignored_links(other_table, existing_configs)
                non_duplicate_mask = [config not in existing_configs for config in other_table["config"]]
                other_table = other_table[non_duplicate_mask] if any(non_duplicate_mask) else other_table[[]]

                if len(other_table) < len(other.schedule if isinstance(other, Scheduler) else other):
                    duplicate_count = len(other.schedule if isinstance(other, Scheduler) else other) - len(other_table)
                    print(f"Warning: Ignoring {duplicate_count} duplicate config(s) when adding schedule")

            # without a duplicate to replace, planned only when a directory or an ignored row links it to the queue
            if plan is None and (hold or ignored) and len(other_table) > 0:
                types = [str(config_type) for config_type in other_table["config_type"]]
                batch = zip(map(str, other_table["config"]), types, other_table["dispatch"])
                memory = self._memory_rows(current_table)
                found, held = self._night_rows(batch, list(memory.values())) if hold else ({}, {})
                if found or ignored:
                    existing = {row["index"]: row for rows in found.values() for row in rows}
                    if ignored:
                        queued = {row["config"]: row for row in sorted(memory.values(), key=lambda row: row["index"])}
                        ignored = {b: (queued[config], links) for b, (config, links) in ignored.items()}
                        # the preprocess parents of a waiting queued science row, for its recount
                        waiting = {
                            row["index"]
                            for row, _ in ignored.values()
                            if row["status"] in (TASK_STATUS_PENDING, TASK_STATUS_READY)
                            and row["config_type"] in (CONFIG_TYPE_SCIENCE, CONFIG_TYPE_MULTI_EPOCH)
                        }
                        held.update(
                            (index, row)
                            for index, row in memory.items()
                            if row["config_type"] == CONFIG_TYPE_PREPROCESS and not waiting.isdisjoint(row["links"])
                        )
                    plan = self._overwrite_plan(
                        existing, other_table, types, offset + 1, hold, held=held, ignored=ignored
                    )
                    for k, index in enumerate(current_table["index"]):
                        if int(index) in plan["links"]:
                            current_table["dependent_idx"][k] = plan["links"][int(index)]
                        if int(index) in plan["recount"]:
                            _, state, readiness = plan["recount"][int(index)]
                            current_table["status"][k], current_table["readiness"][k] = state, readiness
                            current_table["is_ready"][k] = readiness == 100
                    other_table = self._planned_table(other_table, plan)

        # Adjust indices
        if plan is None and len(other_table) > 0:
            other_table["index"] = other_table["index"] + offset + 1
            for i in range(len(other_table)):
                if other_table["dependent_idx"][i]:
                    other_table["dependent_idx"][i] = [idx + offset + 1 for idx in other_table["dependent_idx"][i]]

        # Combine tables
        if len(other_table) > 0:
            if len(current_table) > 0:
                combined_table = vstack([current_table, other_table])
            else:
                combined_table = other_table
        else:
            combined_table = current_table

        self._top_index = max(offset, max(combined_table["index"]) if len(combined_table) > 0 else -1)
        self._schedule = combined_table

        return combined_table

    @staticmethod
    def _memory_rows(table):
        """In-memory rows as the overwrite planner reads them, by index."""
        return {
            int(row["index"]): dict(
                index=int(row["index"]),
                config=str(row["config"]),
                config_type=str(row["config_type"]),
                status=str(row["status"]),
                stashed_from=None,
                readiness=int(row["readiness"]),
                pid=int(row["pid"] or 0),
                dispatch=str(row["dispatch"] or ""),
                process_start=str(row["process_start"] or ""),
                process_end=str(row["process_end"] or ""),
                links=[int(child) for child in (row["dependent_idx"] or [])],
                group_idx=None,
            )
            for row in table
        }

    def __repr__(self):
        return self.status(with_table=True)

    def print_schedule(self):
        self.schedule.pprint_all()

    def status(self, with_table=False):
        schedule = self.schedule
        total_tasks = len(schedule)
        in_ready = len(schedule[schedule["status"] == TASK_STATUS_READY])
        in_pending = len(schedule[schedule["status"] == TASK_STATUS_PENDING])
        in_processing = len(schedule[schedule["status"] == TASK_STATUS_PROCESSING])
        in_completed = len(schedule[schedule["status"] == TASK_STATUS_COMPLETED])
        in_paused = len(schedule[schedule["status"] == TASK_STATUS_PAUSED])
        in_rejected = len(schedule[schedule["status"] == TASK_STATUS_REJECTED])
        is_preprocess = len(schedule[schedule["config_type"] == CONFIG_TYPE_PREPROCESS])
        is_science = len(schedule[schedule["config_type"] == CONFIG_TYPE_SCIENCE])
        is_crossfilter = len(schedule[schedule["config_type"] == CONFIG_TYPE_CROSSFILTER])
        is_failed = len(schedule[schedule["status"] == TASK_STATUS_FAILED])
        if with_table:
            schedule.pprint_all(max_lines=10)
        return (
            f"Scheduler with {total_tasks} (preprocess: {is_preprocess}, science: {is_science}, "
            f"crossfilter: {is_crossfilter}) tasks: "
            f"{in_ready} ready, {in_pending} pending, {in_processing} processing, {in_paused} paused, "
            f"{is_failed} failed, {in_rejected} rejected, and {in_completed} completed"
        )

    @property
    def schedule(self):
        if self.use_system_queue:
            self._check_duplicates()
            return self._get_table_from_db()
        else:
            table = self._schedule
            table.sort(["is_ready", "priority", "readiness"], reverse=True)
            # Check duplicates for in-memory table (log warning but don't raise)
            config = table["config"]
            vals, counts = np.unique(config, return_counts=True)
            dups = vals[counts > 1]
            if len(dups) > 0:
                print(f"Warning: Duplicate configs exist in the schedule: {dups}")
            return table

    def add_schedule(self, other):
        self + other
        return self

    @property
    def has_schedule(self):
        if self.use_system_queue:
            with self._db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM scheduler WHERE status != ?", (TASK_STATUS_COMPLETED,))
                return cursor.fetchone()[0] > 0
        return len(self.schedule[self.schedule["status"] != TASK_STATUS_COMPLETED]) > 0

    def get_next_task(self, scratch_free_gb=None, scratch_total_gb=None):
        """Get the next task to process with priority and concurrency constraints; scratch budget and total bound."""
        if not self.has_schedule:
            return None

        if self.use_system_queue:
            row, cmd = self._get_next_task_db(scratch_free_gb, scratch_total_gb)
            if row is None:
                import subprocess, time

                if time.monotonic() - self._autostash_at >= self.AUTOSTASH_INTERVAL:
                    self._autostash_at = time.monotonic()
                    subprocess.run([f"{SCRIPTS_DIR}/autostash"], check=True)
                return None, None
            else:
                return row, cmd
        else:
            return self._get_next_task_memory()

    def _get_next_task_db(self, scratch_free_gb=None, scratch_total_gb=None):
        """Get next task from database."""
        with self._db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            try:
                extra_sql, extra_params = self._scratch_bound(
                    cursor, self._LOCAL_DISPATCH, scratch_free_gb, scratch_total_gb
                )
                order_sql, order_params = self._scratch_order(scratch_total_gb)
                # A fallback turn must name other hosts explicitly; the unclaimed pool would just re-pick a local one.
                tiers = self._claim_tiers(
                    cursor,
                    self._LOCAL_DISPATCH,
                    extra_sql,
                    extra_params,
                    order_sql=order_sql,
                    order_params=order_params,
                )
                if self._take_foreign_turn():
                    tiers = (self._FOREIGN,) + tiers
                task_index = None
                for affinity in tiers:
                    task_index = self._select_ready_index(
                        cursor,
                        affinity,
                        self._LOCAL_DISPATCH,
                        extra_sql,
                        extra_params,
                        order_sql=order_sql,
                        order_params=order_params,
                    )
                    if task_index is not None:
                        break
                if task_index is None:
                    conn.rollback()
                    return None, None

                process_start = datetime.now().isoformat()
                cursor.execute(
                    "UPDATE scheduler SET status = ?, dispatch = ?, pid = 0, process_start = ?, process_end = ? "
                    'WHERE "index" = ? AND status = ?',
                    (TASK_STATUS_PROCESSING, self._LOCAL_DISPATCH, process_start, "", task_index, TASK_STATUS_READY),
                )
                if cursor.rowcount == 0:
                    conn.rollback()
                    return None, None
                self._claim_group(cursor, task_index, self._LOCAL_DISPATCH)

                cursor.execute(
                    f'SELECT {self._SELECT_COLUMNS} FROM scheduler WHERE "index" = ?',
                    (task_index,),
                )
                row = cursor.fetchone()
                conn.commit()
            except Exception:
                conn.rollback()
                return None, None

        row = self._row_to_dict(row) if row else None
        if row is None:
            return None, None

        # This is dangerous
        # if row["priority"] == 0 and ["-overwrite"] not in row["kwargs"]:
        #     row["kwargs"].append("-overwrite")

        return row, self._generate_command(row["index"], row["kwargs"])

    def _get_next_task_memory(self):
        """Get next task from in-memory schedule."""
        ready_mask = self.schedule["status"] == TASK_STATUS_READY
        ready_tasks = self.schedule[ready_mask]
        if len(ready_tasks) == 0:
            return None, None

        # Enforce preprocess limit
        if self.processing_preprocess >= self.MAX_PREPROCESS:
            ready_tasks = ready_tasks[ready_tasks["config_type"] != CONFIG_TYPE_PREPROCESS]

        # Check for high priority processing
        high_priority_processing = (
            len(
                self.schedule[
                    (self.schedule["status"] == TASK_STATUS_PROCESSING)
                    & (self.schedule["priority"] > self.HIGH_PRIORITY_THRESHOLD)
                ]
            )
            > 0
        )

        if high_priority_processing:
            ready_tasks = ready_tasks[ready_tasks["priority"] > self.HIGH_PRIORITY_THRESHOLD]
        else:
            # Check for TOO processing
            too_processing = (
                len(
                    self.schedule[
                        (self.schedule["status"] == TASK_STATUS_PROCESSING)
                        & (np.char.lower(self.schedule["input_type"].astype(str)) == INPUT_TYPE_TOO.lower())
                    ]
                )
                > 0
            )
            if too_processing:
                ready_tasks = ready_tasks[
                    np.char.lower(ready_tasks["input_type"].astype(str)) == INPUT_TYPE_TOO.lower()
                ]

        if len(ready_tasks) == 0:
            return None, None

        # Get first task (already sorted by _ORDER_BY in schedule property)
        row_dict = {col: ready_tasks[col][0] for col in ready_tasks.colnames}
        task_index = row_dict["index"]

        # Mark as Processing and set process_start
        mask = self._schedule["index"] == task_index

        self._schedule["status"][mask] = TASK_STATUS_PROCESSING
        self._schedule["process_start"][mask] = datetime.now().isoformat()
        self._schedule["process_end"][mask] = ""

        if row_dict.get("config_type") == CONFIG_TYPE_PREPROCESS:
            self.processing_preprocess += 1

        scheduler_kwargs = row_dict["kwargs"]

        if row_dict["priority"] == 0 and ["-overwrite"] not in scheduler_kwargs:
            scheduler_kwargs.append("-overwrite")

        return row_dict, self._generate_command(task_index, scheduler_kwargs)

    @staticmethod
    def _orchestration_stop_reason(return_code) -> str:
        """Why a run ended without reporting an outcome of its own — for the config's log."""
        if isinstance(return_code, int) and return_code < 0:
            try:
                detail = f"killed by {signal.Signals(-return_code).name}"
            except ValueError:
                detail = f"killed by signal {-return_code}"

            if return_code == -signal.SIGTERM:
                detail += " (queue/trigger restart, schedule overwrite, or terminate_scheduler_tasks)"
            elif return_code == -signal.SIGKILL:
                detail += " (OOM killer or a forced kill)"
        else:
            detail = f"exited with return code {return_code}, which no stage produces"

        return (
            f"Marked Failed by the queue daemon: {detail}. Orchestration stop, not a scientific "
            f"verdict — the run was ended from outside and filed no report of its own."
        )

    def requeue_task(self, index, reason=None, timeout=None):
        """Put one unfinished Processing task back in the queue. True when the row changed."""
        return self.requeue_tasks([index], reason=reason, timeout=timeout) == 1

    def requeue_tasks(self, indices, reason=None, timeout=None):
        """
        Put unfinished Processing tasks back in the queue. Returns how many rows changed.

        For tasks cut off before they could report an outcome — a daemon shutdown, a crash.
        Mirrors what `update_process_status` does for dead PIDs, and only touches rows still
        marked Processing so a resolved row is never clobbered.

        One transaction for the whole set: called from `stop_processing`, where a per-row
        write could block on `DB_BUSY_TIMEOUT` each time and blow through systemd's
        `TimeoutStopSec` — which would get the daemon SIGKILLed mid-cleanup and strand the
        very rows it came to rescue. `timeout` bounds that wait; shutdown passes a short one.

        Notes are written after the commit, never while holding the write lock: they land on
        NFS, so a slow mount must not extend the transaction. If the process dies between the
        two, the rows are still correct and only the notes are missing.
        """
        indices = [int(index) for index in np.atleast_1d(indices) if index is not None]
        if not indices:
            return 0

        configs = []

        if self.use_system_queue:
            placeholders = ",".join("?" * len(indices))
            with self._db_connection(timeout=timeout) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    f'SELECT config FROM scheduler WHERE "index" IN ({placeholders}) AND status = ? '
                    f"AND {self._LOCAL_TASK_FILTER}",
                    (*indices, TASK_STATUS_PROCESSING),
                )
                configs = [row[0] for row in cursor.fetchall()]
                if not configs:
                    return 0

                cursor.execute(
                    f"UPDATE scheduler SET status = ?, pid = 0, process_start = ? "
                    f'WHERE "index" IN ({placeholders}) AND status = ? AND {self._LOCAL_TASK_FILTER}',
                    (TASK_STATUS_READY, "", *indices, TASK_STATUS_PROCESSING),
                )
                changed = cursor.rowcount
                conn.commit()
        else:
            changed = 0
            for index in indices:
                mask = self._schedule["index"] == index
                if len(self._schedule[mask]) == 0 or self._schedule["status"][mask][0] != TASK_STATUS_PROCESSING:
                    continue

                configs.append(self._schedule["config"][mask][0])
                self._schedule["status"][mask] = TASK_STATUS_READY
                self._schedule["pid"][mask] = 0
                self._schedule["process_start"][mask] = ""
                changed += 1

        if reason:
            for config in configs:
                log_orchestration_stop(config, reason)

        return changed

    @staticmethod
    def _deferred_kwargs(kwargs) -> list:
        """Deferred-row kwargs: -processes from the first coadd on, every other flag (including -overwrite) kept."""
        kwargs = list(kwargs or [])
        processes, rest, i = None, [], 0
        while i < len(kwargs):
            if kwargs[i] == "-processes":
                j = i + 1
                while j < len(kwargs) and not str(kwargs[j]).startswith("-"):
                    j += 1
                processes, i = kwargs[i + 1 : j], j
                continue
            rest.append(kwargs[i])
            i += 1
        coadd = COADD_SPEC.name
        source = processes if processes and coadd in processes else DEFAULT_SCIDATA_PROCESSES
        return rest + ["-processes", *source[source.index(coadd) :]]

    def mark_done(self, index, return_code=True, timeout=None, pid=None):
        if self.use_system_queue:
            self._mark_done_db(index, return_code, timeout=timeout, pid=pid)
        else:
            self._mark_done_memory(index, return_code, pid=pid)

    def _mark_done_db(self, index, return_code=True, timeout=None, pid=None):
        orchestration_note = None
        with self._db_connection(timeout=timeout) as conn:
            cursor = conn.cursor()
            # lock before the read: an overwrite submission cannot re-point dependent_idx under this completion
            cursor.execute("BEGIN IMMEDIATE")
            # Check if task is already marked as done to prevent duplicate processing
            cursor.execute(
                'SELECT status, dependent_idx, config_type, config, kwargs, pid FROM scheduler WHERE "index" = ?',
                (index,),
            )
            row = cursor.fetchone()
            if not row:
                return

            current_status, dependent_idx_json, config_type, config, kwargs_raw, row_pid = row
            # If already marked as done, skip to prevent duplicate increments
            if current_status in (TASK_STATUS_COMPLETED, TASK_STATUS_FAILED, TASK_STATUS_REJECTED):
                return
            # no report closes a row another process now holds
            if pid and row_pid and int(pid) != int(row_pid):
                return
            # a killed run's report leaves a Paused row paused and only clears its pid
            if current_status == TASK_STATUS_PAUSED and return_code not in (
                SUCCESS_RETURN_CODE,
                FAILURE_RETURN_CODE,
                EMPTY_INPUT_AFTER_SANITY_REJECTION_RETURN_CODE,
            ):
                cursor.execute(
                    'UPDATE scheduler SET pid = 0 WHERE "index" = ? AND status = ?', (index, TASK_STATUS_PAUSED)
                )
                conn.commit()
                return
            # stashed while it ran (stash_tasks include_processing): the end of the run only clears its pid
            if current_status == TASK_STATUS_STASHED:
                cursor.execute(
                    'UPDATE scheduler SET pid = 0 WHERE "index" = ? AND status = ?', (index, TASK_STATUS_STASHED)
                )
                conn.commit()
                return

            dependent_indices = json.loads(dependent_idx_json) if dependent_idx_json else []
            process_end = datetime.now().isoformat()

            # the WHERE's done-status guard is a compare-and-swap: one of two racing mark_done calls wins and promotes
            done_guard = " AND status NOT IN (?, ?, ?, ?)"
            done_states = (TASK_STATUS_COMPLETED, TASK_STATUS_FAILED, TASK_STATUS_REJECTED, TASK_STATUS_STASHED)
            if return_code == SUCCESS_RETURN_CODE:

                cursor.execute(
                    "UPDATE scheduler SET status = ?, pid = 0, " 'process_end = ? WHERE "index" = ?' + done_guard,
                    (TASK_STATUS_COMPLETED, process_end, index, *done_states),
                )
            elif return_code == FAILURE_RETURN_CODE:

                cursor.execute(
                    "UPDATE scheduler SET status = ?, readiness = ?, is_ready = ?, pid = 0, "
                    'process_end = ? WHERE "index" = ?' + done_guard,
                    (TASK_STATUS_FAILED, 0, 0, process_end, index, *done_states),
                )
            elif return_code == EMPTY_INPUT_AFTER_SANITY_REJECTION_RETURN_CODE:
                process_end = datetime.now().isoformat()
                cursor.execute(
                    "UPDATE scheduler SET status = ?, pid = 0, " 'process_end = ? WHERE "index" = ?' + done_guard,
                    (TASK_STATUS_REJECTED, process_end, index, *done_states),
                )
            elif return_code == DEFERRED_RETURN_CODE:
                # not an outcome: Processing only (a repeat no-ops), no dependents, a grouped row keeps its group's host
                cursor.execute(
                    "UPDATE scheduler SET status = ?, readiness = MAX(readiness - 1, 1), pid = 0, process_start = ?, "
                    "process_end = ?, kwargs = ?, dispatch = CASE WHEN group_idx IS NULL THEN ? ELSE dispatch END "
                    'WHERE "index" = ? AND status = ?',
                    (
                        TASK_STATUS_READY,
                        "",
                        "",
                        str(self._deferred_kwargs(self._parse_kwargs(kwargs_raw))),
                        self._UNCLAIMED,
                        index,
                        TASK_STATUS_PROCESSING,
                    ),
                )
                conn.commit()
                return
            else:
                # The run never reported for itself: killed by a signal (systemd stop, OOM
                # killer) or an exit code no stage produces. Orchestration, not science —
                # fail it here, because leaving it Processing strands the row forever.
                cursor.execute(
                    "UPDATE scheduler SET status = ?, readiness = ?, is_ready = ?, pid = 0, "
                    'process_end = ? WHERE "index" = ?' + done_guard,
                    (TASK_STATUS_FAILED, 0, 0, process_end, index, *done_states),
                )
                if cursor.rowcount:
                    orchestration_note = self._orchestration_stop_reason(return_code)

            # Cross-filter rows wait for successful or sanity-rejected science parents.
            if cursor.rowcount:
                for dep_idx in dependent_indices:
                    cursor.execute(
                        'SELECT readiness, config_type, status FROM scheduler WHERE "index" = ? '
                        "AND (status = ? OR (status = ? AND stashed_from = ?))",
                        (dep_idx, TASK_STATUS_PENDING, TASK_STATUS_STASHED, TASK_STATUS_PENDING),
                    )
                    dep_row = cursor.fetchone()
                    if dep_row:
                        if dep_row[1] == CONFIG_TYPE_CROSSFILTER and return_code not in (
                            SUCCESS_RETURN_CODE,
                            EMPTY_INPUT_AFTER_SANITY_REJECTION_RETURN_CODE,
                        ):
                            continue
                        # a named-stashed dependent keeps counting its parents in the status revive_stash restores
                        state = "status" if dep_row[2] == TASK_STATUS_PENDING else "stashed_from"
                        new_readiness = dep_row[0] + 1

                        if new_readiness > 100:
                            new_readiness = 100

                        if new_readiness == 100:
                            cursor.execute(
                                f"UPDATE scheduler SET readiness = ?, {state} = ?, is_ready = ? "
                                f'WHERE "index" = ? AND {state} = ?',
                                (new_readiness, TASK_STATUS_READY, 1, dep_idx, TASK_STATUS_PENDING),
                            )
                        else:
                            cursor.execute(
                                f'UPDATE scheduler SET readiness = ? WHERE "index" = ? AND {state} = ?',
                                (new_readiness, dep_idx, TASK_STATUS_PENDING),
                            )

            conn.commit()

        # Only after the transaction is closed: this writes to a config log on NFS, and doing
        # it inside the transaction once held the write lock open indefinitely and wedged the
        # daemon. Nothing that touches a filesystem belongs above this line.
        if orchestration_note:
            log_orchestration_stop(config, orchestration_note)

    def _mark_done_memory(self, task_index, return_code=True, pid=None):
        mask = self._schedule["index"] == task_index
        if len(self._schedule[mask]) == 0:
            return

        # Check if already marked as done to prevent duplicate processing
        row_dict = {col: self._schedule[col][mask][0] for col in self._schedule.colnames}
        current_status = row_dict["status"]

        if current_status in (TASK_STATUS_COMPLETED, TASK_STATUS_FAILED, TASK_STATUS_REJECTED):
            return
        if return_code == DEFERRED_RETURN_CODE and current_status != TASK_STATUS_PROCESSING:
            return

        # Get task info
        config_type = row_dict["config_type"]
        dependent_indices = row_dict["dependent_idx"]

        if config_type == CONFIG_TYPE_PREPROCESS:
            self.processing_preprocess -= 1
            if self.processing_preprocess < 0:
                self.processing_preprocess = 0

        # no report closes a row another process now holds
        if pid and int(row_dict["pid"] or 0) not in (int(pid), 0):
            return
        if current_status == TASK_STATUS_STASHED:
            self._schedule["pid"][mask] = 0
            return

        if return_code == SUCCESS_RETURN_CODE:
            self._schedule["status"][mask] = TASK_STATUS_COMPLETED
            self._schedule["pid"][mask] = 0
            self._schedule["process_end"][mask] = datetime.now().isoformat()
        elif return_code == EMPTY_INPUT_AFTER_SANITY_REJECTION_RETURN_CODE:
            self._schedule["status"][mask] = TASK_STATUS_REJECTED
            self._schedule["pid"][mask] = 0
            self._schedule["process_end"][mask] = datetime.now().isoformat()
        elif return_code == DEFERRED_RETURN_CODE:
            row = np.flatnonzero(mask)[0]
            self._schedule["status"][row] = TASK_STATUS_READY
            self._schedule["readiness"][row] = max(int(row_dict["readiness"]) - 1, 1)
            self._schedule["pid"][row] = 0
            self._schedule["process_start"][row] = ""
            self._schedule["process_end"][row] = ""
            self._schedule["dispatch"][row] = self._UNCLAIMED
            self._schedule["kwargs"][row] = self._deferred_kwargs(row_dict["kwargs"])
            return
        else:
            # a killed run's report leaves a Paused row paused and only clears its pid
            if current_status == TASK_STATUS_PAUSED and return_code != FAILURE_RETURN_CODE:
                self._schedule["pid"][mask] = 0
                return
            # Check if this is a retry (priority is already 0)
            self._schedule["pid"][mask] = 0
            self._schedule["status"][mask] = TASK_STATUS_FAILED
            self._schedule["readiness"][mask] = 0
            self._schedule["is_ready"][mask] = False
            self._schedule["process_end"][mask] = datetime.now().isoformat()

            if return_code not in (
                SUCCESS_RETURN_CODE,
                FAILURE_RETURN_CODE,
                EMPTY_INPUT_AFTER_SANITY_REJECTION_RETURN_CODE,
            ):
                log_orchestration_stop(row_dict["config"], self._orchestration_stop_reason(return_code))

        # Cross-filter rows wait for successful or sanity-rejected science parents.
        for dep_idx in dependent_indices:
            dep_mask = (self._schedule["index"] == dep_idx) & (self._schedule["status"] == TASK_STATUS_PENDING)
            if not dep_mask.any():
                continue
            dep_type = self._schedule["config_type"][dep_mask][0]
            if dep_type == CONFIG_TYPE_CROSSFILTER and return_code not in (
                SUCCESS_RETURN_CODE,
                EMPTY_INPUT_AFTER_SANITY_REJECTION_RETURN_CODE,
            ):
                continue
            self._schedule["readiness"][dep_mask] += 1

            if self._schedule["readiness"][dep_mask] >= 100:
                self._schedule["readiness"][dep_mask] = 100
                self._schedule["status"][dep_mask] = TASK_STATUS_READY
                self._schedule["is_ready"][dep_mask] = True

    def list_of_ready_tasks(self):
        if self.use_system_queue:
            with self._db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(f"SELECT {self._SELECT_COLUMNS} FROM scheduler WHERE is_ready = 1 {self._ORDER_BY}")
                return self._rows_to_table(cursor.fetchall())
        return self.schedule[self.schedule["is_ready"]]

    def set_pid(self, index, pid):
        if self.use_system_queue:
            with self._db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('UPDATE scheduler SET pid = ? WHERE "index" = ?', (pid, index))
                conn.commit()
        else:
            self._schedule["pid"][self._schedule["index"] == index] = pid

    @staticmethod
    def _worker_claim_filter(config_types):
        """
        A worker's claim restrictions as SQL, and whether it may enter a crossfilter group (it must run the white).

        ToO tasks stay on the origin host: they read and write TOO_DB_PATH, which lives under /var/db there and
        is not shared with workers, so every ToO task a worker claimed failed while opening it.
        """
        too_sql, too_params = " AND LOWER(input_type) != ?", (INPUT_TYPE_TOO.lower(),)
        if not config_types:
            return too_sql, too_params, True
        extra_sql = f" AND config_type IN ({','.join('?' for _ in config_types)})" + too_sql
        return extra_sql, tuple(config_types) + too_params, CONFIG_TYPE_CROSSFILTER in config_types

    def claim_next_dispatch_task(self, server_name, config_types=None, scratch_free_gb=None, scratch_total_gb=None):
        """
        Claim one Ready task for a worker host.

        ``config_types``: restrict to these config_type values, for a worker that cannot run
        every kind of task (a GPU-less host must never claim preprocess or coadd work).

        Marks the row Processing, sets ``dispatch`` to ``server_name``, and leaves
        ``pid`` at 0 until :meth:`set_dispatch_pid` is called.

        Returns:
            dict | None: Task row from the origin scheduler DB, or None if nothing to claim.
        """
        if not self.use_system_queue:
            raise RuntimeError("claim_next_dispatch_task requires use_system_queue=True")

        server_name = str(server_name).strip()
        if not server_name:
            raise ValueError("server_name must be non-empty")

        with self._db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            try:
                extra_sql, extra_params, enter_groups = self._worker_claim_filter(config_types)
                bound_sql, bound_params = self._scratch_bound(cursor, server_name, scratch_free_gb, scratch_total_gb)
                extra_sql, extra_params = extra_sql + bound_sql, extra_params + bound_params
                order_sql, order_params = self._scratch_order(scratch_total_gb)
                task_index = None
                for affinity in self._claim_tiers(
                    cursor, server_name, extra_sql, extra_params, enter_groups, order_sql, order_params
                ):
                    task_index = self._select_ready_index(
                        cursor, affinity, server_name, extra_sql, extra_params, enter_groups, order_sql, order_params
                    )
                    if task_index is not None:
                        break
                if task_index is None:
                    conn.rollback()
                    return None

                process_start = datetime.now().isoformat()
                cursor.execute(
                    "UPDATE scheduler SET status = ?, dispatch = ?, pid = 0, process_start = ?, process_end = ? "
                    'WHERE "index" = ? AND status = ?',
                    (TASK_STATUS_PROCESSING, server_name, process_start, "", task_index, TASK_STATUS_READY),
                )
                if cursor.rowcount == 0:
                    conn.rollback()
                    return None
                self._claim_group(cursor, task_index, server_name)

                cursor.execute(
                    f'SELECT {self._SELECT_COLUMNS} FROM scheduler WHERE "index" = ?',
                    (task_index,),
                )
                row = cursor.fetchone()
                conn.commit()
            except Exception:
                conn.rollback()
                return None

        return self._row_to_dict(row) if row else None

    def claim_next_dispatch_tasks(
        self, server_name, config_types=None, count=1, scratch_free_gb=None, scratch_total_gb=None
    ):
        """Claim up to `count` Ready tasks for a worker host in ONE transaction; same gates as the single claim."""
        if not self.use_system_queue:
            raise RuntimeError("claim_next_dispatch_tasks requires use_system_queue=True")

        server_name = str(server_name).strip()
        if not server_name:
            raise ValueError("server_name must be non-empty")
        count = max(0, int(count))
        if count == 0:
            return []

        claimed = []
        with self._db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            try:
                filter_sql, filter_params, enter_groups = self._worker_claim_filter(config_types)
                order_sql, order_params = self._scratch_order(scratch_total_gb)
                while len(claimed) < count:
                    bound_sql, bound_params = self._scratch_bound(
                        cursor, server_name, scratch_free_gb, scratch_total_gb
                    )
                    extra_sql, extra_params = filter_sql + bound_sql, filter_params + bound_params
                    task_index = None
                    for affinity in self._claim_tiers(
                        cursor, server_name, extra_sql, extra_params, enter_groups, order_sql, order_params
                    ):
                        task_index = self._select_ready_index(
                            cursor,
                            affinity,
                            server_name,
                            extra_sql,
                            extra_params,
                            enter_groups,
                            order_sql,
                            order_params,
                        )
                        if task_index is not None:
                            break
                    if task_index is None:
                        break

                    process_start = datetime.now().isoformat()
                    cursor.execute(
                        "UPDATE scheduler SET status = ?, dispatch = ?, pid = 0, process_start = ?, process_end = ? "
                        'WHERE "index" = ? AND status = ?',
                        (TASK_STATUS_PROCESSING, server_name, process_start, "", task_index, TASK_STATUS_READY),
                    )
                    if cursor.rowcount == 0:
                        break
                    self._claim_group(cursor, task_index, server_name)
                    cursor.execute(
                        f'SELECT {self._SELECT_COLUMNS} FROM scheduler WHERE "index" = ?',
                        (task_index,),
                    )
                    row = cursor.fetchone()
                    if row is None:
                        break
                    claimed.append(self._row_to_dict(row))
                conn.commit()
            except Exception:
                conn.rollback()
                return []

        return claimed

    def set_dispatch_pid(self, index, server_name, pid, process_start=None):
        """
        Record the worker PID reported by a worker host for a borrowed task.

        Returns:
            bool: True when the row was updated.
        """
        if not self.use_system_queue:
            raise RuntimeError("set_dispatch_pid requires use_system_queue=True")

        with self._db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                'UPDATE scheduler SET pid = ? WHERE "index" = ? AND dispatch = ? AND status = ? '
                "AND (? IS NULL OR process_start = ?)",
                (int(pid), int(index), str(server_name), TASK_STATUS_PROCESSING, process_start, process_start),
            )
            updated = cursor.rowcount > 0
            conn.commit()
        return updated

    def release_dispatch_task(self, index, server_name, process_start=None):
        """
        Return a borrowed task to Ready on the origin scheduler without completing it.

        Returns:
            bool: True when the row was updated.
        """
        if not self.use_system_queue:
            raise RuntimeError("release_dispatch_task requires use_system_queue=True")

        with self._db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE scheduler SET status = ?, pid = 0, process_start = ?, process_end = ? "
                'WHERE "index" = ? AND dispatch = ? AND status = ? AND (? IS NULL OR process_start = ?)',
                (
                    TASK_STATUS_READY,
                    "",
                    "",
                    int(index),
                    str(server_name),
                    TASK_STATUS_PROCESSING,
                    process_start,
                    process_start,
                ),
            )
            updated = cursor.rowcount > 0
            conn.commit()
        return updated

    def unstarted_dispatch_tasks(self, server_name):
        """Processing rows of a worker host with no pid on record."""
        if not self.use_system_queue:
            raise RuntimeError("unstarted_dispatch_tasks requires use_system_queue=True")

        with self._db_connection() as conn:
            rows = conn.execute(
                'SELECT "index", config, process_start FROM scheduler WHERE status = ? AND dispatch = ? AND pid = 0',
                (TASK_STATUS_PROCESSING, str(server_name)),
            ).fetchall()
        return [dict(row) for row in rows]

    def release_unstarted_dispatch_tasks(self, server_name, claims):
        """Unstarted claims, as (index, process_start), back to Ready; returns the released indices."""
        if not self.use_system_queue:
            raise RuntimeError("release_unstarted_dispatch_tasks requires use_system_queue=True")

        released = []
        with self._db_connection() as conn:
            for index, process_start in claims:
                # process_start names the claim: a late RPC must not touch a row claimed again since
                cursor = conn.execute(
                    "UPDATE scheduler SET status = ?, process_start = ?, process_end = ? "
                    'WHERE "index" = ? AND dispatch = ? AND status = ? AND pid = 0 AND process_start = ?',
                    (TASK_STATUS_READY, "", "", int(index), str(server_name), TASK_STATUS_PROCESSING, process_start),
                )
                if cursor.rowcount:
                    released.append(int(index))
            conn.commit()
        return released

    def is_all_done(self):
        if self.use_system_queue:
            with self._db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT COUNT(*) FROM scheduler WHERE status NOT IN (?, ?, ?)",
                    (TASK_STATUS_COMPLETED, TASK_STATUS_FAILED, TASK_STATUS_REJECTED),
                )
                return cursor.fetchone()[0] == 0
        else:
            done = self.schedule[
                np.isin(self.schedule["status"], (TASK_STATUS_COMPLETED, TASK_STATUS_FAILED, TASK_STATUS_REJECTED))
            ]
            return len(done) == len(self.schedule)

    def rerun_failed_tasks(self, overwrite=False, dates=None):
        """
        Rerun failed tasks by changing their status to Ready with readiness 100.

        Returns:
            int: Number of tasks that were updated

        Parameters:
            overwrite (bool): If True, add '-overwrite' to each row's kwargs so reruns overwrite
                existing outputs; the row's other kwargs (e.g. a cascade sweep's
                -master_frame_only -calib_types ...) are preserved either way.
            dates (str | Iterable[str] | None): If given, only rerun failed tasks whose config
                path contains one of these date strings (e.g. "2025-04-30" or
                ["2025-04-30", "2025-05-01"]). If None or empty, all failed tasks are rerun.
        """
        if dates is None:
            date_list = []
        elif isinstance(dates, str):
            date_list = [d.strip() for d in dates.split(",") if d.strip()]
        else:
            date_list = [str(d).strip() for d in dates if str(d).strip()]

        if self.use_system_queue:
            with self._db_connection() as conn:
                cursor = conn.cursor()
                if date_list:
                    like_clause = " OR ".join(["config LIKE ?"] * len(date_list))
                    cursor.execute(
                        f'SELECT "index", kwargs FROM scheduler WHERE status = ? AND ({like_clause})',
                        (TASK_STATUS_FAILED, *(f"%{d}%" for d in date_list)),
                    )
                else:
                    cursor.execute('SELECT "index", kwargs FROM scheduler WHERE status = ?', (TASK_STATUS_FAILED,))
                rows = cursor.fetchall()
                for index, row_kwargs in rows:
                    retry_kwargs = str(self._retry_kwargs(row_kwargs, overwrite))
                    cursor.execute(
                        """UPDATE scheduler
                           SET status = ?, priority = ?, readiness = ?, is_ready = ?, pid = 0,
                               process_start = ?, process_end = ?, input_type = ?, kwargs = ?
                           WHERE "index" = ?""",
                        (TASK_STATUS_READY, 0, 100, 1, "", "", INPUT_TYPE_REPROCESS, retry_kwargs, index),
                    )
                conn.commit()
                return len(rows)
        else:
            mask = self._schedule["status"] == TASK_STATUS_FAILED
            if date_list:
                configs = self._schedule["config"]
                date_mask = np.array(
                    [any(d in str(c) for d in date_list) for c in configs],
                    dtype=bool,
                )
                mask = mask & date_mask
            count = int(np.sum(mask))
            if count > 0:
                for idx in np.where(mask)[0]:
                    self._schedule["kwargs"][idx] = self._retry_kwargs(self._schedule["kwargs"][idx], overwrite)
                self._schedule["status"][mask] = TASK_STATUS_READY
                self._schedule["priority"][mask] = 1
                self._schedule["readiness"][mask] = 100
                self._schedule["is_ready"][mask] = True
                self._schedule["pid"][mask] = 0
                self._schedule["process_start"][mask] = ""
                self._schedule["process_end"][mask] = ""
                self._schedule["input_type"][mask] = INPUT_TYPE_REPROCESS
            return count

    @staticmethod
    def _retry_kwargs(kwargs, overwrite):
        """A failed row keeps its kwargs on retry; '-overwrite' only when requested."""
        if isinstance(kwargs, str):
            try:
                kwargs = json.loads(kwargs.replace("'", '"'))
            except (ValueError, TypeError):
                kwargs = []
        retry = [k for k in (kwargs or []) if k != "-overwrite"]
        if overwrite:
            retry.append("-overwrite")
        return retry

    def clear_schedule(self, all=False):
        import signal

        if self.use_system_queue:
            with self._db_connection() as conn:
                cursor = conn.cursor()
                # Get completed tasks to save before deleting
                if all:
                    cursor.execute(f"SELECT {self._SELECT_COLUMNS} FROM scheduler")
                else:
                    cursor.execute(
                        f"SELECT {self._SELECT_COLUMNS} FROM scheduler WHERE status IN (?, ?)",
                        (TASK_STATUS_COMPLETED, TASK_STATUS_REJECTED),
                    )

                completed_rows = cursor.fetchall()

                # Save completed tasks to file if any exist
                if completed_rows:
                    completed_table = self._rows_to_table(completed_rows)
                    self._save_completed_to_file(completed_table)

                # Get PIDs of tasks to be cleared before deleting
                if all:
                    cursor.execute(f"SELECT pid FROM scheduler WHERE pid IS NOT NULL AND {self._LOCAL_TASK_FILTER}")
                else:
                    cursor.execute(
                        f"SELECT pid FROM scheduler WHERE status IN (?, ?) AND pid IS NOT NULL AND {self._LOCAL_TASK_FILTER}",
                        (TASK_STATUS_COMPLETED, TASK_STATUS_REJECTED),
                    )

                pids_to_kill = [row[0] for row in cursor.fetchall() if row[0] is not None]

                # Kill processes with those PIDs
                for pid in pids_to_kill:
                    try:
                        if pid != 0:
                            os.kill(pid, signal.SIGTERM)
                    except ProcessLookupError:
                        # Process already dead, ignore
                        pass
                    except PermissionError:
                        # No permission to kill, log but continue
                        pass
                    except Exception as e:
                        # Other error, log but continue
                        pass

                # Now delete the schedules
                if all:
                    cursor.execute("DELETE FROM scheduler")
                else:
                    cursor.execute(
                        "DELETE FROM scheduler WHERE status IN (?, ?)", (TASK_STATUS_COMPLETED, TASK_STATUS_REJECTED)
                    )
                conn.commit()
        else:
            # For in-memory schedule, kill PIDs before clearing
            if all:
                schedule_to_clear = self._schedule
            else:
                schedule_to_clear = self._schedule[
                    np.isin(self._schedule["status"], (TASK_STATUS_COMPLETED, TASK_STATUS_REJECTED))
                ]

            # Save completed tasks to file if any exist
            if len(schedule_to_clear) > 0:
                if all:
                    self._save_completed_to_file(self._schedule)
                else:
                    self._save_completed_to_file(schedule_to_clear)

            # Kill processes with PIDs
            import signal

            if "pid" in schedule_to_clear.colnames:
                for pid in schedule_to_clear["pid"]:
                    if pid != 0:
                        try:
                            os.kill(int(pid), signal.SIGTERM)
                        except (ProcessLookupError, PermissionError, ValueError, TypeError):
                            # Process already dead, no permission, or invalid PID, ignore
                            pass

            # Now clear the schedule
            self._schedule = (
                self._empty_schedule
                if all
                else self._schedule[~np.isin(self._schedule["status"], (TASK_STATUS_COMPLETED, TASK_STATUS_REJECTED))]
            )

    def _save_completed_to_file(self, table):
        """Save completed tasks table to /var/db/{date}.npy as astropy Table.
        If file exists, combine/append with existing data."""
        try:
            db_dir = os.path.dirname(self._db_path)
            date_str = datetime.now().strftime("%Y-%m-%d")
            file_path = os.path.join(db_dir, f"{date_str}.npy")

            # Normalize dependent_idx column to 1D object array for vstack compatibility
            def normalize_dependent_idx(tbl):
                if "dependent_idx" in tbl.colnames:
                    dep_idx_vals = tbl["dependent_idx"]
                    tbl.remove_column("dependent_idx")
                    dep_idx = [
                        (
                            list(val.flatten())
                            if isinstance(val, np.ndarray) and val.ndim > 1
                            else (list(val) if isinstance(val, (list, np.ndarray)) and len(val) > 0 else [])
                        )
                        for val in dep_idx_vals
                    ]
                    dep_idx_arr = np.empty(len(dep_idx), dtype=object)
                    dep_idx_arr[:] = dep_idx
                    tbl["dependent_idx"] = dep_idx_arr
                return tbl

            table = normalize_dependent_idx(table.copy())

            if os.path.exists(file_path):
                existing_table = normalize_dependent_idx(Table(np.load(file_path, allow_pickle=True)))
                combined_table = vstack([existing_table, table]) if len(existing_table) > 0 else table
            else:
                combined_table = table

            np.save(file_path, combined_table)
        except Exception as e:
            print(f"Warning: Failed to save completed tasks to file: {e}")
            np.save(file_path.replace(".npy", "_error.npy"), table, allow_pickle=True)

    def _generate_command(self, index, scheduler_kwargs, **kwargs):

        if self.use_system_queue:
            with self._db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('SELECT config, config_type, input_type FROM scheduler WHERE "index" = ?', (index,))
                row = cursor.fetchone()
                if not row:
                    raise ValueError(f"Task with index {index} not found")
                config, config_type, input_type = row
        else:
            # Find task by index in schedule
            mask = self._schedule["index"] == index
            if len(self._schedule[mask]) == 0:
                raise ValueError(f"Task with index {index} not found")
            config = self._schedule["config"][mask][0]
            config_type = self._schedule["config_type"][mask][0]
            input_type = self._schedule["input_type"][mask][0]

        return self.build_command(config, config_type, input_type, scheduler_kwargs)

    @staticmethod
    def build_command(config, config_type, input_type, scheduler_kwargs):
        """Reduction command line for one row; SCRIPTS_DIR is the CALLING host's, so a worker builds its own."""
        is_too = str(input_type).lower() == INPUT_TYPE_TOO.lower() or "_ToO_" in config

        if config_type == CONFIG_TYPE_PREPROCESS:
            cmd = [f"{SCRIPTS_DIR}/preprocess", "-config", config, "-make_plots"]
        elif config_type in (CONFIG_TYPE_SCIENCE, CONFIG_TYPE_MULTI_EPOCH):
            cmd = [f"{SCRIPTS_DIR}/data_reduction", "-config", config]
        elif config_type == CONFIG_TYPE_CROSSFILTER:
            cmd = [f"{SCRIPTS_DIR}/crossfilter", "-config", config]
        elif config_type == CONFIG_TYPE_DEBUG:
            return [f"{SCRIPTS_DIR}/debug", "-config", config]
        else:
            raise ValueError(f"Invalid systemd queue config_type: {config_type}")

        if input_type:
            cmd.extend(["-input_type", str(input_type)])
        if is_too:
            cmd.append("-is_too")
        cmd.extend(scheduler_kwargs)
        return cmd

    def _get_table_from_db(self):
        """Create astropy Table from SQLite database."""
        with self._db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"SELECT {self._SELECT_COLUMNS} FROM scheduler {self._ORDER_BY}")
            return self._rows_to_table(cursor.fetchall())

    def _save_table_to_db(self, table, link_crossfilter=True, crossfilter_affinity=True):
        """Save astropy Table to SQLite database. If data exists, append instead of overwriting."""
        self.skipped_duplicates = []
        # Check if table is empty
        if len(table) == 0:
            print("Warning: Attempted to save empty schedule to database")
            return

        # before the write lock: a multi-epoch row reads its yml
        derived = dict(zip(map(str, table["config"]), self._derive_columns(table["config"], table["config_type"])))
        plan, ignored = None, {}
        with self._db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")

            # Check if there's existing data
            cursor.execute("SELECT COUNT(*) FROM scheduler")
            existing_count = cursor.fetchone()[0]
            # above every index ever handed out, so a cleared or replaced index is never reused
            watermark = cursor.execute("PRAGMA user_version").fetchone()[0]
            top = cursor.execute('SELECT COALESCE(MAX("index"), -1) FROM scheduler').fetchone()[0]
            offset = max(top, watermark) + 1 if existing_count or watermark else 0

            if existing_count > 0 or watermark:
                # Load existing table to get max index and existing configs
                existing_table = cursor.execute('SELECT "index", config FROM scheduler').fetchall()

                # Get set of existing configs to filter duplicates
                existing_configs = {row["config"] for row in existing_table}

                # Filter out rows with duplicate configs
                overwrite_schedule = self.overwrite_schedule

                new_table = table.copy()
                # Create mask for non-duplicate rows

                if overwrite_schedule:
                    duplicate_mask = [config in existing_configs for config in new_table["config"]]

                    # Delete existing rows with duplicate configs from database
                    if any(duplicate_mask):
                        rows = cursor.execute(
                            'SELECT "index", config, config_type, status, stashed_from, readiness, pid, '
                            "COALESCE(dispatch, '') AS dispatch, COALESCE(process_start, '') AS process_start, "
                            "COALESCE(process_end, '') AS process_end, dependent_idx, group_idx FROM scheduler"
                        ).fetchall()
                        plan = self._overwrite_plan(
                            {row["index"]: dict(row, links=json.loads(row["dependent_idx"] or "[]")) for row in rows},
                            new_table,
                            [derived[str(config)][0] for config in new_table["config"]],
                            offset,
                            link_crossfilter,
                            watermark=watermark,
                            affinity=crossfilter_affinity,
                        )
                        cursor.execute(
                            'DELETE FROM scheduler WHERE "index" IN (SELECT value FROM json_each(?))',
                            (json.dumps(plan["delete"]),),
                        )
                        cursor.executemany(
                            'UPDATE scheduler SET dependent_idx = ? WHERE "index" = ?',
                            [(json.dumps(links) if links else None, index) for index, links in plan["links"].items()],
                        )
                        cursor.executemany(
                            "UPDATE scheduler SET group_idx = ? WHERE group_idx = ?",
                            [(new, old) for old, new in plan["groups"].items()],
                        )
                        for index, (field, state, readiness) in plan["recount"].items():
                            cursor.execute(
                                f'UPDATE scheduler SET readiness = ?, is_ready = ?, {field} = ? WHERE "index" = ?',
                                (readiness, int(readiness == 100), state, index),
                            )

                        # Update existing_table to reflect deleted rows for index calculation
                        new_table = self._planned_table(new_table, plan)

                        get_high_level_task_logger(__name__).info(
                            "Replaced %d existing schedule(s) with new ones", plan["replaced"]
                        )

                    # Use all new rows (replacing existing ones)
                    filtered_table = new_table

                else:
                    ignored = self._ignored_links(new_table, existing_configs)
                    non_duplicate_mask = [config not in existing_configs for config in new_table["config"]]
                    filtered_table = (
                        new_table[non_duplicate_mask] if any(non_duplicate_mask) else new_table[[]]
                    )  # Empty table if all duplicates

                    if len(filtered_table) < len(new_table):
                        duplicate_count = len(new_table) - len(filtered_table)
                        print(f"Warning: Ignoring {duplicate_count} duplicate config(s) when adding schedule")

                # without a duplicate to replace, planned only when a directory or an ignored row links it to the queue
                if plan is None and (link_crossfilter or ignored) and len(filtered_table) > 0:
                    types = [derived[str(config)][0] for config in filtered_table["config"]]
                    batch = zip(map(str, filtered_table["config"]), types, filtered_table["dispatch"])
                    found, held = self._night_rows(batch, cursor=cursor) if link_crossfilter else ({}, {})
                    if found or ignored:
                        existing = {row["index"]: row for rows in found.values() for row in rows}
                        if ignored:
                            queued = {
                                row["config"]: dict(row, links=json.loads(row["dependent_idx"] or "[]"))
                                for row in cursor.execute(
                                    'SELECT "index", config, config_type, status, stashed_from, readiness, group_idx, '
                                    "dependent_idx FROM scheduler WHERE config IN (SELECT value FROM json_each(?)) "
                                    'ORDER BY "index"',
                                    (json.dumps(sorted({config for config, _ in ignored.values()})),),
                                )
                            }
                            ignored = {b: (queued[config], links) for b, (config, links) in ignored.items()}
                            # the open preprocess parents of a waiting queued science row, for its recount
                            waiting = [
                                row["index"]
                                for row, _ in ignored.values()
                                if row["status"] in (TASK_STATUS_PENDING, TASK_STATUS_READY)
                                and row["config_type"] in (CONFIG_TYPE_SCIENCE, CONFIG_TYPE_MULTI_EPOCH)
                            ]
                            if waiting:
                                held.update(
                                    (row["index"], dict(row, links=json.loads(row["dependent_idx"])))
                                    for row in cursor.execute(
                                        'SELECT "index", config, config_type, status, stashed_from, dependent_idx '
                                        "FROM scheduler WHERE config_type = ? AND status NOT IN (?, ?, ?) AND EXISTS "
                                        "(SELECT 1 FROM json_each(dependent_idx) WHERE value IN "
                                        "(SELECT value FROM json_each(?)))",
                                        (
                                            CONFIG_TYPE_PREPROCESS,
                                            TASK_STATUS_COMPLETED,
                                            TASK_STATUS_REJECTED,
                                            TASK_STATUS_FAILED,
                                            json.dumps(waiting),
                                        ),
                                    )
                                )
                        plan = self._overwrite_plan(
                            existing,
                            filtered_table,
                            types,
                            offset,
                            link_crossfilter,
                            held=held,
                            watermark=watermark,
                            ignored=ignored,
                            affinity=crossfilter_affinity,
                        )
                        cursor.executemany(
                            'UPDATE scheduler SET dependent_idx = ? WHERE "index" = ?',
                            [(json.dumps(links) if links else None, index) for index, links in plan["links"].items()],
                        )
                        for index, (field, state, readiness) in plan["recount"].items():
                            cursor.execute(
                                f'UPDATE scheduler SET readiness = ?, is_ready = ?, {field} = ? WHERE "index" = ?',
                                (readiness, int(readiness == 100), state, index),
                            )
                        filtered_table = self._planned_table(filtered_table, plan)

                # Adjust indices in filtered table to avoid conflicts
                if plan is None and len(filtered_table) > 0:
                    # Adjust indices
                    filtered_table["index"] = filtered_table["index"] + offset

                    # Adjust dependent_idx references in the filtered table
                    for i in range(len(filtered_table)):
                        if filtered_table["dependent_idx"][i]:
                            filtered_table["dependent_idx"][i] = [
                                idx + offset for idx in filtered_table["dependent_idx"][i]
                            ]

                    # Insert only the new non-duplicate rows
                    table_to_insert = filtered_table
                elif len(filtered_table) > 0:
                    # No existing rows, insert the filtered table as-is
                    table_to_insert = filtered_table
                else:
                    # All rows were duplicates
                    table_to_insert = filtered_table

            else:
                # No existing data, just use the new table
                table_to_insert = table

            # Insert only the new rows (existing data remains untouched)
            if len(table_to_insert) == 0 and plan is None:
                # No rows to insert
                return

            config_types = (
                plan["types"] if plan else {int(row["index"]): str(row["config_type"]) for row in table_to_insert}
            )
            for row in table_to_insert:
                config_type, disk, stage_gb = derived[str(row["config"])]
                try:
                    # Convert dependent_idx to list of Python ints (handle numpy int64)
                    dependent_idx = row["dependent_idx"] if row["dependent_idx"] else []
                    if dependent_idx:
                        # Convert numpy int64 to Python int for JSON serialization
                        dependent_idx = [int(idx) for idx in dependent_idx]
                    dependent_idx_json = json.dumps(dependent_idx) if dependent_idx else None
                    group_idx = self._group_index(row["index"], row["config_type"], dependent_idx, config_types)
                    if not crossfilter_affinity and config_type != CONFIG_TYPE_CROSSFILTER:
                        group_idx = None

                    pid = row.get("pid") if "pid" in row.colnames else 0
                    dispatch = row.get("dispatch") if "dispatch" in row.colnames else ""
                    kwargs = row.get("kwargs") if "kwargs" in row.colnames else None
                    process_start = row.get("process_start") if "process_start" in row.colnames else None
                    process_end = row.get("process_end") if "process_end" in row.colnames else None

                    cursor.execute(
                        """INSERT INTO scheduler 
                           ("index", config, config_type, input_type, is_ready, priority, readiness, status,
                            dependent_idx, pid, dispatch, kwargs, process_start, process_end, group_idx, disk, stage_gb)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            int(row["index"]),
                            str(row["config"]),
                            config_type,
                            str(row["input_type"]),
                            1 if row["is_ready"] else 0,
                            int(row["priority"]),
                            int(row["readiness"]),
                            str(row["status"]),
                            dependent_idx_json,
                            int(pid) if pid is not None else 0,
                            str(dispatch) if dispatch is not None else "",
                            str(kwargs) if kwargs is not None else None,
                            str(process_start) if process_start is not None else None,
                            str(process_end) if process_end is not None else None,
                            group_idx,
                            disk,
                            stage_gb,
                        ),
                    )
                except Exception as e:
                    # Log the error but continue with other rows
                    print(f"Warning: Failed to insert row with index {row.get('index', 'unknown')}: {e}")
                    raise  # Re-raise to see what's wrong

            # rows above the watermark are an older submitter's and still owe _repair_group_idx
            if top <= watermark and len(table_to_insert) > 0:
                cursor.execute(f"PRAGMA user_version = {max(watermark, *map(int, table_to_insert['index']))}")
            conn.commit()

        if plan is not None:
            self._report_overwrite(plan)
        # Mirror config-level dependencies to postgres (best-effort; never fatal).
        self.mirror_dependencies()

    @staticmethod
    def _ignored_links(table, queued):
        """{batch index: (config, links)} of the rows ignored as queued duplicates that a kept row links to or from."""
        kept = [row for row in table if str(row["config"]) not in queued]
        named = {int(child) for row in kept for child in (row["dependent_idx"] or [])}
        kept = {int(row["index"]) for row in kept}
        return {
            int(row["index"]): (str(row["config"]), [int(child) for child in (row["dependent_idx"] or [])])
            for row in table
            if str(row["config"]) in queued
            and (int(row["index"]) in named or not kept.isdisjoint(map(int, row["dependent_idx"] or [])))
        }

    def _overwrite_plan(
        self, existing, table, config_types, base, hold, held=None, watermark=None, ignored=None, affinity=True
    ):
        """overwrite_schedule: keep, or kill and replace at a fresh index; links carried and re-pointed; recount."""

        def legit(parent, child):
            if parent["config_type"] == CONFIG_TYPE_PREPROCESS:
                return child["config_type"] in (CONFIG_TYPE_SCIENCE, CONFIG_TYPE_MULTI_EPOCH)
            # one target-night directory decides without parsing a name under the write lock
            return (
                parent["config_type"] in (CONFIG_TYPE_SCIENCE, CONFIG_TYPE_MULTI_EPOCH)
                and child["config_type"] == CONFIG_TYPE_CROSSFILTER
                and self._night_dir(parent["config"]) == self._night_dir(child["config"])
            )

        def grouped(row):
            return row["config_type"] == CONFIG_TYPE_CROSSFILTER or any(
                child in existing
                and existing[child]["config_type"] == CONFIG_TYPE_CROSSFILTER
                and legit(row, existing[child])
                for child in row["links"]
            )

        rows_of, first, final, remap, kept, ended, stale, dropped = {}, {}, {}, {}, [], [], [], set()
        for row in existing.values():
            rows_of.setdefault(row["config"], []).append(row)
        for row, config_type in zip(table, config_types):
            b, config = int(row["index"]), str(row["config"])
            links = [int(child) for child in (row["dependent_idx"] or [])]
            if config in first:
                final[b] = final[first[config]["b"]]
                first[config]["batch_links"] += links
                continue
            olds = sorted(rows_of.get(config, []), key=lambda r: r["index"])
            # from_list(dispatch=) pins ungrouped rows only: a pinned resubmission keeps a grouped row
            pinned = str(row["dispatch"] or "")
            actions = [
                (
                    (old, ("keep", "pinned resubmission of a grouped row"))
                    if pinned and grouped(old)
                    else (old, self._overwrite_action(old, kill=False))
                )
                for old in olds
            ]
            # one kept row keeps every row of its config, none signalled; links go to the top running one
            stay = any(action == "keep" for _, (action, _) in actions)
            if not stay:
                actions = [(old, self._overwrite_action(old)) for old in olds]
            running = [old["index"] for old, (action, detail) in actions if action == "keep" or (stay and detail)]
            final[b] = max(running) if running else base + b
            for old, (action, detail) in actions:
                if action == "keep":
                    kept.append((config, detail))
                elif not stay:
                    remap[old["index"]] = final[b]
                    if detail:
                        ended.append(config)
            first[config] = dict(
                b=b,
                config=config,
                config_type=config_type,
                batch_links=links,
                dispatch=str(row["dispatch"] or ""),
                readiness=int(row["readiness"]),
                status=str(row["status"]),
            )
        # a batch row ignored as a queued duplicate stands for that queued row, a child of the batch while it waits
        ignored = ignored or {}
        final.update(
            {
                b: row["index"]
                for b, (row, _) in ignored.items()
                if row["status"] in (TASK_STATUS_PENDING, TASK_STATUS_READY)
                and row["config_type"] != CONFIG_TYPE_CROSSFILTER
            }
        )

        new = {final[row["b"]]: row for row in first.values() if final[row["b"]] not in existing}
        info = {**{index: row for index, row in existing.items() if index not in remap}, **new}
        groups = {old: to for old, to in remap.items() if existing[old]["config_type"] == CONFIG_TYPE_CROSSFILTER}
        links = {}
        for row in first.values():
            target, carried = final[row["b"]], []
            for old in rows_of.get(row["config"], []):
                if old["index"] not in remap and old["index"] != target:
                    continue
                for child in old["links"]:
                    # link_crossfilter=False: a replaced white of this call keeps no incoming link
                    if child not in existing or (not hold and child in groups):
                        continue
                    if legit(old, existing[child]):
                        carried.append(remap.get(child, child))
                    else:
                        stale.append((old["config"], existing[child]["config"]))
                        if child not in remap and existing[child]["config_type"] == CONFIG_TYPE_CROSSFILTER:
                            dropped.add(child)
            merged = carried + [final[child] for child in row["batch_links"] if child in final]
            links[target] = list(dict.fromkeys(child for child in merged if child != target))
        for index, row in info.items():
            if index in links or not any(child in remap for child in row["links"]):
                continue
            repointed = []
            for child in row["links"]:
                if child not in remap:
                    repointed.append(child)
                elif not hold and child in groups:
                    continue
                elif legit(row, existing[child]):
                    repointed.append(remap[child])
                else:
                    stale.append((row["config"], existing[child]["config"]))
            links[index] = list(dict.fromkeys(repointed))

        # an inserted white gains its target-night's open science rows, an inserted science row its waiting white
        joined, science = set(), (CONFIG_TYPE_SCIENCE, CONFIG_TYPE_MULTI_EPOCH)
        if hold:
            inserted = [row for row in first.values() if final[row["b"]] in new]
            found, _ = self._night_rows(
                [(row["config"], row["config_type"], row["dispatch"]) for row in inserted],
                [row for index, row in existing.items() if index not in remap and row["config"] not in first],
            )
            for row in inserted:
                target = final[row["b"]]
                for other in found.get(self._night_dir(row["config"]), []):
                    index = other["index"]
                    if row["config_type"] == CONFIG_TYPE_CROSSFILTER and other["config_type"] in science:
                        # an ungrouped row above the watermark owes _repair_group_idx, which would group it by this link
                        if watermark is not None and index > watermark and other["group_idx"] is None:
                            continue
                        links[index] = list(dict.fromkeys(links.get(index, other["links"]) + [target]))
                        joined.add(target)
                    elif (
                        other["config_type"] == CONFIG_TYPE_CROSSFILTER
                        and row["config_type"] in science
                        and not row["dispatch"]
                    ):
                        links[target] = list(dict.fromkeys(links[target] + [index]))
                        joined.add(index)

        types = {index: row["config_type"] for index, row in info.items()}
        owners = {}
        for index, row in info.items():
            if index not in new and row["dispatch"] and row["group_idx"] is not None:
                owners.setdefault(groups.get(row["group_idx"], row["group_idx"]), set()).add(row["dispatch"])
        mixed = []
        for index, row in new.items():
            group = self._group_index(index, row["config_type"], links[index], types)
            owner = owners.get(group, set())
            if row["dispatch"] or not owner or not (affinity or row["config_type"] == CONFIG_TYPE_CROSSFILTER):
                continue
            # several owners: the old row's own host if it is one of them, else unclaimed and warned
            mine = [
                old["dispatch"]
                for old in sorted(rows_of.get(row["config"], []), key=lambda r: r["index"])
                if old["index"] in remap
            ]
            mine = [dispatch for dispatch in mine if dispatch in owner]
            if len(owner) == 1 or mine:
                row["dispatch"] = mine[-1] if mine else next(iter(owner))
            else:
                mixed.append((row["config"], group, sorted(owner)))

        # a kept row whose in-batch parent was ignored gains that queued row as parent while it holds the row
        gained = set()
        for row, children in ignored.values():
            state = row["stashed_from"] if row["status"] == TASK_STATUS_STASHED else row["status"]
            for target in [final[child] for child in children if final.get(child) in new]:
                gained.add(target)
                if new[target]["config_type"] == CONFIG_TYPE_CROSSFILTER:
                    # an unrepaired row is not linked to a white, as above
                    unrepaired = watermark is not None and row["index"] > watermark and row["group_idx"] is None
                    holds = hold and not unrepaired and state not in (TASK_STATUS_COMPLETED, TASK_STATUS_REJECTED)
                else:
                    holds = row["status"] in (
                        TASK_STATUS_READY,
                        TASK_STATUS_PENDING,
                        TASK_STATUS_PROCESSING,
                        TASK_STATUS_PAUSED,
                    )
                if holds and legit(row, new[target]):
                    links[row["index"]] = list(dict.fromkeys(links.get(row["index"], row["links"]) + [target]))

        trusted = {final[row["b"]] for row in first.values()}
        # a batch without a duplicate recounts the whites a directory joined and the rows that lost an ignored parent
        fresh = not any(row["config"] in rows_of for row in first.values())
        pool = {**(held or {}), **{row["index"]: row for row, _ in ignored.values()}, **info}
        parents = {
            child: set()
            for child in (joined | gained if fresh else set(new).union(dropped, *(links[index] for index in trusted)))
        }
        # a stored link the recount does not count (a white of another target-night directory) is dropped
        for index, row in pool.items():
            for child in links.get(index, row.get("links", [])):
                if child in parents and child in info and (index in trusted or legit(row, info[child])):
                    parents[child].add(index)
                elif child in parents and child in info:
                    links[index] = [other for other in links.get(index, row["links"]) if other != child]
                    stale.append((row["config"], info[child]["config"]))

        def unfinished(parent, child):
            if parent in new:
                return True
            row = pool[parent]
            state = row["stashed_from"] if row["status"] == TASK_STATUS_STASHED else row["status"]
            if pool[child]["config_type"] == CONFIG_TYPE_CROSSFILTER:
                return state not in (TASK_STATUS_COMPLETED, TASK_STATUS_REJECTED)
            return state not in (TASK_STATUS_COMPLETED, TASK_STATUS_REJECTED, TASK_STATUS_FAILED)

        insert, recount = {}, {}
        for child, of in parents.items():
            row = info[child]
            readiness = 100 - sum(unfinished(parent, child) for parent in of)
            state = TASK_STATUS_READY if readiness == 100 else TASK_STATUS_PENDING
            if child in new:
                if not hold and row["config_type"] == CONFIG_TYPE_CROSSFILTER:
                    readiness, state = row["readiness"], row["status"]
                insert[row["b"]] = dict(
                    index=child, links=links[child], readiness=readiness, status=state, dispatch=row["dispatch"]
                )
                continue
            field = "status"
            if row["status"] == TASK_STATUS_STASHED and row["stashed_from"] in (TASK_STATUS_PENDING, TASK_STATUS_READY):
                if row["process_start"] and not row["process_end"]:
                    continue
                field = "stashed_from"
            elif row["status"] not in (TASK_STATUS_PENDING, TASK_STATUS_READY):
                continue
            if (row["readiness"], row[field]) != (readiness, state):
                recount[child] = (field, state, readiness)
        for index, row in new.items():
            if row["b"] not in insert:
                insert[row["b"]] = dict(index=index, links=links[index], dispatch=row["dispatch"])
        # a waiting queued row a kept row now links to is recounted whole: 100 minus its open parents, queued and new
        waits = {final[b]: set() for b in ignored if b in final}
        for index, row in pool.items():
            for child in links.get(index, row.get("links", [])):
                if child in waits and (index in new or legit(row, pool[child])):
                    waits[child].add(index)
        for child, of in waits.items():
            if not of.isdisjoint(new):
                recount[child] = ("status", TASK_STATUS_PENDING, 100 - sum(unfinished(parent, child) for parent in of))

        return dict(
            insert=insert,
            delete=sorted(remap),
            links={index: children for index, children in links.items() if index not in new},
            recount=recount,
            remap=remap,
            groups=groups,
            types=types,
            kept=kept,
            ended=ended,
            stale=stale,
            mixed=mixed,
            replaced=len({existing[old]["config"] for old in remap}),
        )

    @staticmethod
    def _planned_table(table, plan):
        """Batch rows the plan inserts, at their planned index, links, readiness, status and dispatch."""
        table = table[[int(index) in plan["insert"] for index in table["index"]]]
        for k in range(len(table)):
            row = plan["insert"][int(table["index"][k])]
            table["index"][k], table["dependent_idx"][k], table["dispatch"][k] = (
                row["index"],
                row["links"],
                row["dispatch"],
            )
            if "readiness" in row:
                table["readiness"][k], table["status"][k] = row["readiness"], row["status"]
                table["is_ready"][k] = row["readiness"] == 100
        return table

    @staticmethod
    def _night_dir(config):
        """Target-night directory of a config path: its grandparent, from the string alone."""
        return os.path.dirname(os.path.dirname(str(config)))

    def _night_rows(self, batch, rows=None, cursor=None):
        """{target-night dir: open science rows and waiting whites} for the batch; {index: waiting whites' parents}."""
        science = (CONFIG_TYPE_SCIENCE, CONFIG_TYPE_MULTI_EPOCH)
        opened = (TASK_STATUS_READY, TASK_STATUS_PENDING, TASK_STATUS_PROCESSING, TASK_STATUS_PAUSED)
        whites, sciences = set(), set()
        for config, config_type, pin in batch:
            if config_type == CONFIG_TYPE_CROSSFILTER:
                whites.add(self._night_dir(config))
            elif config_type in science and not pin:
                sciences.add(self._night_dir(config))
        found, held = {}, {}
        for types, states in (
            ((CONFIG_TYPE_CROSSFILTER,), (TASK_STATUS_PENDING, TASK_STATUS_READY)),
            (science, opened),
        ):
            # a waiting white is recounted whole: its Failed or Stashed parents are read with the open science rows
            late, nights = set(found), whites if types == science else sciences
            waiting = {white["index"] for night in late for white in found[night]}
            ended = (TASK_STATUS_FAILED, TASK_STATUS_STASHED) if waiting else ()
            if not nights and not waiting:
                continue
            if cursor is not None:
                linked = "SELECT 1 FROM json_each(dependent_idx) WHERE value IN (SELECT value FROM json_each(?))"
                rows = [
                    dict(row, links=json.loads(row["dependent_idx"] or "[]"))
                    for row in cursor.execute(
                        'SELECT "index", config, config_type, status, stashed_from, readiness, pid, '
                        "COALESCE(dispatch, '') AS dispatch, COALESCE(process_start, '') AS process_start, "
                        "COALESCE(process_end, '') AS process_end, dependent_idx, group_idx FROM scheduler "
                        f"WHERE config_type IN ({', '.join('?' * len(types))}) "
                        f"AND (status IN ({', '.join('?' * len(states))})"
                        f"{f' OR status IN (?, ?) AND EXISTS ({linked})' if ended else ''})",
                        (*types, *states, *ended, *([json.dumps(sorted(waiting))] if ended else [])),
                    )
                ]
            for row in rows:
                if row["config_type"] in types and row["status"] in states + ended:
                    night = self._night_dir(row["config"])
                    if not waiting.isdisjoint(row["links"]):
                        held[row["index"]] = row
                    if night in nights and row["status"] in states:
                        found.setdefault(night, []).append(row)
        return found, held

    def _report_overwrite(self, plan):
        """skipped_duplicates, a warning and a print per kept duplicate; ended runs noted; stale links at debug."""
        logger = get_high_level_task_logger(__name__)
        self.skipped_duplicates = plan["kept"]
        for config, reason in plan["kept"]:
            message = f"overwrite_schedule kept {config} ({reason}); this resubmission is not applied to it"
            logger.warning(message)
            print(f"Warning: {message}")
        for config, group, owners in plan["mixed"]:
            message = f"overwrite_schedule: group {group} has several owners {owners}; {config} is left unclaimed"
            logger.warning(message)
            print(f"Warning: {message}")
        for parent, child in plan["stale"]:
            logger.debug(f"overwrite_schedule dropped a stale link {parent} -> {child}")
        for config in plan["ended"]:
            log_orchestration_stop(config, "Ended by an overwrite_schedule resubmission, requeued at a new index.")

    def update_process_status(self):

        if self.use_system_queue:
            return self._update_process_status_db()
        else:
            return self._update_process_status_memory()

    def _update_process_status_db(self):
        """Check and revert killed processes for database mode."""
        reverted_count = 0
        reclaimed_configs = []
        with self._db_connection() as conn:
            cursor = conn.cursor()
            # Get all tasks with PIDs that are in Processing status
            cursor.execute(
                f'SELECT "index", pid, config_type, config FROM scheduler '
                f"WHERE status = ? AND pid IS NOT NULL AND {self._LOCAL_TASK_FILTER}",
                (TASK_STATUS_PROCESSING,),
            )
            processing_tasks = cursor.fetchall()

            for task_index, pid, config_type, config in processing_tasks:

                # Check if process is still alive
                if not self._is_task_process_alive(pid, config):
                    # Process is dead, revert to Ready state
                    cursor.execute(
                        'UPDATE scheduler SET status = ?, pid = 0, process_start = ? WHERE "index" = ?',
                        (TASK_STATUS_READY, "", task_index),
                    )
                    reverted_count += 1
                    reclaimed_configs.append(config)

            conn.commit()

        # After the commit: the note is a courtesy, and must not hold the write lock.
        for config in reclaimed_configs:
            log_orchestration_stop(
                config,
                "Requeued as Ready: found Processing with a dead PID, so the run died without "
                "reporting (daemon killed, crash, or reboot). Orchestration stop, not a scientific "
                "verdict — it will start over from where the config's flags left it.",
            )

        return reverted_count

    def _update_process_status_memory(self):
        """Check and revert killed processes for in-memory mode."""
        reverted_count = 0
        # Get all tasks with PIDs that are in Processing status
        processing_mask = (
            (self._schedule["status"] == TASK_STATUS_PROCESSING)
            & ((self._schedule["pid"] != 0) & (self._schedule["pid"] != None))  # noqa: E711
            & ((self._schedule["dispatch"] == "") | (self._schedule["dispatch"] == None))  # noqa: E711
        )
        processing_tasks = self._schedule[processing_mask]

        for task in processing_tasks:
            pid = task["pid"]
            task_index = task["index"]
            config_type = task["config_type"]

            # Check if process is still alive
            if not self._is_task_process_alive(pid, task["config"]):
                # Process is dead, revert to Ready state
                mask = self._schedule["index"] == task_index
                self._schedule["status"][mask] = TASK_STATUS_READY
                self._schedule["pid"][mask] = 0
                self._schedule["process_start"][mask] = ""
                reverted_count += 1

        return reverted_count

    def terminate_scheduler_tasks(self):
        """
        SIGTERM every non-zero PID stored on the schedule and reset those rows.

        Affected rows are set to status ``Paused`` (not ``Ready``) so the queue will not
        immediately pick them up again. Use :meth:`resume_paused_scheduler_tasks` to move
        them back to ``Ready``. ``pid`` is cleared and ``process_start`` is reset.
        Does not delete rows or modify tasks that have no PID set.
        """
        if self.use_system_queue:
            terminated = 0
            with self._db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    f'SELECT "index", pid FROM scheduler WHERE pid IS NOT NULL AND pid != 0 '
                    f"AND {self._LOCAL_TASK_FILTER}"
                )
                for task_index, pid in cursor.fetchall():
                    self._terminate_process(pid)
                    cursor.execute(
                        'UPDATE scheduler SET status = ?, pid = 0, process_start = ? WHERE "index" = ?',
                        (TASK_STATUS_PAUSED, "", task_index),
                    )
                    terminated += 1
                conn.commit()
            return terminated

        terminated = 0
        mask = (self._schedule["pid"] != 0) & (self._schedule["pid"] != None) & (  # noqa: E711
            (self._schedule["dispatch"] == "") | (self._schedule["dispatch"] == None)  # noqa: E711
        )  # fmt: skip
        for task in self._schedule[mask]:
            self._terminate_process(task["pid"])
            idx_mask = self._schedule["index"] == task["index"]
            self._schedule["status"][idx_mask] = TASK_STATUS_PAUSED
            self._schedule["pid"][idx_mask] = 0
            self._schedule["process_start"][idx_mask] = ""
            terminated += 1
        return terminated

    def resume_paused_scheduler_tasks(self):
        """
        Set every ``Paused`` task to ``Ready`` so :meth:`get_next_task` can run them again.
        """
        if self.use_system_queue:
            with self._db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "UPDATE scheduler SET status = ? WHERE status = ?", (TASK_STATUS_READY, TASK_STATUS_PAUSED)
                )
                n = cursor.rowcount
                conn.commit()
            return n

        mask = self._schedule["status"] == TASK_STATUS_PAUSED
        n = int(np.sum(mask))
        if n:
            self._schedule["status"][mask] = TASK_STATUS_READY
        return n

    def _terminate_process(self, pid):
        """Terminate a process safely; ignore invalid or already-dead PIDs."""
        if pid in (None, 0):
            return
        try:
            os.kill(int(pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, ValueError, TypeError):
            pass

    def _overwrite_action(self, row, kill=True):
        """('keep', reason) or ('replace', signalled) per duplicate row; SIGTERMs a live local run of ours if kill."""
        local = row["dispatch"] in (self._UNCLAIMED, self._LOCAL_DISPATCH)
        # a Stashed row is held back only by a live local process, whatever its claim fields say
        if row["status"] != TASK_STATUS_PROCESSING and not (
            row["status"] == TASK_STATUS_STASHED and local and row["pid"]
        ):
            return "replace", False
        if not local:
            return "keep", f"running on {row['dispatch']}"
        if not row["pid"]:
            return "keep", "claimed, no pid yet"
        liveness = self._process_liveness(row["pid"], row["config"])
        if liveness == "dead":
            return "replace", False
        if liveness == "ours":
            if not kill:
                return "replace", True
            try:
                os.kill(int(row["pid"]), signal.SIGTERM)
                return "replace", True
            except ProcessLookupError:
                return "replace", False
            except PermissionError:
                pass
        return "keep", "SIGTERM not permitted"

    def _process_liveness(self, pid, config):
        """'ours', 'foreign' (alive, another user's) or 'dead' (gone, zombie, or a recycled pid without the config)."""
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            return "dead"
        except PermissionError:
            try:
                with open(f"/proc/{pid}/stat", "rb") as stat_file:
                    state = stat_file.read().rpartition(b")")[2].split()[0].decode()
                with open(f"/proc/{pid}/cmdline", "rb") as cmdline_file:
                    cmdline = cmdline_file.read().decode(errors="replace")
            except (OSError, IndexError):
                return "foreign"
            return "dead" if state == "Z" or (config and config not in cmdline) else "foreign"
        return "ours" if self._is_task_process_alive(pid, config) else "dead"

    def _is_task_process_alive(self, pid, config):
        """
        True when `pid` is alive AND still running this task's config.

        `_is_process_alive` alone is not enough, for two reasons that both produced permanent
        orphans in production:

        1. **Zombies.** A finished-but-unreaped child still has a /proc entry, so `kill(pid, 0)`
           succeeds and it reads as running. Rows behind a zombie survived every reclaim ever
           run against them.
        2. **PID recycling.** After a reboot or a busy week a stored PID can belong to an
           unrelated live process, which would keep the row Processing forever.

        Errs toward "alive" whenever /proc cannot be read — leaving one orphan is far cheaper
        than reclaiming a task that is genuinely running and launching a duplicate reduction
        over the same outputs.
        """
        if not self._is_process_alive(pid):
            return False

        try:
            with open(f"/proc/{pid}/stat", "rb") as stat_file:
                # state is the field after the (possibly space-containing) comm in parentheses
                state = stat_file.read().rpartition(b")")[2].split()[0].decode()
            with open(f"/proc/{pid}/cmdline", "rb") as cmdline_file:
                cmdline = cmdline_file.read().decode(errors="replace")
        except (FileNotFoundError, ProcessLookupError):
            return False  # exited between the two checks
        except (OSError, IndexError):
            return True  # cannot tell (hidepid, permissions) — do not risk a duplicate run

        if state == "Z":
            return False  # exited already; only the unreaped entry is left

        if not config:
            return True

        return config in cmdline

    def _is_process_alive(self, pid):
        """
        Check if a process with the given PID is still alive.

        Args:
            pid: Process ID to check

        Returns:
            bool: True if process is alive, False otherwise
        """
        if pid is None or pid == 0:
            return False

        try:
            # Signal 0 doesn't actually send a signal, it just checks if process exists
            os.kill(int(pid), 0)
            return True
        except (ProcessLookupError, OSError):
            # Process doesn't exist or permission denied
            return False
        except (ValueError, TypeError):
            # Invalid PID
            return False

    def rerun_task(self, index: int):
        if self.use_system_queue:
            return self._rerun_task_from_db(index)
        else:
            return self._rerun_task_from_memory(index)

    def _rerun_task_from_db(self, index: int):
        """Rerun a task in database mode."""
        with self._db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """UPDATE scheduler 
                   SET status = ?, readiness = ?, is_ready = ?, pid = 0, 
                       process_start = ?, process_end = ?, kwargs = ?
                   WHERE "index" = ?""",
                (TASK_STATUS_READY, 100, 1, "", "", "['-overwrite']", index),
            )
            conn.commit()
            return True

    def _rerun_task_from_memory(self, index: int):
        """Rerun a task in in-memory mode."""
        mask = self._schedule["index"] == index
        self._schedule["status"][mask] = TASK_STATUS_READY
        return True

    def remove_task(self, index: int):
        """Remove a task from the schedule."""
        if self.use_system_queue:
            return self._remove_task_from_db(index)
        else:
            return self._remove_from_memory(index)

    def _remove_task_from_db(self, index: int):
        """Remove a task from the schedule in database mode."""
        with self._db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM scheduler WHERE "index" = ?', (index,))
            conn.commit()
            return True

    def _remove_task_from_memory(self, index: int):
        """Remove a task from the schedule in in-memory mode."""
        mask = self._schedule["index"] == index
        self._schedule = self._schedule[~mask]
        return True

    def stash_task(self, index: int):
        """Stash the schedule."""
        if self.use_system_queue:
            return self._stash_task_from_db(index)
        else:
            return self._stash_task_from_memory(index)

    def stash_tasks(
        self,
        configs: list[str] | None = None,
        name: str | None = None,
        root: str | None = None,
        include_processing: bool = False,
        kill_local: bool = False,
    ):
        """Stash by config list (stash_tasks_by_name) or by root (stash_tasks_by_root); name None = default stash."""
        if (configs is None) == (root is None):
            raise ValueError("stash_tasks takes configs or root")
        options = dict(name=name, include_processing=include_processing, kill_local=kill_local)
        if root is not None:
            return self.stash_tasks_by_root(root, **options)
        return self.stash_tasks_by_name(configs, **options)

    def stash_tasks_by_name(
        self, configs: list[str], name: str | None = None, include_processing: bool = False, kill_local: bool = False
    ):
        """Stash rows whose config, as a path or a name, is listed; count, or (count, pairs) if include_processing."""
        if not self.use_system_queue:
            raise RuntimeError("stash_tasks_by_name requires use_system_queue=True")
        configs = [str(configs)] if isinstance(configs, (str, os.PathLike)) else [str(config) for config in configs]
        paths = {config for config in configs if os.path.isabs(config)}
        names = {self._config_stem(config) for config in configs if not os.path.isabs(config)}
        with self._db_connection() as conn:
            rows = conn.execute('SELECT "index", config FROM scheduler').fetchall()
            indices = [index for index, config in rows if config in paths or self._config_stem(config) in names]
            changed = self._stash_where(
                conn, '"index" IN (SELECT value FROM json_each(?))', (json.dumps(indices),), name, include_processing
            )
            conn.commit()
        return self._stashed_processing(changed, kill_local) if include_processing else changed

    def stash_tasks_by_root(
        self, root: str, name: str | None = None, include_processing: bool = False, kill_local: bool = False
    ):
        """Stash rows whose config lies under the absolute `root`; count, or (count, pairs) if include_processing."""
        if not self.use_system_queue:
            raise RuntimeError("stash_tasks_by_root requires use_system_queue=True")
        if not os.path.isabs(root):
            raise ValueError(f"root must be an absolute path: {root!r}")
        prefix = os.path.join(os.path.normpath(root), "")
        with self._db_connection() as conn:
            changed = self._stash_where(
                conn, "substr(config, 1, ?) = ?", (len(prefix), prefix), name, include_processing
            )
            conn.commit()
        return self._stashed_processing(changed, kill_local) if include_processing else changed

    def _stash_where(self, conn, where, params, name, include_processing=False):
        """Matching Ready/Pending/Failed rows go Stashed, their status kept in stashed_from; Processing too if asked."""
        states = self._STASHABLE_STATES
        changed = conn.execute(
            "UPDATE scheduler SET status = ?, stash = ?, stashed_from = status "
            f"WHERE status IN ({','.join('?' * len(states))}) AND {where}",
            (TASK_STATUS_STASHED, str(name) if name else None, *states, *params),
        ).rowcount
        if not include_processing:
            return changed
        # revived as Ready, never as Processing: a revive reruns it; pid and dispatch stay for whoever kills it
        pairs = conn.execute(
            "UPDATE scheduler SET status = ?, stash = ?, stashed_from = ? "
            f"WHERE status = ? AND {where} RETURNING COALESCE(dispatch, ''), pid",
            (TASK_STATUS_STASHED, str(name) if name else None, TASK_STATUS_READY, TASK_STATUS_PROCESSING, *params),
        ).fetchall()
        return changed + len(pairs), [tuple(pair) for pair in pairs]

    def _stashed_processing(self, changed, kill_local):
        """(count, (dispatch, pid) pairs left to kill); kill_local SIGTERMs this host's after the commit."""
        count, pairs = changed
        if kill_local:
            # a local row without a pid yet (claimed, not launched) cannot be signalled: it stays in the list
            local = [pair for pair in pairs if pair[0] in (self._UNCLAIMED, self._LOCAL_DISPATCH) and pair[1]]
            for _, pid in local:
                self._terminate_process(pid)
            pairs = [pair for pair in pairs if pair not in local]
        return count, pairs

    def revive_stash(self, name):
        """Return every row of a named stash to its recorded status; returns the count."""
        if not self.use_system_queue:
            raise RuntimeError("revive_stash requires use_system_queue=True")
        with self._db_connection() as conn:
            changed = conn.execute(
                "UPDATE scheduler SET status = COALESCE(stashed_from, ?), stash = NULL, stashed_from = NULL, pid = 0 "
                "WHERE status = ? AND stash = ?",
                (TASK_STATUS_READY, TASK_STATUS_STASHED, str(name)),
            ).rowcount
            conn.commit()
        return changed

    def stashes(self):
        """Stashed row count per stash name; None is the default stash."""
        if not self.use_system_queue:
            raise RuntimeError("stashes requires use_system_queue=True")
        with self._db_connection() as conn:
            rows = conn.execute(
                "SELECT stash, COUNT(*) FROM scheduler WHERE status = ? GROUP BY stash", (TASK_STATUS_STASHED,)
            ).fetchall()
        return {name: count for name, count in rows}

    def _stash_task_from_db(self, index: int):
        """Stash the schedule in database mode."""
        with self._db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('UPDATE scheduler SET status = ? WHERE "index" = ?', (TASK_STATUS_STASHED, index))
            conn.commit()
            return True

    def _stash_task_from_memory(self, index: int):
        """Stash the schedule in in-memory mode."""
        mask = self._schedule["index"] == index
        self._schedule["status"][mask] = TASK_STATUS_STASHED
        return True

    def recover_stashed_task(self, index: int):
        """Recover a stashed task from the schedule."""
        if self.use_system_queue:
            return self._recover_stashed_task_from_db(index)
        else:
            return self._recover_stashed_task_from_memory(index)

    def _recover_stashed_task_from_db(self, index: int):
        """Recover a stashed task from the schedule in database mode."""
        with self._db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE scheduler SET status = COALESCE(stashed_from, ?), stash = NULL, stashed_from = NULL "
                'WHERE "index" = ? AND status = ?',
                (TASK_STATUS_READY, index, TASK_STATUS_STASHED),
            )
            conn.commit()
            return cursor.rowcount == 1

    def _recover_stashed_task_from_memory(self, index: int):
        """Recover a stashed task from the schedule in in-memory mode."""
        mask = self._schedule["index"] == index
        self._schedule["status"][mask] = TASK_STATUS_READY
        return True

    def _get_failed_tasks_from_db(self):
        """Get all failed tasks from the schedule."""
        with self._db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT "index", config FROM scheduler WHERE status = ?', (TASK_STATUS_FAILED,))
            failed_tasks = cursor.fetchall()

        failed_names = [(task[0], os.path.basename(task[1]).replace(".yml", "")) for task in failed_tasks]
        return np.asarray(failed_names)
