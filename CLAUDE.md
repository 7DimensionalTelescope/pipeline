# CLAUDE.md

Instructions for AI agents working in this repository (7DT optical image reduction
pipeline). These override default behavior.

## 1. Read the codebase memory first

`.claude/memory/` is the memory of this codebase. Before anything else, read
`.claude/memory/INDEX.md` "How to use" and do what it says.

## 2. Hard rules (apply even if you read nothing else)

- **Never scan the filesystem to find data.** The data tree spans several NFS mounts
  and only raw frames are canonical. Ask `PathHandler` or the databases
  (`RawFrameQuery`; `free_query` for ad-hoc SQL — `RawImageQuery` is deprecated). See
  invariants.md §1 for the sanctioned exceptions and the raw-DB anchoring policy.
- **Never run anything that writes or overwrites data when recorded-version
  bookkeeping is inconsistent** (missing/stale `runtime_version` in a config, flags
  disagreeing with products on disk). `overwrite=True` is escalated automatically from
  stale or missing `runtime_version` (`services/version_check.py`). Report what you
  found and stop.
- **PathHandler / NameHandler are the sole authority** for FITS paths, filenames, and
  type parsing. Never write another normalizer; extend them instead.
- **Never edit files under `ref/` casually** — they are hash-locked; an unaccompanied
  edit makes `import pipeline` raise for everyone. Follow the config-change ritual in
  `.claude/memory/configuration.md` ("Config-change ritual").
- **Production runs from the stable clone** `/home/pipeline-stable/pipeline`, but this
  working tree shares the live Postgres, sqlite DBs, and NFS data. Treat DB writes and
  data-dir writes as production actions.

## 3. Comments and docstrings

- The rule, its exception for agent-written comments and what an agent may add:
  `.claude/memory/invariants.md` §10.

## 4. Working style

- **Verify, then say how.** Say how you verified (a targeted script, a check on a
  few real inputs, an import check, a log inspection), and say so when a check did
  not run. There is no test suite (`test/` is not one — see
  `.claude/memory/coding-standards.md` "test/ reality").
