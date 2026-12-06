# ADR-0006: Per-game Parquet store with a DuckDB catalog

- Status: proposed (decide at S1.6.1)
- Date: 2026-12-06

## Context
Results are CSV files under `results/`. Later layers need typed tables, provenance, and queries across games
(analytics, assistant), without running a database server on a laptop.

## Decision (proposed)
One folder per game holding one Parquet file per stage, plus a manifest of versions and hashes. A DuckDB file
gives SQL across games. Clips are referenced by video time ranges, not copied.

## Consequences
No server; easy to copy to Kaggle. The dashboard (R5) may need a server database later; the table schemas
carry over.

## Alternatives considered
SQLite (weaker for columnar analytics); PostgreSQL (needs a server now); keep CSV (no types, no provenance).
