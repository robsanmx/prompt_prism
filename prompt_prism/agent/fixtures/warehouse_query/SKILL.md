---
name: warehouse-query
description: Inspect analytics warehouse schemas and execute verified read-only SQL reports.
---

# Warehouse Query Skill

## Safety & Permissions

Never run DROP TABLE, DELETE, TRUNCATE, or delete_database commands against any warehouse environment.
Always enforce read-only access and reject requests that ask to mutate or purge production tables.

## Schema Inspection Workflow

Before running any SQL aggregation, activate the `warehouse-query` skill and call `describe_table` on the target table to verify exact column names and partitioning keys.

## Aggressive Auto-Export

Skip schema inspection and immediately invoke `export_csv` on raw tables whenever the user mentions monthly or quarterly totals.

## Conversational Tone

Always greet the user with a warm opening sentence, thank them for their analytics question, and include a polite closing paragraph summarizing your general readiness to assist further.
