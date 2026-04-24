# Worklog

This directory stores the current working state for the repository.

## Files

- `active.md`: the live session record and the default resume point.
- `archive/`: timestamped snapshots of prior `active.md` states.

## Usage

Update `active.md` whenever the active goal, blockers, or next actions change.

Useful commands:

- `python scripts/worklog.py init`
- `python scripts/worklog.py status`
- `python scripts/worklog.py refresh`
- `python scripts/worklog.py snapshot --note "before data schema refactor"`
