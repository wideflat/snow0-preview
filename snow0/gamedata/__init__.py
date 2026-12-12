"""Tools for reading game data (D2E / NitroGen).

The substance of the check (`timeline.py`) is kept as pure functions that pull in neither a `.mcap` reader nor a video library,
and the thin adapters that touch real files (`.mcap` / video) live in separate modules.
"""
