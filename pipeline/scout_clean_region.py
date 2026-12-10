"""Compatibility entry point for the relocated scouting tool."""

if __package__ in (None, ""):
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.scout_clean_region import main


if __name__ == "__main__":
    main()
