"""Compatibility entry point for the relocated scouting tool."""

if __package__ in (None, ""):
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.rank_grand_prize_scrolls import main


if __name__ == "__main__":
    main()
