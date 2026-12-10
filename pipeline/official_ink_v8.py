"""Compatibility entry point for the relocated benchmark."""

if __package__ in (None, ""):
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.official_ink_v8 import main


if __name__ == "__main__":
    main()
