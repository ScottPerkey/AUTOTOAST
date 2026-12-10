"""Stage 3 command-line entry point."""

if __package__ in (None, ""):
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    from pipeline.common import ensure_environment

    ensure_environment()
    from pipeline.certify import main

    main()
