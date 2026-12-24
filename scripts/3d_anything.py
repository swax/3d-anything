"""Command-line entry point for 3D Anything."""

import sys

from stereo.cli import main

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
