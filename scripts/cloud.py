"""Command-line entry point for renting a machine: see scripts/stereo/cloud.py."""

import sys

from stereo.cloud import main

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
