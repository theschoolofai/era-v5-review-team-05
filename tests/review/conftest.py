"""Team 5 review tests (Deepjyoti Saha). Run from the repository root: python -m pytest tests/review -q"""
import os
import sys

ROOT = os.environ.get("V5_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
