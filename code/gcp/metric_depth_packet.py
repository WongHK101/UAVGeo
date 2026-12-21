"""Expose the same packet arithmetic to standalone renderer adapters."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from uavgeo.packets import *  # noqa: E402,F403
