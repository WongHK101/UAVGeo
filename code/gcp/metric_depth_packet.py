"""Raw v2 moments for adapters and Mean. Use uavgeo.capture for Q50."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from uavgeo.packets import *  # noqa: E402,F403
