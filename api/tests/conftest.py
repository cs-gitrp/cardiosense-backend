import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT))
# the API tests share one client address; the rate limit itself is tested in test_limits.py
os.environ.setdefault("CARDIOSENSE_RATE_PER_MINUTE", "100000")
