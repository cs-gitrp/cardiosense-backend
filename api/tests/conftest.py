import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT))
# the API tests share one client address; the rate limit itself is tested in test_limits.py
os.environ.setdefault("CARDIOSENSE_RATE_PER_MINUTE", "100000")
# API tests use the small pilot bundle; the production bundles (large, git LFS) have their own test that skips
# when they are not checked out
os.environ.setdefault("CARDIOSENSE_MODEL", str(ROOT / "ml" / "registry" / "superdiag-pilot-v0"))
os.environ.setdefault("CARDIOSENSE_EXTRA_MODELS", "")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs the real digitiser (needs CARDIOSENSE_DIGITISER set up)")
