#!/usr/bin/env python
"""Print GPU / PyTorch device diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hybrid_dr.utils.device import print_device_info

if __name__ == "__main__":
    print_device_info()
