# -*- coding: utf-8 -*-
"""
Created on Wed Nov 11 18:02:55 2026

@author: adamalfieri
"""

import os
import sys

# macOS: PyTorch brings its own OpenMP library and numba may pick up a second one (Anaconda's or
# Homebrew's), and two in one process abort it. numba's own thread pool needs none.
# Set NUMBA_THREADING_LAYER yourself to use another layer.
if sys.platform == "darwin" and "NUMBA_THREADING_LAYER" not in os.environ:
    os.environ["NUMBA_THREADING_LAYER"] = "workqueue"
    if "numba" in sys.modules:                          # already read its environment variables
        sys.modules["numba"].config.THREADING_LAYER = "workqueue"
