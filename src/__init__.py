"""HaluGuard AI core package.

IMPORTANT (macOS / Apple Silicon): faiss-cpu and PyTorch each ship their own
OpenMP runtime. If faiss is imported first, the first PyTorch forward pass
segfaults (exit code 139). Importing torch here, before any module imports
faiss, makes the order deterministic for the app, the tests and the scripts.
"""
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import torch  # noqa: E402,F401  (must precede `import faiss`)

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))  # keep the MacBook Air cool

__version__ = "1.0.0"
