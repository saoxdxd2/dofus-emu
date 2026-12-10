"""Root conftest for dofus-network pytest runs.

Pytest imports this module before any test module under dofus-network/,
so setting JAX env defaults here caps JAX at import time even when
tests are launched without tools/run_pytest_heavy.sh. setdefault:
caller-provided values win. No other behavior.
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
