"""Compatibility alias for the reorganized module."""

from importlib import import_module
import runpy
import sys

_MODULE = "src.training.nca_translation.nca_cycle_callbacks"

if __name__ == "__main__":
    runpy.run_module(_MODULE, run_name="__main__")
else:
    sys.modules[__name__] = import_module(_MODULE)
