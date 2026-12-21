"""xaglab: a standalone XAG loader-compiler toolkit for the VQCC dfthcsos task.

Builds, searches, emits, and verifies XOR-AND-graph (XAG) circuits that
implement 7-bit angle loaders.  The tool only measures; it never submits.
"""

from . import _gf2_core
from . import gf2
from . import truth
from . import xag

__version__ = "0.1.0"

__all__ = ["_gf2_core", "gf2", "truth", "xag", "__version__"]
