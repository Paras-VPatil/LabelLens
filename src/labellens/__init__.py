"""
LabelLens: Adaptive Label-Error Detection & Prioritization Engine.
"""

import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

__version__ = "0.1.0"
__author__ = "Sarthak, Paras, Samruddhi"

from labellens.pipeline import LabelLensPipeline

__all__ = ["LabelLensPipeline", "__version__"]
