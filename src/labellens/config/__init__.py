"""
Configuration management for LabelLens.
"""

from labellens.config.loader import load_config
from labellens.config.schema import PipelineConfig

__all__ = ["load_config", "PipelineConfig"]
