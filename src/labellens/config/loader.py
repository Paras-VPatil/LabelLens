"""
Config loader utilities for parsing YAML configurations.
"""

from pathlib import Path
from typing import Optional, Union
import yaml
from labellens.config.schema import PipelineConfig


def load_config(config_path: Optional[Union[str, Path]] = None) -> PipelineConfig:
    """Load and parse YAML configuration into a PipelineConfig object.

    Args:
        config_path: Path to configuration YAML file. If None, defaults to default_config.yaml.

    Returns:
        PipelineConfig instance.
    """
    if config_path is None:
        # Default config lookup
        default_file = Path(__file__).parents[3] / "configs" / "default_config.yaml"
        if default_file.exists():
            config_path = default_file
        else:
            return PipelineConfig()

    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    return PipelineConfig(**data)
