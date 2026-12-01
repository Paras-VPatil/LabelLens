"""
Configuration schemas for LabelLens.
"""

from typing import Dict, List, Optional, Union
from pydantic import BaseModel, Field


class IngestionConfig(BaseModel):
    imputation_strategy_numeric: str = "median"
    imputation_strategy_categorical: str = "most_frequent"
    scaling: str = "standard"
    encoding: str = "onehot"


class ModelConfig(BaseModel):
    name: str
    type: str
    params: Dict = Field(default_factory=dict)


class BaselineConfig(BaseModel):
    n_splits: int = 5
    random_state: int = 42
    models: List[Union[str, ModelConfig]] = Field(default_factory=lambda: ["lr", "rf", "xgb"])
    ensemble_method: str = "mean"
    model_configs: List[ModelConfig] = Field(default_factory=list)


class UncertaintyConfig(BaseModel):
    observed_label_weight: float = 0.50
    entropy_weight: float = 0.25
    margin_weight: float = 0.25
    eps: float = 1e-15


class DisagreementConfig(BaseModel):
    hard_weight: float = 0.50
    probability_weight: float = 0.50
    distance_metric: str = "l1"


class SignalsConfig(BaseModel):
    uncertainty: UncertaintyConfig = Field(default_factory=UncertaintyConfig)
    disagreement: DisagreementConfig = Field(default_factory=DisagreementConfig)


class ScoringWeights(BaseModel):
    uncertainty: float = 0.30
    neighborhood: float = 0.30
    ensemble: float = 0.25
    outlierness: float = 0.15


class ScoringConfig(BaseModel):
    weights: ScoringWeights = Field(default_factory=ScoringWeights)
    benefit_alpha: float = 1.0
    cost_distance_metric: str = "cosine"
    cost_epsilon: float = 1e-5


class CorrectionConfig(BaseModel):
    budget_rates: List[float] = Field(default_factory=lambda: [0.05, 0.10, 0.20])
    auto_apply: bool = False
    version_dir: str = "data/versions"


class PipelineConfig(BaseModel):
    name: str = "LabelLens_Adaptive_Prioritization"
    random_state: int = 42
    target_column: str = "target"
    test_size: float = 0.2
    n_folds: int = 5
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    baseline: BaselineConfig = Field(default_factory=BaselineConfig)
    signals: SignalsConfig = Field(default_factory=SignalsConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    correction: CorrectionConfig = Field(default_factory=CorrectionConfig)
