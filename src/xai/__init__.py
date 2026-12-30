"""Contracts used by the explainability (XAI) layer."""

from .contracts import (
    OptimizerPlanRow,
    PriceForecastBands,
    SuitabilityResultContract,
    YieldModelArtifactContract,
)
from .explain_sentence import (
    generate_leg_explanation,
    generate_plan_summary,
    render_optimizer_plan_file,
)
from .plots import generate_xai_plots
from .rule_mapper import (
    NormalizedReason,
    NormalizedSuitability,
    map_reason_code,
    normalize_leg_signals,
    normalize_price_band,
    normalize_suitability,
)
from .yield_shap import compute_global_shap_summary, explain_yield_rows

__all__ = [
    "NormalizedReason",
    "NormalizedSuitability",
    "OptimizerPlanRow",
    "PriceForecastBands",
    "SuitabilityResultContract",
    "YieldModelArtifactContract",
    "compute_global_shap_summary",
    "explain_yield_rows",
    "generate_leg_explanation",
    "generate_plan_summary",
    "render_optimizer_plan_file",
    "generate_xai_plots",
    "map_reason_code",
    "normalize_leg_signals",
    "normalize_price_band",
    "normalize_suitability",
]