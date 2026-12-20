"""Controlled matched-intervention experiment tooling.

Importing this package does not import PyTorch or load model weights.
"""
from .config import ExperimentConfig, cpu_smoke_config, gpu_pilot_config, full_experiment_template
from .schemas import ArmPrompt, BaselineTrace, InterventionCandidate, TrialRecord

__all__ = ["ExperimentConfig", "cpu_smoke_config", "gpu_pilot_config",
           "full_experiment_template", "ArmPrompt", "BaselineTrace",
           "InterventionCandidate", "TrialRecord"]
