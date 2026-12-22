"""MIR-only deployment workflows (tissue preparation, prediction and analysis)."""
__all__ = ["MIRTissuePreparation", "MIRWholeTissuePrediction"]

def __getattr__(name):
    if name == "MIRTissuePreparation":
        from .MIRTissuePreparation import MIRTissuePreparation
        return MIRTissuePreparation
    if name == "MIRWholeTissuePrediction":
        from .MIRWholeTissuePrediction import MIRWholeTissuePrediction
        return MIRWholeTissuePrediction
    raise AttributeError(name)
