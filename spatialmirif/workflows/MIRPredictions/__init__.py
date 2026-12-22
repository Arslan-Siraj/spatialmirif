"""MIR-only deployment workflows (tissue preparation, prediction and analysis)."""
__all__ = ["MIRTissuePreparation"]

def __getattr__(name):
    if name == "MIRTissuePreparation":
        from .MIRTissuePreparation import MIRTissuePreparation
        return MIRTissuePreparation
    raise AttributeError(name)
