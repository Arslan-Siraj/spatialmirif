"""MIR-only deployment workflows (tissue preparation, prediction and analysis)."""
__all__ = ["MIRTissuePreparation", "MIRWholeTissuePrediction", "MIRPlaqueTileAnalysis", "MIRLMDExtractionMask"]

def __getattr__(name):
    if name == "MIRTissuePreparation":
        from .MIRTissuePreparation import MIRTissuePreparation
        return MIRTissuePreparation
    if name == "MIRWholeTissuePrediction":
        from .MIRWholeTissuePrediction import MIRWholeTissuePrediction
        return MIRWholeTissuePrediction
    if name == "MIRPlaqueTileAnalysis":
        from .MIRPlaqueTileAnalysis import MIRPlaqueTileAnalysis
        return MIRPlaqueTileAnalysis
    if name == "MIRLMDExtractionMask":
        from .MIRLMDExtractionMask import MIRLMDExtractionMask
        return MIRLMDExtractionMask
    raise AttributeError(name)
