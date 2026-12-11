"""Shared, mutually exclusive final IF QC categories (no segmentation changes)."""
QC_FLAGS = (
    "tissue_edge", "elongated", "irregular_shape", "dotted_chain",
    "below_min_equivalent_radius", "above_max_equivalent_radius",
    "low_local_contrast", "contrast_unavailable",
)
EXCLUSIVE_GROUPS = tuple(f"{flag}_only" for flag in QC_FLAGS) + (
    "multiple_qc_flags", "manual_exclusion", "other_qc_excluded",
)


def truth(value):
    return str(value).strip().lower() in {"true", "1", "1.0", "yes", "y", "t"}


def flag_set(value):
    return {p.strip() for p in str(value or "").split(",")
            if p.strip() and p.strip().lower() != "nan"}


def classify_exclusive_qc_group(row):
    """Use complete flags for grouping; active flags and curation for rejection."""
    required = {"all_qc_flags", "active_qc_flags", "final_accepted"}
    if not required <= row.keys():
        raise ValueError(f"Missing audit fields: {sorted(required - row.keys())}")
    if truth(row["final_accepted"]):
        return "accepted"
    if truth(row.get("manual_exclusion")) or row.get("manual_decision") == "exclude" or row.get("exclusion_reason") == "manual_exclusion":
        return "manual_exclusion"
    all_flags = flag_set(row["all_qc_flags"])
    active = flag_set(row["active_qc_flags"])
    if not active <= all_flags:
        raise ValueError("Active QC flags are not a subset of all QC flags")
    if len(all_flags) > 1:
        return "multiple_qc_flags"
    if len(all_flags) == 1 and all_flags == active:
        flag = next(iter(all_flags))
        if flag in QC_FLAGS:
            return flag + "_only"
    return "other_qc_excluded"
