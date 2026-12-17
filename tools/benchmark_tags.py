"""Match Track 1 timing rows to their Nsight tree tags."""


def norm_tag(tag: str) -> str:
    # Track 2 also has a mem4_sibling_direct layout, which has no numeric tau.
    if not tag.startswith(("mem4_sa_", "mem4_meas_", "mem4_measured_")):
        return tag
    _, source, tau = tag.split("_", 2)
    if source == "measured":
        source = "meas"
    return f"mem4_{source}_{float(tau):g}"


def timing_tag(row: dict) -> str:
    if row["kind"] != "mem4":
        return row["kind"]
    return norm_tag(f"mem4_{row['p_source']}_{row['tau']}")
