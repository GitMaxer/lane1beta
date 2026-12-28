"""Conservative source-only closure on actually returned evidence."""
def observed_prefix_filter(accepted,requirements):
    # accepted already consists only of currently resident eligible IDs.
    # Do not backfill a missing predecessor or transfer scores between rows.
    observed={i for i,_ in accepted}
    kept=[];missing=[]
    for i,score in accepted:
        need=requirements.get(i)
        if need is None:raise ValueError("Selected episode has no attested temporal prefix")
        absent=tuple(j for j in need if j not in observed)
        if absent:missing.append((i,absent))
        else:kept.append((i,score))
    return kept,missing
