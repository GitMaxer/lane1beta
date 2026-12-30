"""Pure assignment rule for Blue03M context-geometry controls."""


def rotation_context(binding: str, assignment: str) -> str | None:
    """Return the location whose observed source geometry receives rotation."""
    if assignment not in ("true", "swapped"):
        raise ValueError("fixed geometry assignment")
    if binding == "scope_only":
        return None
    if binding != "event_geometry":
        raise ValueError("fixed event geometry binding")
    return "south" if assignment == "true" else "north"
