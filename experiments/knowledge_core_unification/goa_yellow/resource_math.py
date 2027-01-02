"""Pure caller resource cap; no learner/native authority."""
def _integer(value: int, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def resource_cap(base_cap: int, *, atp_q8: int, ado_q8: int) -> int:
    """Optional *resource-only* modulation; caller must validate chemistry receipt.

    This monotone integer map never enlarges the original cap. It is not a
    physiological model and must not be used as evidence for a conclusion.
    """
    _integer(base_cap, "base_cap")
    for value, name in ((atp_q8, "atp_q8"), (ado_q8, "ado_q8")):
        _integer(value, name)
        if value > 256:
            raise ValueError(f"{name} exceeds Q8 unit interval")
    return base_cap * atp_q8 * (256 - ado_q8) // (256 * 256)
