"""Detached graph-local structural influence support certificate (Wave51/52).

No native source qualification/skip permission. The caller must establish
that both arms have identical initial values, common exogenous projected
support and coordinate-local dynamics: a row's effect depends only on its
own previous source value, destinations and fixed row parameters; zero
source has no effect; there are no global dependencies or other differences.
Identity retention is conservatively included. Only terminal read support is
certified; not actual utility values, whole-state parity or acceptance.
"""
from dataclasses import dataclass

_MAX_N = 4096
_MAX_EDGES = 65536
_MAX_TICKS = 512
_MAX_WORK = 8_000_000


def _index_tuple(values, n, name):
    if (type(values) is not tuple or len(values)>n
            or any(type(v) is not int or not 0<=v<n for v in values)
            or any(a>=b for a,b in zip(values,values[1:]))):
        raise ValueError(f"invalid sorted unique {name}")
    return values


@dataclass(frozen=True)
class StructuralInfluenceCertificate:
    n_nodes: int
    ticks: int
    final_reachable: tuple[int,...]
    final_possible_difference: tuple[int,...]
    terminal_read_support: tuple[int,...]
    no_terminal_read_influence: bool


def certify_structural_influence(*, old_rows, new_rows, changed_sources,
                                 initial_support, external_support_by_tick,
                                 terminal_read_support):
    """Explicit static directed adjacency, not derived from native owner.

    ``old_rows`` / ``new_rows`` contain sorted unique destination coordinates
    for every source; include every possible nonzero dependency. Declare all
    changed rows, even if changed only in weight/order rather than topology.
    Initial arms must have identical represented values, with given common
    support. Every supplied tick must contain all potential common externally
    driven destinations, including explicit empty tuples for observed silence.
    A projected input arrives after recurrence from the previous observation.
    Unknown/missing chronology or global coupling invalidates the contract.
    """
    if type(old_rows) is not tuple or not 1<=len(old_rows)<=_MAX_N:
        raise ValueError("invalid graph size")
    n=len(old_rows)
    if type(new_rows) is not tuple or len(new_rows)!=n:
        raise ValueError("new graph geometry mismatch")
    for row in old_rows+new_rows:
        _index_tuple(row,n,"row adjacency")
    if sum(map(len,old_rows))+sum(map(len,new_rows))>_MAX_EDGES:
        raise ValueError("edge budget exceeded")
    changed=_index_tuple(changed_sources,n,"changed rows")
    changed_set=set(changed)
    if any(a!=b and i not in changed_set for i,(a,b) in enumerate(zip(old_rows,new_rows))):
        raise ValueError("topology difference lacks declared changed source")
    initial=_index_tuple(initial_support,n,"initial support")
    keys=_index_tuple(terminal_read_support,n,"terminal read support")
    if (type(external_support_by_tick) is not tuple or
            not 1<=len(external_support_by_tick)<=_MAX_TICKS):
        raise ValueError("invalid explicit tick horizon")
    for frame in external_support_by_tick:
        _index_tuple(frame,n,"external support")
    union=tuple(set(a)|set(b) for a,b in zip(old_rows,new_rows))
    work_bound=len(external_support_by_tick)*(2*n+2*sum(map(len,union)))
    if work_bound>_MAX_WORK:
        raise ValueError("graph-horizon work budget exceeded")
    reach=set(initial);delta=set()
    def expand(support):
        result=set(support)
        for source in support:result.update(union[source])
        return result
    for frame in external_support_by_tick:
        # A changed row cannot originate a difference from an unreachable
        # zero source. Existing differences retain identity and propagate
        # through all old/new destinations, including unchanged slots.
        next_delta=expand(delta)
        for source in changed_set & reach:next_delta.update(union[source])
        reach=expand(reach)|set(frame)
        delta=next_delta
        assert delta<=reach
    return StructuralInfluenceCertificate(n,len(external_support_by_tick),
        tuple(sorted(reach)),tuple(sorted(delta)),keys,not bool(delta.intersection(keys)))
