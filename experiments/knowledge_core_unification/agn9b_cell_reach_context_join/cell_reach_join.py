"""Diagnostic-only cell-resolved join of actual comparator receipts.

A sister's witnessed contrast defines a retrospective missing sign.
Never return this diagnostic to fitting or acquisition.
"""
import numpy as np
from pair_local import observed
from exact_reach import add

ARMS=('local','shared','shared_sham','shared_conditioned','shared_open','shared_shuffled_open')
def norm(r,k): return np.asarray(r[k])
def count(m): return int(np.count_nonzero(m))
def join_group(group, stats):
    if len(group)!=4 or any(set(x)!={'base',*ARMS} for x in group):
        raise ValueError('four complete physical presentations required')
    refs=[x['base'] for x in group]
    for j in (0,2):
        sibling=2-j
        zones=set(refs[j])&set(refs[j+1])&set(refs[sibling])&set(refs[sibling+1])
        for z in zones:
            t,_,_=observed(refs[sibling][z],refs[sibling+1][z])
            context=[observed(refs[k][z],refs[k+2][z])[0] for k in (0,1)]
            for k in (0,1):
                a=refs[j+k][z]; sign=t*(1 if k==0 else -1)
                sp=norm(a,'spikes')!=0
                miss=((sign>0)&~sp)|((sign<0)&sp)
                valid=miss&norm(a,'reach_valid');possible=miss&norm(a,'reach_possible')
                ctx=context[k]*(1 if j==0 else -1)
                conflict=possible&(ctx*sign<0)
                add(stats.setdefault('sister',{}),dict(missing=count(miss),certified=count(valid),possible=count(possible),context_conflict=count(conflict),context_compatible=count(possible&~conflict)))
                for arm in ARMS:
                    if z not in group[j+k][arm]:raise RuntimeError('same presentation route mismatch')
                    b=group[j+k][arm][z]
                    ba=norm(b,'margin')-norm(a,'margin')
                    cg=norm(b,'conductance')-norm(a,'conductance')
                    corrected=((norm(b,'spikes')!=0)==(sign>0))&possible
                    kept=possible&norm(b,'open')
                    # signs on real emitted events, not predicted events
                    vals=dict(targets=count(possible),conductance_changed=count(possible&(cg!=0)),
                              open=count(kept),margin_toward=count(kept&(ba*sign>0)),
                              margin_away=count(kept&(ba*sign<0)),margin_equal=count(kept&(ba==0)),
                              corrected=count(corrected),corrected_context_compatible=count(corrected&~conflict),
                              corrected_context_conflict=count(corrected&conflict))
                    add(stats.setdefault(arm,{}),vals)
                shared=group[j+k]['shared'][z]
                still=possible&((norm(shared,'spikes')!=0)!=(sign>0))
                for arm in ('shared_open','shared_shuffled_open'):
                    b=group[j+k][arm][z];ba=norm(b,'margin')-norm(shared,'margin')
                    cg=norm(b,'conductance')-norm(shared,'conductance')
                    kept=still&norm(shared,'open')&norm(b,'open')
                    corrected=((norm(b,'spikes')!=0)==(sign>0))&still
                    add(stats.setdefault(arm+'_vs_shared',{}),dict(targets=count(still),conductance_changed=count(still&(cg!=0)),open=count(kept),
                        margin_toward=count(kept&(ba*sign>0)),margin_away=count(kept&(ba*sign<0)),margin_equal=count(kept&(ba==0)),corrected=count(corrected),corrected_context_compatible=count(corrected&~conflict),corrected_context_conflict=count(corrected&conflict)))
