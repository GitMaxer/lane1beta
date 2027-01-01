"""Independent replay of live four-zone physical carrier, no current authority issuance."""
from dataclasses import asdict
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,append_epoch,validate
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start
from experiments.knowledge_core_unification.yellow.y563.audit import audit_segment,tree,eq,raw
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y620.carrier import phys_digest
def audit_four(r,q,m):
    p0=q.validate(m);h=p0.h();mask=h>0;n=int(mask.sum());tt=[tree(t) for t in r['trees']]
    g=choose(mask,tuple(len(valid(t)) for t in tt),safety(r['initial_chemistry']),active_cap=2);cs,p=build(q,m,g,tt,budget_multiple=1.)
    assert eq(asdict(g),r['geometry']) and eq(asdict(p),r['plan']) and r['source_pin']==p0.source_pin and r['h_sha']==p0.h_sha
    t=r['baseline_clock'];s=start(p,t[0]);l=begin(q,m,t[0],p.budget,p.scale);seg=r['segment'];assert seg['baseline']==r['baseline'] and seg['start']==t
    _,a=audit_segment(dict(trees=r['trees'],weight=r['post_weight']),cs,p,r['mode'],seg,s)
    assert eq(a,r['audit']) and a['committed']==r['physical_ticks'] and a['speculative']==r['preview_ticks'];assert r['post_clock']==[t[0]+a['committed']]*2 and phys_digest(r)==r['physical_digest']
    values=None;observed=0;err=None;chain=None;field=False
    if r['mode']=='correct':
        ll=append_epoch(q,m,l,g,p,[row['receipt'] for row in seg['records']]) if seg['records'] else l
        v,seen=validate(q,m,ll);observed=int(seen.sum());err=float(np.max(abs(v-h)));chain=ll.chain
        field=np.array_equal(seen,mask) and err<=1e-4
        if field:values=v.astype('<f8').tobytes().hex()
    assert r['ledger_chain']==chain
    expected=dict(status='qualified_online_support' if field else 'refused',reason='live_four_zone_actual_measured_positive_support' if field else 'live_four_zone_control_or_incomplete',source_pin=p0.source_pin,field_sha=p0.h_sha,generation=q.generation,plan_sha=p.identity,native_sha=digest([r['physical_digest'],chain,r['post_owner_sha'],r['post_clock'],r['post_rng'],r['post_weight'],p0.source_pin,q.generation]),observed=observed,assigned=n,declared_structural_zeros=256-n,zero_mask_sha=sha256((~mask.reshape(2,128)).tobytes()).hexdigest(),max_error=err,values=values)
    assert eq(expected,r['typed_receipt']) and r['live_fence_post_exact'] and eq(r['live_fence'],dict(owner=r['post_owner_sha'],rng=r['post_rng'],clock=r['post_clock'],weight=r['post_weight'],source_pin=p0.source_pin,h_sha=p0.h_sha))
    return dict(committed=a['committed'],preview=a['speculative'],selected_parity=a['selected_exact'],inverse_checks=a['inverse_checks'],field=bool(field),field_error=err,observed=observed,required=n,native_sha=expected['native_sha'],physical_digest=r['physical_digest'],branch_mass=seg['spent'],live_fence_post_exact=True)
