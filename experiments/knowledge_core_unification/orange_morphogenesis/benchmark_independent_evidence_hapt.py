"""M374 actual participant-independent signed sensor evidence.
HAPT observed action transition annotations and raw before/after mean
sensor deltas; thresholded positive/negative observed propositions.
Independent group is actual participant, not inferred; duplicate same
participant control explicitly artificial. No universal action truth claim.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
from collections import defaultdict,Counter
from unittest.mock import patch
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA,PHRASES
from .typed_semantic_microzone import RelationAtlas
from .typed_relation_composition import TypedRelationComposition
from .independent_evidence_owner import EvidencePacket,IndependentEvidenceOwner
def packet(events,u,a):
    r=events[u,a];b=np.asarray(r['before'],dtype='<f8');z=np.asarray(r['after'],dtype='<f8');delta=z.mean(0)-b.mean(0);claims=[]
    for i,x in enumerate(delta):
        if abs(x)>=.05:claims.append(('delta_positive',f'channel:{i}',1 if x>0 else -1))
    raw=sha256(HAPT_SHA.encode()+r['source'].encode()+b.tobytes()+z.tobytes()).hexdigest();return EvidencePacket.observe(r['source'],f'participant:{u}',f'action:{a}',raw,claims)
def oracle(packets,s,target):
    groups=defaultdict(set)
    for p in packets:
        if p.subject==s:
            for r,t,v in p.claims:
                if r=='delta_positive' and t==target:groups[p.group].add(v)
    pos=tuple(sorted(k for k,v in groups.items() if v=={1}));neg=tuple(sorted(k for k,v in groups.items() if v=={-1}));mix=tuple(sorted(k for k,v in groups.items() if v=={1,-1}));status='conflict' if pos and neg else 'positive' if len(pos)>=2 else 'negative' if len(neg)>=2 else 'insufficient'
    return status,pos,neg,mix
def run(seed,events,users):
    rng=np.random.default_rng(seed);group=list(rng.permutation(users));fit,held=group[:20],group[20:];packets=[packet(events,int(u),a)for u in fit for a in PHRASES];targets=[f'channel:{i}'for i in range(6)];subjects=[f'action:{a}'for a in PHRASES];a=RelationAtlas(tuple(subjects+targets),('delta_positive:+','delta_positive:-'),seed,1024,packed=True,packed_popcount=True);o=IndependentEvidenceOwner(a,packets,min_groups=2);p=o.pin();keys=[(s,t)for s in subjects for t in targets]
    def check(packets,p):
        out={}
        for s,t in keys:
            r=o.query(s,'delta_positive',t,expected_pin=p);assert o.verify(r,expected_pin=p) and (r.status,r.positive_groups,r.negative_groups,r.mixed_groups)==oracle(packets,s,t)
            if r.status in ('positive','negative'):assert r.typed_witness is not None
            else:assert r.typed_witness is None
            out[s,t]=r
        return out
    before=check(packets,p);status=Counter(r.status for r in before.values());metrics=dict(held_observed=0,qualified=0,correct=0,wrong=0,majority_qualified=0,majority_correct=0,majority_wrong=0)
    for u in held:
        for act in PHRASES:
            x=packet(events,int(u),act)
            for _,t,v in x.claims:
                r=before[x.subject,t];metrics['held_observed']+=1
                if r.status in ('positive','negative'):
                    metrics['qualified']+=1;match=(r.status=='positive')==(v==1);metrics['correct']+=int(match);metrics['wrong']+=int(not match)
                pos,neg=len(r.positive_groups),len(r.negative_groups)
                if pos!=neg:
                    metrics['majority_qualified']+=1;match=(pos>neg)==(v==1);metrics['majority_correct']+=int(match);metrics['majority_wrong']+=int(not match)
    src=next(x for x in packets if x.claims);duplicates=[EvidencePacket.observe(f'duplicate:{i}',src.group,src.subject,src.raw_pin,src.claims) for i in range(10)]
    with patch('experiments.knowledge_core_unification.orange_morphogenesis.typed_relation_composition.TypedRelationComposition.replace_source',side_effect=RuntimeError('injected late fault')):
        try:o.add(duplicates[0],expected_pin=p)
        except RuntimeError:pass
        else:raise AssertionError('late fault must refuse')
    assert o.pin()==p and check(packets,p)==before
    for dup in duplicates:p=o.add(dup,expected_pin=p);packets.append(dup)
    after=check(packets,p);assert all((x.status,x.positive_groups,x.negative_groups,x.mixed_groups)==(after[k].status,after[k].positive_groups,after[k].negative_groups,after[k].mixed_groups) for k,x in before.items())
    # Withdraw actual independent participants on one conflicting proposition;
    # all same-group duplicate packets for that subject also withdraw so a
    # participant cannot survive through copied evidence. Other subject
    # groups remain exactly identical.
    conflict=next((k,r)for k,r in after.items() if r.status=='conflict');(s,t),r=conflict;minor=set(r.positive_groups if len(r.positive_groups)<=len(r.negative_groups) else r.negative_groups)
    retire=[x for x in packets if x.subject==s and x.group in minor];prev=p
    for x in retire:p=o.withdraw(x.source,expected_pin=p,expected_source=x.digest());packets.remove(x)
    final=check(packets,p);assert all((r.status,r.positive_groups,r.negative_groups,r.mixed_groups)==(final[k].status,final[k].positive_groups,final[k].negative_groups,final[k].mixed_groups) for k,r in after.items() if k[0]!=s)
    assert all(not o.verify(r,expected_pin=p) for r in after.values())
    return dict(seed=seed,fit_participants=len(fit),held_participants=len(held),propositions=len(keys),initial_status=dict(status),held=metrics,duplicate_packets=10,duplicate_propositions_exact=len(keys),late_fault_unchanged=True,withdrawn_packets=len(retire),withdrawn_groups=len(minor),conflict_before='conflict',conflict_after=final[s,t].status,unrelated_propositions_exact=sum(k[0]!=s for k in keys),current_oracle_exact=len(keys),stale_receipts_refused=len(keys))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');panels=[]
    for seed in (374101,374111,374121):
        x=run(seed,events,users);panels.append(x);print(x,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual HAPT participant independent signed sensor evidence, controlled duplicated participant packets, explicit conflict, source revocation and held observation audit; no universal fact or language learning',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,license='CC BY 4.0',panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
