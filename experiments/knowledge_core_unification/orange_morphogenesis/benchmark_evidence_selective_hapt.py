"""M389: participant-disjoint FIT/CAL/HELD HAPT selective prediction.
Fixed score modes, all evaluated; no selected mode on HELD. Equal-coverage
comparison uses fractional tie interpolation of ranked confidence, not
labels to choose admitted observations. No participant-level claim beyond
the declared exchangeability assumptions; repeated panels overlap.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from .hapt_observed_transitions import load,HAPT_SHA,PHRASES
from .typed_semantic_microzone import RelationAtlas
from .independent_evidence_owner import EvidencePacket,IndependentEvidenceOwner
from .evidence_predictive_lease import EvidencePredictiveLease,confidence

def packet(events,u,a):
    r=events[u,a];b=np.asarray(r['before'],dtype='<f8');z=np.asarray(r['after'],dtype='<f8')
    dx=z.mean(0)-b.mean(0)
    # No source name in this exact raw content digest.
    return EvidencePacket.observe(r['source'],f'participant:{u}',f'action:{a}',sha256(HAPT_SHA.encode()+b.tobytes()+z.tobytes()).hexdigest(),[('delta_positive',f'channel:{i}',1 if x>0 else -1)for i,x in enumerate(dx) if abs(x)>=.05])

def matched(rows,n):
    # Expected errors after random tie-breaking, at exactly n selected.
    total=0.;left=n
    for s in sorted({s for s,_ in rows},reverse=True):
        group=[e for x,e in rows if x==s];take=min(left,len(group))
        total+=take*sum(group)/len(group);left-=take
        if not left:break
    return total if left==0 else None

def run(seed,events,users):
    groups=list(np.random.default_rng(seed).permutation(users));fit,cal,held=groups[:13],groups[13:22],groups[22:]
    def rows(group):return [packet(events,int(u),a) for u in group for a in PHRASES]
    f,c,h=map(rows,(fit,cal,held))
    ids=tuple([f'action:{a}'for a in PHRASES]+[f'channel:{i}'for i in range(6)])
    atlas=RelationAtlas(ids,('delta_positive:+','delta_positive:-'),seed,1024,packed=True,packed_popcount=True)
    owner=IndependentEvidenceOwner(atlas,f);op=owner.pin()
    leases={m:EvidencePredictiveLease(owner,c,expected_owner=op,mode=m,alpha=.2)for m in ('fraction','margin','wilson')}
    result={m:dict(admitted=0,errors=0,wrong_groups=set(),conflict_admitted=0,conflict_errors=0,threshold=l.threshold,marginal_bound=l.bound)for m,l in leases.items()}
    ranked={m:[]for m in leases};total=0;strict_n=strict_err=major_n=major_err=0;strict_bad=set();major_bad=set()
    for p in h:
        for role,target,sign in p.claims:
            total+=1;r=owner.query(p.subject,role,target,expected_pin=op)
            strict=(r.status in ('positive','negative') and r.typed_witness is not None)
            if strict:
                strict_n+=1;bad=(r.status=='positive')!=(sign==1);strict_err+=int(bad)
                if bad:strict_bad.add(p.group)
            guess,_=confidence(r,'fraction')
            if guess:
                major_n+=1;major_err+=int(guess!=sign)
                if guess!=sign:major_bad.add(p.group)
            for m,l in leases.items():
                pr=l.predict(p.subject,role,target,expected_pin=l.pin());assert l.verify(pr,expected_pin=l.pin()) and pr.evidence==r and not pr.execution_permitted
                if pr.sign:ranked[m].append((pr.score,int(pr.sign!=sign)))
                if pr.admitted:
                    result[m]['admitted']+=1
                    if r.status=='conflict':
                        result[m]['conflict_admitted']+=1;result[m]['conflict_errors']+=int(pr.sign!=sign)
                    if pr.sign!=sign:result[m]['errors']+=1;result[m]['wrong_groups'].add(p.group)
    for m,l in leases.items():
        result[m]['wrong_groups']=len(result[m]['wrong_groups'])
        result[m]['matched_strict_errors']=matched(ranked[m],strict_n)
        result[m]['matched_fraction_errors']=matched(ranked['fraction'],result[m]['admitted'])
        # CAL revoke invalidates only predictive view; fact owner remains exact.
        q=l.pin();p=c[0];before=owner.query(p.subject,'delta_positive','channel:0',expected_pin=op)
        l.withdraw_cal(p.source,expected_pin=q,expected_source=p.digest())
        assert l.predict(p.subject,'delta_positive','channel:0',expected_pin=q)is None and owner.query(p.subject,'delta_positive','channel:0',expected_pin=op)==before
    return dict(seed=seed,fit=len(fit),cal=len(cal),held=len(held),observed=total,strict=dict(admitted=strict_n,errors=strict_err,wrong_groups=len(strict_bad)),majority=dict(admitted=major_n,errors=major_err,wrong_groups=len(major_bad)),scores=result,cal_revoke_fact_unchanged=3)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    events,users=load(a.assets/'hapt'/'hapt.zip');panels=[]
    for seed in range(389101,389113):
        x=run(seed,events,users);panels.append(x);print(x,flush=True)
    a.out.write_text(json.dumps(dict(complete=True,scope='real HAPT participant-disjoint within each panel, repeated overlapping splits; predictive-only not factual admission or native semantics',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
