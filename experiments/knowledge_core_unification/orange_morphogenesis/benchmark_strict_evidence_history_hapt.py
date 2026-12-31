"""M390 real HAPT raw-content identity; adversarial aliases explicitly artificial."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .hapt_observed_transitions import load,HAPT_SHA,PHRASES
from .benchmark_evidence_selective_hapt import packet
from .typed_semantic_microzone import RelationAtlas
from .independent_evidence_owner import EvidencePacket
from .independent_evidence_journal import IndependentEvidenceJournal
from .strict_evidence_history import StrictEvidenceHistory
def run(seed,events,users):
    ids=tuple([f'action:{a}'for a in PHRASES]+[f'channel:{i}'for i in range(6)])
    a=RelationAtlas(ids,('delta_positive:+','delta_positive:-'),seed,1024,packed=True,packed_popcount=True)
    order=np.random.default_rng(seed).permutation(users);first=packet(events,int(order[0]),7);role,target,sign=first.claims[0]
    alias=EvidencePacket.observe('artificial-rename','artificial-group',first.subject,first.raw_pin,first.claims)
    legacy=IndependentEvidenceJournal(a,[first]);q=legacy.add(alias,expected_pin=legacy.owner.pin());r=legacy.owner.query(first.subject,role,target,expected_pin=q);assert r.status in ('positive','negative') and r.typed_witness is not None
    strict=StrictEvidenceHistory(a,[first]);q=strict.pin();r=strict.query(first.subject,role,target,expected_pin=q);assert r.status=='insufficient'
    try:strict.add(alias,expected_pin=q)
    except ValueError:pass
    else:raise AssertionError
    assert strict.pin()==q
    # Current independent observations of 13 people.
    f=[packet(events,int(u),x) for u in order[:13] for x in PHRASES];s=StrictEvidenceHistory(a,f);q=s.pin()
    keys=[(subject,target)for subject in ids[:6]for target in ids[6:]]
    before={k:s.query(k[0],role,k[1],expected_pin=q)for k in keys}
    old=f[0];w=s.withdraw(old.source,expected_pin=q,expected_source=old.digest())
    now={k:s.query(k[0],role,k[1],expected_pin=w)for k in keys}
    # Neighbor receipt owner pin changes globally; compare semantic/source proof fields.
    def state(x):return (x.status,x.positive_groups,x.negative_groups,x.mixed_groups,x.observed_proofs)
    assert all(state(before[k])==state(now[k])for k in keys if k[0]!=old.subject)
    blob,d,inner=s.seal(expected_pin=w);t=time.perf_counter();z=StrictEvidenceHistory.restore(a,blob,expected_archive=d,expected_pin=w,expected_inner=inner);ms=(time.perf_counter()-t)*1e3
    for k in keys:assert z.query(k[0],role,k[1],expected_pin=w)==now[k]
    assert all(not z.verify(x,expected_pin=w)for x in before.values())
    retired_alias=EvidencePacket.observe('retired-alias','other-group',old.subject,old.raw_pin,old.claims)
    try:z.add(retired_alias,expected_pin=w)
    except ValueError:pass
    else:raise AssertionError
    fresh=packet(events,int(order[13]),7);assert z.add(fresh,expected_pin=w)==s.add(fresh,expected_pin=w)
    return dict(seed=seed,fit_sources=len(f),legacy_false_promotion=1,strict_alias_refusal=1,retired_alias_refusal=1,unaffected_exact=30,restored_exact=36,stale_receipt_refusal=36,fresh_source_identical=1,archive_bytes=len(blob),restore_ms=ms)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    events,users=load(a.assets/'hapt'/'hapt.zip');panels=[run(seed,events,users)for seed in (390101,390111,390121)];print(panels)
    a.out.write_text(json.dumps(dict(complete=True,scope='real HAPT raw exact hash alias intervention, artificial aliases; one M377 journal authority, no authentication or native semantics',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
