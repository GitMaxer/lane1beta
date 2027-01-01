"""Final proof/exhaustion classification replay; no change to earlier timings."""
from pathlib import Path
from time import perf_counter
import json
from ..hkb.bound_world import report
from ..hkb.hybrid_benchmark import key
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_compact_sole_jan01.carrier import raw_cost
from ..purple_compact_structure_jan01.benchmark import check
from .benchmark import setup
from .recovery import recover,RecoveryPolicy
D=Path(__file__).parent

def run(seed,mode):
    prev=json.loads((D/f'case_{seed}.json').read_text());g,states,places,hot,new,raw,wire=setup(mode,seed,prev['n'],prev['regime'],prev['case'],prev['raw_cap'],prev['combined_cap']);cap=prev['combined_cap'];old=g.issued
    ops=tuple(Write(report('obs-'+w,'blue',w,states[w],place=places[w]),None)for w in new);d=g.commit(g.prepare(old,ops));assert d.source_seal==prev['rows'][mode]['source_root']and d.epoch==prev['rows'][mode]['epoch']and not old.current()
    try:g.issue(g.build_candidate(d),d)
    except ValueError:pass
    else:raise AssertionError('expected normal bounded pending')
    result=recover(g,d,expected_cap=cap,expected_raw_cap=raw,stages=('local','context','global'),policy=RecoveryPolicy(domain_bridge=mode=='bridge'));assert result['status']=='issued'and g.issued.current();keys=tuple(key(w,p)for w,p in places.items())+(key(new[0],('lab','absent',7)),);truth={k:factual(g.owner,_probe(k)).paired for k in keys if factual(g.owner,_probe(k)).paired.rows};p=q=0
    for i in range(0,len(keys),32):a,b=check(keys[i:i+32],g.issued.read_batch(keys[i:i+32]),truth);p+=a;q+=b
    ids={id(x)for x in g.issued.pages};reused=sum(id(x)in ids for x in old.pages);assert result['bounds']['raw_lower']<=sum(raw_cost(x.slots,x.width,x.geo)for x in g.issued.pages)and result['bounds']['combined_lower']<=g.allocation()['combined']
    out=dict(seed=seed,mode=mode,positive=p,negative=q,reused=reused,old_pages=len(old.pages),result=result);print(seed,mode,[(s['stage'],s['status'])for s in result['stages']],reused,p,q,flush=True);return out
if __name__=='__main__':
    out=[]
    for seed,mode in ((22737,'staged'),(22741,'staged'),(22729,'staged'),(22729,'bridge')):
        out.append(run(seed,mode));(D/'final_replay_results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
