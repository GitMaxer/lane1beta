"""Final issuance-side raw cap guard replay on registered source sequences.
Performance of prior full interleaved cohorts remains separately reported.
"""
from pathlib import Path
from time import perf_counter
import json
from ..hkb.hybrid_benchmark import key
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_delta_issuance_jan01.directory import seal,records
from .benchmark import ScaleArm,operations,check
D=Path(__file__).parent

def run(tag):
    w=json.loads((D/(tag+'.json')).read_text());seed,n,regime=w['seed'],w['n'],w['regime'];t=perf_counter();a=ScaleArm('scale',seed,n,regime);a.gate.combined_budget=w['cap'];ops,ids=operations(a,n,seed);keys=tuple(key(x,a.places[x])for x in a.states)+(key('spare',a.places[ids[0]]),key('spare',('lab','missing',7)));out=[]
    for (phase,op),prior in zip([('initial',None)]+ops,w['phases'],strict=True):
        u=a.update(op,cap_probe=phase=='single_witness')if op is not None else {};g=a.gate;assert phase==prior['phase']and seal(g.issued.root)==prior['source_root']and g.issued.epoch==prior['epoch']and g.allocation()['combined']<=w['cap'];assert set(g.issued.memory._index)==set(records(g.issued.root));assert g.issued.memory.stats['structural_cost']<=a.policy.layout_budget
        truth={k:factual(a.body,_probe(k)).paired for k in keys if factual(a.body,_probe(k)).paired.rows};p=q=0
        for i in range(0,len(keys),32):x,y=check(keys[i:i+32],g.issued.read_batch(keys[i:i+32]),truth);p+=x;q+=y
        out.append(dict(phase=phase,epoch=g.issued.epoch,root=seal(g.issued.root),positive=p,negative=q,update=u,combined=g.allocation()['combined'],raw_cost=g.issued.memory.stats['structural_cost']))
    return dict(tag=tag,seed=seed,n=n,regime=regime,build_ms=a.build_ms,elapsed_s=perf_counter()-t,phases=out)
if __name__=='__main__':
    out=[]
    for tag in ('main_22551','replay_v4_22553','main_22557'):
        out.append(run(tag));(D/'final_guard_results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(tag,out[-1]['elapsed_s'],sum(x['positive']for x in out[-1]['phases']),sum(x['negative']for x in out[-1]['phases']),flush=True)
