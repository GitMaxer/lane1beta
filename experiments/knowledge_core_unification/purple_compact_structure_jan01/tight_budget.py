"""Equal actual source+M caps, whole-inventory admission vs honest refusal."""
from pathlib import Path
import json
from ..hkb.hybrid_benchmark import key
from ..hkb.bound_world import report
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_hkb_delta_issuance_jan01.directory import seal
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate,combined_cost
from ..purple_compact_walsh_jan01.benchmark import make
from .gate import StructuralGate
from .benchmark import ms,check,structural_cap,MODES

def run(seed,n,regime):
    b,states,places,_=make(seed,n,regime);flat=CompactGate(b,CodecPolicy(('sense',),seed,'flat','direct',structural_cap(n,regime),0,0),1<<30);base=flat.allocation()['combined'];keys=tuple(key(w,places[w])for w in states)
    truth={k:factual(b,_probe(k)).paired for k in keys};out=[]
    for multiplier in (1.,1.04,1.10):
        cap=int(base*multiplier);rows={}
        for mode in MODES:
            body,_,_,_=make(seed,n,regime);policy=CodecPolicy(('sense',),seed,'flat'if mode=='flat'else'compact','direct'if mode=='flat'else'sticky'if mode=='adaptive'else mode,structural_cap(n,regime),0 if mode=='flat'else 256<<10,0 if mode=='flat'else 128<<10)
            try:g,t=ms(lambda:StructuralGate(body,policy,cap)if mode=='adaptive'else CompactGate(body,policy,cap))
            except ValueError as exc:
                rows[mode]=dict(status='refused',positive=0,reason=str(exc));continue
            p=q=0
            for i in range(0,len(keys),16):x,y=check(keys[i:i+16],g.issued.read_batch(keys[i:i+16]),truth);p+=x;q+=y
            assert g.allocation()['combined']<=cap and g.owner.dumps()==b.dumps()and seal(g.issued.root)==seal(flat.issued.root)
            initial_bytes=g.allocation()['combined']
            # Exact single-witness change: M bytes/root same, source epoch grows.
            source=key('spare',places['datum-0000']);old=g.issued;ops=(Write(report('obs-spare','red','spare',states['datum-0000'],place=places['datum-0000']),None),)
            delta=g.commit(g.prepare(old,ops));candidate=g.build_candidate(delta);need=combined_cost(candidate,g.incidence,delta.root)['combined'];assert candidate.generation==old.generation and seal(delta.root)==seal(old.root)and delta.epoch>old.epoch
            pending=False
            try:r=g.issue(candidate,delta)
            except ValueError:
                pending=True;assert need>cap and not old.current()and g.pending is delta and g.issued.read_batch((source,))[0][1]is None
                r=g.issue(candidate,delta,budget=need)
            assert r.current()and g.allocation()['combined']<=g.combined_budget
            rows[mode]=dict(status='admitted',positive=p,negative=q,build_ms=t,initial_bytes=initial_bytes,single_witness_need=need,pending=pending,reissued=True)
        out.append(dict(multiplier=multiplier,cap=cap,rows=rows));print(seed,multiplier,[(m,r['status'],r.get('pending'))for m,r in rows.items()],flush=True)
    return dict(seed=seed,n=n,regime=regime,flat_base=base,results=out)
if __name__=='__main__':
    out=[];p=Path(__file__).with_name('tight_results.json')
    for args in ((22411,36,'skew'),(22413,36,'mixed'),(22417,18,'dense')):out.append(run(*args));p.write_text(json.dumps(out,indent=2)+'\n')
