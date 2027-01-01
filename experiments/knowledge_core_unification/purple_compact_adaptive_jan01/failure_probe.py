"""Controlled geometry-builder/cache failures; current source gate is real."""
from pathlib import Path
from unittest.mock import patch
import json
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_compact_walsh_jan01.benchmark import build_gates
from .benchmark import MODE_PATH,timed
from .decoder import CostModel,AdaptiveDecoder,Spec,DenseFactor
from .session import AdaptiveSession

def run(seed,n,regime,model):
    g,flat,states,places,receipts,fr,build=build_gates(seed,n,regime)
    # Choose largest actual geometry page by pre-outcome rank, not result.
    page=max(g.issued.memory.pages,key=lambda p:Spec.from_page(p).q)
    spec=Spec.from_page(page);key=page.slots[0].key;truth=factual(g.owner,_probe(key)).paired
    rows={}
    for backend in ('dense','walsh','walsh_transient'):
        c=AdaptiveDecoder(model,2<<20,32<<20,adapt=False);s=AdaptiveSession(g.issued,c);c.assignments[spec.key]=backend
        breaker='experiments.knowledge_core_unification.purple_compact_adaptive_jan01.decoder.build_factor'
        if backend=='dense':
            with patch.object(DenseFactor,'build',return_value=None):out,ms=timed(lambda:s.read_batch((key,)))
        else:
            with patch(breaker,return_value=None):out,ms=timed(lambda:s.read_batch((key,)))
        assert out[0][0]=='recovered'and _same_field(out[0][1],truth)
        assert c.stats['fallbacks']==1
        rows[backend]=dict(ms=ms,accounting=c.accounting(),status=out[0][0])
    c=AdaptiveDecoder(model,256<<10,1,adapt=False);s=AdaptiveSession(g.issued,c)
    out,ms=timed(lambda:s.read_batch((key,)));assert out[0][1]is None
    rows['strict_work']=dict(ms=ms,accounting=c.accounting(),status=out[0][0])
    c=AdaptiveDecoder(model,1,32<<20,adapt=False);s=AdaptiveSession(g.issued,c)
    out,ms=timed(lambda:s.read_batch((key,)));assert out[0][0]=='recovered'and _same_field(out[0][1],truth);assert c.accounting()['total_bytes']==0
    rows['metadata_fallback']=dict(ms=ms,accounting=c.accounting(),status=out[0][0])
    return dict(seed=seed,n=n,regime=regime,layout=spec.wire(),rows=rows)

if __name__=='__main__':
    model=CostModel.parse(json.loads(MODE_PATH.read_text()));r=[run(22071,24,'mixed',model),run(22073,18,'dense',model),run(22077,24,'skew',model)]
    Path(__file__).with_name('failure_results.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(json.dumps(r,indent=2))
