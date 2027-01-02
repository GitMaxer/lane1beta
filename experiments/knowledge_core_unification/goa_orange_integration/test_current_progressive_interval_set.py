from ..hkb.body import KnowledgeBody
from ..hkb.contract import decode,encode
from .test_current_contrastive_atlas import fixture
from .current_contrastive_atlas import fit_current_contrastive
from .current_contrastive_set import calibrate_current_contrastive_set,project_current_contrastive_set
from .current_progressive_interval_set import progressive_current_interval_set
from .round_progressive_directed import replay_rounds

def test_actual_current_calibrated_progressive_source_parity_and_cold():
    b,s,F,C,x,y,p=fixture(groups=20);raw=b.dumps()
    m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_full',regs=(.01,)).proof
    cal=calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode='rank',engine='union').proof
    q=dict(proof=cal,query=x[0],candidates=y[:4],query_group=18)
    exact=project_current_contrastive_set(b,**q,engine='union')
    v=progressive_current_interval_set(b,**q,budget_bits=2*4*2*8)
    assert set(v.guaranteed_numeric_inclusion)<=set(exact.candidates)<=set(v.possible)
    assert not v.exact_numeric_set or v.possible==exact.candidates
    assert v.source_calls==exact.source_calls==149 and v.source_bytes==exact.source_bytes and not v.execution_permitted
    d,c,rr=replay_rounds(v.round_wire,4,2);assert tuple(map(tuple,d))==tuple(z.depths for z in v.rows)
    assert progressive_current_interval_set(KnowledgeBody.loads(raw),**q,budget_bits=2*4*2*8)==v and b.dumps()==raw
    assert progressive_current_interval_set(b,**q,budget_bits=2*4*2*8,max_reads=148).source_calls==0

def test_actual_refused_candidate_requires_full_uncertainty_no_wasted_bits():
    b,s,F,C,x,y,p=fixture(groups=20);raw=b.dumps();m=fit_current_contrastive(b,namespace=b._owner.namespace,specs=s,fit=F,select=C[:12],mode='cross_diagonal',regs=(.01,)).proof
    cal=calibrate_current_contrastive_set(b,orientation=m,residual=C[12:],mode='rank',engine='union').proof
    for source in ('y:yheld0:0:0','y:yheld0:0:1'):
        obs=next(o for op,o in decode(raw,16<<20)['actions']if op=='write'and o['source']==source)
        b.write(encode(dict(obs,revision=1,present=False,after={})),expected_prior=0)
    r=progressive_current_interval_set(b,proof=cal,query=x[0],candidates=y[:4],query_group=18,budget_bits=2*4*2*8)
    assert r.status=='unresolved_candidate_inventory' and r.logical_cell_bits==0 and r.possible==tuple(z.anchor for z in y[:4]) and not r.guaranteed_numeric_inclusion
    assert r.rows[0].known_facets==() and y[0].anchor not in r.numeric_inventory
