"""Actual wrapper learned role outlives native schema eviction; fail closed on stale evidence."""
import argparse,copy,json,random
from pathlib import Path
import numpy as np
import torch
from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.integrated import IntegrationConfig
from ziwago.app.data import TokenizedDialogPair
from frame_guard import FrameGuard
from indexed import FrozenFrameIndex
from probe import clock,thash,PIN

def run(a,seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    o=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',
                     auto_load_checkpoint=False,integration_config=IntegrationConfig(language_full_window=True))
    c=o.core_organism;on=o.emergent_ontology;b=c.role_filler_binder
    on.max_schema_records=2;g=FrameGuard(2);learn=[];obs=[]
    original=on.register_training_pair
    def track(stim,resp,lr=1.5):
        d=original(stim,resp,lr=lr);obs.append((stim,resp,d));return d
    on.register_training_pair=track
    q='record mixing cobalt under pressure'
    fixtures=[('record mixing amber under pressure','amber'),('monitor mixing cobalt under pressure','ready'),
              ('review green foliage beside garden','foliage'),('open silver notebook before meeting','notebook')]
    stale=None;before_eviction=None
    for i,(p,r) in enumerate(fixtures):
        pair=TokenizedDialogPair('wave11-eviction'+str(i),c.encode_text(p),c.encode_text(r));before=clock(c);sll=int(c.spiking_language_loop.total_updates)
        result=o.train_wave_with_neuromodulator_reward([pair],i+1,training_modules='joint',query_preparation_mode='consistent');st=result['pair_training_statuses'][0]
        assert st['training_status'] in ('partially_trained','fully_trained') and len(obs)==i+1
        g.observe(st['pair_id'],obs[-1][0],obs[-1][1])
        learn.append(dict(index=i,prompt=p,response=r,stage=st['training_status'],module_updates=st['module_updates'],
                          sll_updates=int(c.spiking_language_loop.total_updates)-sll,before=before,after=clock(c),
                          schemas=[(sorted(x),sorted(y)) for x,y in on.schema_records],map=dict(b.dynamic_stdp_role_map),guard=g.analyze(q)))
        if i==1:
            before_eviction=g.analyze(q);stale=FrozenFrameIndex(g)
            assert before_eviction['bindings']=={'amber':'cobalt'} and stale.verify_on(g,q,before_eviction)
    assert 'cobalt' in b.dynamic_stdp_role_map and all('amber' not in x for va,vs in on.schema_records for x in va)
    assert not on.discover_emergent_role_bindings(q) and b.extract_slot_bindings(q)=={'amber':'cobalt'}
    assert not g.analyze(q)['bindings'] and not stale.verify_on(g,q,before_eviction)
    training_ticks=clock(c)
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False
    c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    original_extract=b.extract_slot_bindings;original_prepare=c._prepare_language_query; rrows=[]
    for arm in ('stock','guard'):
        prepared=[]
        def prepare(*args,**kwargs):
            out=original_prepare(*args,**kwargs);h=c.life._last_hippo.hippo
            prepared.append(dict(bindings=kwargs['role_filler_bindings'],resolved_sha=thash(c._decoder_query(out[0],out[1])),
                                 ec=thash(h.ec),dg=thash(h.dg),ca3=thash(h.ca3)))
            return out
        with c.evaluation_context():
            c._prepare_language_query=prepare
            if arm=='guard':b.extract_slot_bindings=lambda _:g.analyze(q)['bindings']
            before=clock(c)
            try:r=o.generate_response(q,max_tokens=1,query_preparation_mode='consistent')
            finally:c._prepare_language_query=original_prepare;b.extract_slot_bindings=original_extract
            after=clock(c)
            row=dict(arm=arm,before=before,after=after,query=prepared[0],
                     explicit=r['emergent_stdp_role_discoveries'],applied=r['role_filler_bindings_applied'])
            rrows.append(row)
        assert clock(c)==training_ticks
    assert rrows[0]['applied']=={'amber':'cobalt'} and rrows[1]['applied']=={}
    return dict(seed=seed,train=learn,query=rrows,stale_rejected=True,training_ticks=training_ticks,
                physical_ticks=training_ticks+sum(x['after']-x['before'] for x in rrows),sll_updates=sum(x['sll_updates'] for x in learn))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    runs=[run(a,s) for s in (140,141)]
    with a.out.open('x') as f:json.dump(dict(source=PIN,runs=runs,physical_ticks=sum(x['physical_ticks'] for x in runs)),f,ensure_ascii=False,indent=2);f.write('\n')
