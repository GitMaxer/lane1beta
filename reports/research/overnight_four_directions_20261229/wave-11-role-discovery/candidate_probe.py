"""Apply the isolated patch and exercise real public Ziwago generation.
Run with PYTHONPATH pointing at patched copy, never the canonical checkout.
"""
import argparse,json,random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from probe import run,clock,thash,PIN
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.integrated import IntegrationConfig
from ziwago.app.data import TokenizedDialogPair
from ziwago.cognition.memory.role_filler import merge_role_bindings_for_utterance

def manual(a):
    random.seed(143);np.random.seed(143);torch.manual_seed(143)
    o=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=143,cortical_shape=(4,256),speech_representation='coincidence',
                     auto_load_checkpoint=False,integration_config=IntegrationConfig(language_full_window=True))
    c=o.core_organism;rows=[]
    train=[('store sealed archive inside cabinet','archive'),('scan sealed folder inside cabinet','ready'),
           ('open red directory during setup','directory'),('check red folder during setup','ready')]
    for i,(p,r) in enumerate(train):
        pair=TokenizedDialogPair('patch-manual-'+str(i),c.encode_text(p),c.encode_text(r));start=clock(c);updates=int(c.spiking_language_loop.total_updates)
        result=o.train_wave_with_neuromodulator_reward([pair],i+1,training_modules='joint',query_preparation_mode='consistent')
        rows.append(dict(before=start,after=clock(c),sll_updates=int(c.spiking_language_loop.total_updates)-updates,
                         status=result['pair_training_statuses'][0]['training_status'],
                         role_map=dict(c.role_filler_binder.dynamic_stdp_role_map)))
    q='store sealed folder inside cabinet'
    assert c.role_filler_binder.dynamic_stdp_role_map['folder']=='directory'
    assert o.emergent_ontology.discover_emergent_role_bindings(q)['archive'][0]=='folder'
    c.online_learning_enabled=False;c.learning_enabled=False
    c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    before=clock(c);sll=int(c.spiking_language_loop.total_updates)
    observed=[];b=c.role_filler_binder;original=b.rewrite_utterance_to_canonical_for_ca3
    def capture(txt,bindings):
        r=original(txt,bindings);observed.append((txt,dict(bindings),r));return r
    b.rewrite_utterance_to_canonical_for_ca3=capture
    try:r=o.generate_response(q,max_tokens=1,role_filler_bindings={'manual_role':'folder'},query_preparation_mode='consistent')
    finally:b.rewrite_utterance_to_canonical_for_ca3=original
    after=clock(c)
    assert r['role_filler_bindings_applied']=={'manual_role':'folder'}
    assert observed[0][2]=='store sealed manual_role inside cabinet'
    rejects=[]
    for name,f in [('wrapper',lambda:o.generate_response(q,max_tokens=1,role_filler_bindings={'a':'folder','b':'Folder'})),
                   ('flat',lambda:c.pure_neural_generate_response(q,max_tokens=1,role_filler_bindings={'a':'folder','b':'Folder'}))]:
        tick=clock(c);u=int(c.spiking_language_loop.total_updates)
        try:f()
        except ValueError as exc:
            assert 'conflicting explicit roles' in str(exc)
            rejects.append(dict(path=name,error=str(exc),before=tick,after=clock(c),updates_before=u,updates_after=int(c.spiking_language_loop.total_updates)))
        else:raise AssertionError('conflict admitted')
        assert tick==clock(c) and u==int(c.spiking_language_loop.total_updates)
    return dict(training=rows,manual=dict(before=before,after=after,applied=r['role_filler_bindings_applied'],rewrite=observed[0],updates_before=sll,updates_after=int(c.spiking_language_loop.total_updates)),rejections=rejects,physical_ticks=clock(c),sll_updates=sum(x['sll_updates'] for x in rows))
def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cfg=SimpleNamespace(assets=a.assets,fixture='base',mode='consistent',kinds=('supported','ambiguous','unrelated'),arms=('stock',))
    result=run(cfg,142)
    old=json.loads(a.baseline.read_text())['runs'][0]
    assert old['training']==json.loads(json.dumps(result['training'])) and old['ledger_sha256']==result['ledger_sha256']
    prior={r['index']:r for r in old['queries'] if r['arm']=='priority'}
    for r in result['queries']:
        original=prior[r['index']]
        for key in ('applied','query','rewrites','decoder','output','physical_ticks','before','after'):
            assert json.loads(json.dumps(r[key]))==original[key],(r['index'],key)
    m=manual(a)
    out=dict(base_source=PIN,patched_runtime_source_sha256=runtime_source_sha256(),live_priority_hook_parity=len(result['queries']),native_run=result,manual=m,
             physical_ticks=result['physical_ticks']+m['physical_ticks'],sll_updates=result['sll_updates']+m['sll_updates'])
    a.out.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
