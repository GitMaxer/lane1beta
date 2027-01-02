"""Actual wrapper negative controls for ontology admission scope."""
import argparse,copy,hashlib,json,random
from pathlib import Path
import numpy as np
import torch
from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.integrated import IntegrationConfig
from ziwago.app.data import TokenizedDialogPair
from probe import clock,thash,PIN,ASSETS
def run(a):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    random.seed(139);np.random.seed(139);torch.manual_seed(139)
    o=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=139,cortical_shape=(4,256),speech_representation='coincidence',
                     auto_load_checkpoint=False,integration_config=IntegrationConfig(language_full_window=True))
    c=o.core_organism;on=o.emergent_ontology;seen=[];original=on.register_training_pair
    def track(stim,resp,lr=1.5):
        d=original(stim,resp,lr=lr);seen.append({'prompt':stim,'response':resp,'disc':d});return d
    on.register_training_pair=track
    fixtures=[
      ('positive','joint',True,False,True,'train','observe amber near shelf','amber',True),
      ('isolated','hippocampus',True,False,True,'train','record cobalt near shelf','cobalt',False),
      ('heldout','joint',True,False,True,'test','check violet near shelf','violet',False),
      ('intermediate','joint',True,False,False,'train','write green near shelf','green field',False),
      ('continuation','joint',True,True,True,'train','follow silver near shelf','silver',False),
      ('disabled','joint',False,False,True,'train','measure coral near shelf','coral',False),
      ('positive2','joint',True,False,True,'train','review ochre near shelf','ochre',True)]
    rows=[]
    for i,(name,scope,learning,cont,final,split,p,r,should) in enumerate(fixtures):
        pair=TokenizedDialogPair('wave11-admission-'+name,c.encode_text(p),c.encode_text(r),split=split,is_continuation=cont,is_final=final)
        c.learning_enabled=learning;before=clock(c);n=len(seen);sll=int(c.spiking_language_loop.total_updates)
        state0=on.export_state_dict()
        result=o.train_wave_with_neuromodulator_reward([pair],i+1,training_modules=scope,query_preparation_mode='consistent')
        state1=on.export_state_dict()
        changed=(state0['schema_records']!=state1['schema_records'] or state0['canonical_anchors']!=state1['canonical_anchors'] or
                 set(state0['word_context_sdr'])!=set(state1['word_context_sdr']) or
                 any(not torch.equal(v,state1['word_context_sdr'][k]) for k,v in state0['word_context_sdr'].items() if k in state1['word_context_sdr']))
        record=dict(name=name,scope=scope,learning=learning,continuation=cont,final=final,split=split,
                    before=before,after=clock(c),sll_updates=int(c.spiking_language_loop.total_updates)-sll,
                    pair_statuses=[dict(pair_id=x['pair_id'],status=x['training_status'],module_updates=x['module_updates']) for x in result['pair_training_statuses']],
                    registered=copy.deepcopy(seen[n:]),ontology_changed=changed)
        assert bool(seen[n:])==should and changed==should
        rows.append(record);print(record,flush=True)
    with a.out.open('x') as f:json.dump(dict(source=PIN,seed=139,rows=rows,physical_ticks=clock(c)),f,ensure_ascii=False,indent=2);f.write('\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
