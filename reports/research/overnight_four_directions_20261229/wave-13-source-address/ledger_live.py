"""Use the strict byte-level ledger at natural native theta-gated literal read."""
import argparse,collections,copy,json,random
from pathlib import Path
import numpy as np
import torch
from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.integrated import IntegrationConfig
from ziwago.app.data import TokenizedDialogPair
from ziwago.app.tokenizer import _GPT2_BYTE_ENCODER,_worker_bpe_state
from layout import exact,raw
from structural import ref
from literal_ledger import LiteralLedger
from competition import *
from local_rules import storkey,variant
from shadow import frozen_index
from multiview import rotate
from live_structural import case
from probe import clock,PIN

def run(a,seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    o=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',
                     auto_load_checkpoint=False,integration_config=IntegrationConfig(language_full_window=True))
    c=o.core_organism;h=c.life.hippo.episodic;hf=copy.deepcopy(h);witness={};training=[];refs=[];owner_ids={}
    vocab,_,_=_worker_bpe_state()
    fixture=[('  literal key','ready',False),('literal key','ready',False),('archive 猫','ready',False),
             ('archive 猫','done',True),('archive 狗','ready',False),('file café','ready',False),('file cafe\u0301','ready',False)]
    for i,(p,r,alt) in enumerate(fixture):
        ids=[vocab[_GPT2_BYTE_ENCODER[x]] for x in b' '+p.encode()] if alt else exact(' '+p)
        assert raw(c._id_to_token_raw,ids)==b' '+p.encode()
        t=clock(c);s0=int(c.spiking_language_loop.total_updates);n=len(h.episodes)
        result=o.train_wave_with_neuromodulator_reward([TokenizedDialogPair('wave13-ledger-live-'+str(i),ids,c.encode_text(r))],i+1,training_modules='joint',query_preparation_mode='consistent')
        st=result['pair_training_statuses'][0]
        assert st['module_updates']['hippocampus']==1 and len(h.episodes)==n+1
        ep=h.episodes[-1];eid=ep[5]['dht_episode_id'];assert h.check_language_owner_addresses([(n,ep,eid)])[n]
        witness[eid]=p;owner_ids[eid]=tuple(ids);refs.append(ref(c,hf,p,'detail')[0])
        training.append(dict(eid=eid,source=p,alt=alt,before=t,after=clock(c),sll=int(c.spiking_language_loop.total_updates)-s0))
    ledger=LiteralLedger(h,c._id_to_token_raw,witness)
    x=torch.stack(refs);base=build(h.w_ca3,h.w_ca3_seq,h.w_ca3_assoc,x,x,list(witness.values()));bank=variant(base,w=storkey(x))
    ids=list(witness);source={eid:(base.anchors[i]>0).float() for i,eid in enumerate(ids)}
    code={eid:h.vsa_dht.vector_to_block_code(source[eid],2) for eid in ids};altcode={eid:h.vsa_dht.vector_to_block_code(rotate(source[eid]),2) for eid in ids}
    aux=frozen_index(h.vsa_dht,ids,code);alt=frozen_index(h.vsa_dht,ids,altcode)
    warm=(4-int(c.life.hippo.theta._token_index%8))%8;t0=clock(c);sll=int(c.spiking_language_loop.total_updates)
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    qrows=[];queries=list(dict.fromkeys(witness.values()))+['archive 鳥','file cafe']
    for i,txt in enumerate(queries):
        expected=[eid for eid,v in witness.items() if v==txt]
        for arm in ('detail','literal_guard'):
            row=case(o,hf,bank,aux,alt,source,owner_ids,collections.Counter(owner_ids.values()),txt,i,seed,arm,warm,ledger=ledger)
            row['expected']=expected;row['kind']='known' if len(expected)==1 else 'ambiguous' if expected else 'unknown'
            if arm=='literal_guard':
                for call in row['calls']:
                    if len(expected)!=1:assert not call['chosen']['top_episode_ids']
                    elif call['chosen']['top_episode_ids']:assert call['chosen']['top_episode_ids']==expected
            qrows.append(row)
    return dict(seed=seed,owners=len(training),training_ticks=t0,physical_ticks=t0+sum(r['ticks'] for r in qrows),sll=sll,training=training,rows=qrows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    runs=[run(a,s) for s in (161,162)];(a.dir/'ledger_live.json').write_text(json.dumps(dict(source=PIN,runs=runs),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
