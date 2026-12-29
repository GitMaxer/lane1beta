"""Actual native joint literal owner receipts, eviction and duplicate controls."""
import argparse,copy,json,random,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.integrated import IntegrationConfig
from ziwago.app.data import TokenizedDialogPair
from ziwago.app.tokenizer import _GPT2_BYTE_ENCODER,_worker_bpe_state
from layout import exact,raw
from literal_ledger import LiteralLedger
from probe import clock,PIN

def run(a,seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    o=ZiwagoOrganism(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',
                     auto_load_checkpoint=False,integration_config=IntegrationConfig(language_full_window=True))
    c=o.core_organism;h=c.life.hippo.episodic
    vocab,_,_=_worker_bpe_state();witness={};training=[]
    fixture=[('  literal key','ready',False),('literal key','ready',False),('archive 猫','ready',False),
             ('archive 猫','done',True),('archive 狗','ready',False),('file café','ready',False),('file cafe\u0301','ready',False)]
    for i,(p,r,alt) in enumerate(fixture):
        ids=[vocab[_GPT2_BYTE_ENCODER[x]] for x in b' '+p.encode()] if alt else exact(' '+p)
        assert raw(c._id_to_token_raw,ids)==b' '+p.encode()
        t=clock(c);sll=int(c.spiking_language_loop.total_updates);n=len(h.episodes)
        result=o.train_wave_with_neuromodulator_reward([TokenizedDialogPair('wave13-ledger-'+str(i),ids,c.encode_text(r))],i+1,training_modules='joint',query_preparation_mode='consistent')
        st=result['pair_training_statuses'][0]
        assert st['module_updates']['hippocampus']==1 and len(h.episodes)==n+1
        ep=h.episodes[-1];eid=ep[5]['dht_episode_id'];assert h.check_language_owner_addresses([(n,ep,eid)])[n]
        witness[eid]=p;training.append(dict(eid=eid,source=p,alt=alt,before=t,after=clock(c),sll=int(c.spiking_language_loop.total_updates)-sll))
    l=LiteralLedger(h,c._id_to_token_raw,witness)
    ids=list(witness);checks=[]
    def check(name,owner,text,candidates,expected):
        result=l.admit(owner,text,candidates);assert result==expected,(name,result,expected)
        checks.append(dict(name=name,result=result))
    check('exact_outer_spaces',h,fixture[0][0],ids,(ids[0],'admitted'))
    check('plain_distinct',h,fixture[1][0],ids,(ids[1],'admitted'))
    check('not_returned',h,fixture[0][0],ids[1:],(None,'not_returned'))
    check('same_bytes_alt_segmentation_ambiguous',h,'archive 猫',[ids[2]],(None,'ambiguous'))
    check('unknown',h,'archive 鳥',ids,(None,'unknown'))
    check('NFC distinct',h,'file café',ids,(ids[5],'admitted'))
    check('NFD distinct',h,'file cafe\u0301',ids,(ids[6],'admitted'))
    # Actual native DHT eviction and resident eviction separately, then joint
    # lifecycle. Rebuild only with explicit surviving admitted source receipts.
    dh=copy.deepcopy(h);dh.vsa_dht._evict_episode(ids[3])
    check('DHT independent eviction',dh,'archive 猫',ids,(None,'stale'))
    rh=copy.deepcopy(h);rh.episodes.pop(3)
    check('resident independent eviction',rh,'archive 猫',ids,(None,'stale'))
    dh.episodes.pop(3)
    check('both evicted still stale',dh,'archive 猫',ids,(None,'stale'))
    surviving={eid:p for eid,p in witness.items() if eid!=ids[3]}
    rebuilt=LiteralLedger(dh,c._id_to_token_raw,surviving)
    assert rebuilt.admit(dh,'archive 猫',[ids[2]])==(ids[2],'admitted')
    checks.append(dict(name='atomic rebuild unique',result=[ids[2],'admitted']))
    mh=copy.deepcopy(h);mh.episodes[0][5]['key']=mh.episodes[1][5]['key']
    check('native key mutation',mh,fixture[0][0],ids,(None,'stale'))
    ah=copy.deepcopy(h);ah.episodes[0][0].add_(.01)
    check('candidate population mutation',ah,fixture[0][0],ids,(None,'stale_candidate'))
    return dict(seed=seed,physical_ticks=clock(c),sll=int(c.spiking_language_loop.total_updates),owners=len(training),training=training,checks=checks)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    runs=[run(a,s) for s in (159,160)]
    (a.dir/'ledger.json').write_text(json.dumps(dict(source=PIN,runs=runs),ensure_ascii=False,indent=2)+'\n')
