"""New actual native public consumer comparison: packed source lane vs DHT dual literal scope."""
import argparse,collections,json
from pathlib import Path
import torch
from live_structural import train,extend,case
from literal_ledger import LiteralLedger
from competition import *
from local_rules import storkey,variant
from shadow import frozen_index
from multiview import rotate
from probe import clock,PIN

def run(a,seed):
    o,hf,dat,refs=train(a,seed,'heldout');extend(o,hf,dat,refs);c=o.core_organism;h=c.life.hippo.episodic;dht=h.vsa_dht
    labels=[r['source'] for r in dat];ids=[r['eid'] for r in dat];x=torch.stack(refs['detail'])
    b=build(h.w_ca3,h.w_ca3_seq,h.w_ca3_assoc,x,x,labels);bank=variant(b,w=storkey(x))
    source={eid:(b.anchors[i]>0).float() for i,eid in enumerate(ids)}
    code={eid:dht.vector_to_block_code(source[eid],2) for eid in ids};altcode={eid:dht.vector_to_block_code(rotate(source[eid]),2) for eid in ids}
    aux=frozen_index(dht,ids,code);alt=frozen_index(dht,ids,altcode)
    owner_ids={r['eid']:tuple(r['ids']) for r in dat};counts=collections.Counter(owner_ids.values())
    ledger=LiteralLedger(h,c._id_to_token_raw,{r['eid']:r['source'] for r in dat})
    warm=(4-int(c.life.hippo.theta._token_index%8))%8
    t0=clock(c);sll=int(c.spiking_language_loop.total_updates)
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
    qrows=[];queries=list(dict.fromkeys(labels))+['record marker 鳥','packet result unknown','the teacher follows the pupil','file café unknown']
    for i,txt in enumerate(queries):
        expected=[r['eid'] for r in dat if r['source']==txt]
        for arm in ('stock','literal_guard','packed_guard'):
            row=case(o,hf,bank,aux,alt,source,owner_ids,counts,txt,i,seed,arm,warm,ledger=ledger)
            row['expected']=expected;row['kind']='known' if len(expected)==1 else 'ambiguous' if expected else 'unknown';qrows.append(row)
        a0,a1,a2=qrows[-3:]
        for v in (a1,a2):
            l=next(e for e in a0['events'] if e['phase']=='source');r=next(e for e in v['events'] if e['phase']=='source')
            assert all(l[k]==r[k] for k in ('input','ec','dg','ca3','context'))
        print('packed live',seed,i,len(qrows),flush=True)
    return dict(seed=seed,group='heldout',training_ticks=t0,physical_ticks=t0+sum(r['ticks'] for r in qrows),sll=sll,owners=len(dat),rows=qrows,warm=warm)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=run(a,163);(a.dir/'packed_live.json').write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
