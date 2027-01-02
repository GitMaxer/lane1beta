import argparse,copy,json
from pathlib import Path
import torch
from context_live import train,observe,BASE,DUMMY,NOVEL
from conditional import Ledger
from witness import StrictLedger,seal,validated
from packed import pack
from probe import clock,sha,PIN
def run(a,seed):
    o,c,h,hf,owners,data=train(a,seed,BASE[:2]);vocab=c._id_to_token_raw
    for v in owners.values():v['history']=[seal(r) for r in v['history']]
    ledger=StrictLedger(h,vocab,owners);ids=list(owners);checks=[]
    def check(name,H,source,rows,onset,candidates,expected,L=ledger):
        v=L.admit(H,source,rows,onset,candidates);assert v==expected,(name,v,expected)
        checks.append(dict(name=name,result=v))
    w=data[0];target=w['eid'];x=w['source'];hist=w['history'];onset=w['onset']
    check('actual validated',h,x,hist,onset,ids,(target,'admitted'))
    check('not returned',h,x,hist,onset,ids[1:],(None,'not_returned'))
    check('gap',h,x,hist,onset+1,ids,(None,'invalid_observation'))
    check('missing',h,x,hist[1:],onset,ids,(None,'invalid_observation'))
    for field,val in [('text','tampered'),('ids',(1,2)),('input_sha','mutated'),('source_code',0),('ec','mutated'),('tick',hist[0]['tick']-1)]:
        rr=copy.deepcopy(hist);rr[0][field]=val
        check('tamper '+field,h,x,rr,onset,ids,(None,'invalid_observation'))
    # A consistent seal alone cannot change bytes away from the trusted tokenizer input.
    rr=copy.deepcopy(hist);rr[0]['text']='wrong';rr[0]=seal(rr[0])
    check('recomputed seal, inconsistent bytes',h,x,rr,onset,ids,(None,'invalid_observation'))
    # Independent runtime namespace mismatch and rebuild from all surviving admitted witnesses.
    dup=data[-2];evicted=data[-1]['eid'];idx=ids.index(evicted)
    check('same source and same history duplicate',h,dup['source'],dup['history'],dup['onset'],[dup['eid']],(None,'ambiguous'))
    dh=copy.deepcopy(h);dh.vsa_dht._evict_episode(evicted)
    check('independent dht eviction',dh,x,hist,onset,ids,(None,'stale'))
    rh=copy.deepcopy(h);rh.episodes.pop(idx)
    check('independent resident eviction',rh,x,hist,onset,ids,(None,'stale'))
    dh.episodes.pop(idx);check('complete removal old epoch',dh,x,hist,onset,ids,(None,'stale'))
    new=StrictLedger(dh,vocab,{eid:v for eid,v in owners.items() if eid!=evicted})
    check('duplicate removed, complete rebuild',dh,dup['source'],dup['history'],dup['onset'],[dup['eid']],(dup['eid'],'admitted'),new)
    mh=copy.deepcopy(h);mh.episodes[0][5]['key']=mh.episodes[1][5]['key']
    check('native key mutation',mh,x,hist,onset,ids,(None,'stale'))
    ah=copy.deepcopy(h);ah.episodes[0][0].add_(.01)
    check('candidate population mutation',ah,x,hist,onset,ids,(None,'stale_candidate'))
    # No read of response IDs in query ranking. Public generation after fresh actual observations
    # will use this guard only in a subsequent integration experiment.
    return dict(seed=seed,owners=len(data),physical_ticks=clock(c),sll=int(c.spiking_language_loop.total_updates),data=data,checks=checks)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=run(a,167);(a.dir/'lifecycle.json').write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
