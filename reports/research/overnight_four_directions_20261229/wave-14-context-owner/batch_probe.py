import argparse,copy,json,time
from pathlib import Path
import torch
from context_live import train,BASE,DUMMY,NOVEL
from conditional import Ledger
from batch_ledger import admit_many
from probe import clock,PIN
def run(a,seed):
    o,c,h,hf,owners,data=train(a,seed,BASE[:4]);l=Ledger(h,c._id_to_token_raw,owners);ids=list(owners)
    def variants(w):
        t=w['eid'];return dict(a=[t],b=ids,c=[i for i in ids if i!=t],d=[t,t],e=[],f=ids[:5])
    samples=[(w['source'],w['history'],w['onset'],variants(w)) for w in data]
    samples+=[('unknown',data[0]['history'],data[0]['onset'],variants(data[0])),
              (data[0]['source'],data[0]['history'],data[0]['onset']+1,variants(data[0]))]
    def scalar(H,items):return [{n:l.admit(H,x,r,t,ss) for n,ss in rr.items()} for x,r,t,rr in items]
    def batch(H,items):return [admit_many(l,H,x,r,t,rr) for x,r,t,rr in items]
    ref=scalar(h,samples);got=batch(h,samples);assert ref==got
    mh=copy.deepcopy(h);mh.episodes[0][0].add_(.01);assert scalar(mh,samples)==batch(mh,samples)
    rh=copy.deepcopy(h);rh.episodes.pop(0);assert scalar(rh,samples)==batch(rh,samples)
    times=[]
    for j in range(5):
        row={}
        for name,f in (('scalar',scalar),('batch',batch)) if j%2==0 else (('batch',batch),('scalar',scalar)):
            start=time.perf_counter();out=f(h,samples);row[name]=(time.perf_counter()-start)*1000;assert out==ref
        times.append(row)
    return dict(seed=seed,owners=len(data),physical_ticks=clock(c),sll=int(c.spiking_language_loop.total_updates),data=data,
                candidate_comparisons=len(samples)*6*3,times_ms=times,checks=ref)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=run(a,170);(a.dir/'batch.json').write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
