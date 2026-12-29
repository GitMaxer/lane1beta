"""Frozen historical actual writer-cue control, separate from current public query."""
import argparse,json
from pathlib import Path
import torch
from competition import *
from followup import reconstruct
from local_rules import policies

def run(path):
    d=json.load(open(path));m=d['metadata'];bank,source,audit=reconstruct(m)
    extra=policies(bank,m['writes'],[a['i'] for a in m['admissions'] if a['event']['accepted']],source)
    arms={k:(bank,k) for k in ARMS};arms.update(extra)
    queries={(q['owner'],q['noise']):q for q in d['queries'] if q['owner'] is not None and q['arm']=='stock'}
    rows=[]
    for i,rec in enumerate(m['admissions']):
        for noise in (0.,.20,.50):
            x=torch.tensor(rec['source']['cue']).unsqueeze(0)
            x=noisy(x,noise,m['seed']*10000+i)
            q=queries[(i,0.)];steps=q['records'][q['pre']['record_index']]['steps']
            pre=pre_score(x,bank.anchors,i);v={}
            for name,(b,arm) in arms.items():
                out,metrics,_=retrieve(b,x,steps,arm)
                v[name]=dict(score=score(out,b.anchors,i),sha=sha_tensor(out),metrics=metrics)
            rows.append(dict(seed=m['seed'],index=i,noise=noise,pre=pre,arms=v))
    return dict(seed=m['seed'],rows=rows)
def sha_tensor(x):
    import hashlib
    return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()
def summarize(rows):
    out={}
    for noise in (0.,.2,.5):
        rr=[r for r in rows if r['noise']==noise]
        result={'pre':dict(n=len(rr),unique=sum(r['pre']['unique'] for r in rr),target=sum(r['pre']['target'] for r in rr)/len(rr),
                           margin=sum(r['pre']['margin'] for r in rr)/len(rr))}
        for arm in rr[0]['arms']:
            vals=[r['arms'][arm]['score'] for r in rr]
            result[arm]=dict(n=len(rr),unique=sum(x['unique'] for x in vals),target=sum(x['target'] for x in vals)/len(rr),
                             margin=sum(x['margin'] for x in vals)/len(rr),gain=sum(x['target']-r['pre']['target'] for x,r in zip(vals,rr))/len(rr),
                             negative_margin=sum(x['margin']<0 for x in vals))
        out[str(noise)]=result
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);runs=[run(p) for p in a.paths]
    groups={}
    for name in ('cal','held'):
        rows=[r for path,run in zip(a.paths,runs) if Path(path).stem.startswith(name) for r in run['rows']]
        if rows:groups[name]=summarize(rows)
    a.out.write_text(json.dumps(dict(metrics=groups,runs=runs),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
    print(json.dumps({k:{n:{a:(v['unique'],v['n'],round(v['target'],3),round(v.get('gain',0),3)) for a,v in x.items()} for n,x in m.items()} for k,m in groups.items()},indent=2))
