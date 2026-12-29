"""Frozen replay of additional local-field / owner-normalized alternatives on actual receipts."""
import argparse,collections,hashlib,json
from pathlib import Path
import torch
from competition import *
from local_rules import policies
def sha(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def reconstruct(metadata):
    writes=metadata['writes'];cap=metadata['capacity'];n=len(writes[0]['code'])
    w=torch.zeros(n,n);seq=torch.zeros(n,n)
    phases=collections.Counter();same=collections.Counter();trans=collections.Counter()
    masses=[];clipped=0
    for i,v in enumerate(writes):
        xi=torch.tensor(v['code']);dw=torch.outer(xi,xi)/n;dw.fill_diagonal_(0.)
        if i>=cap:w.mul_(cap/(cap+1.))
        w+=dw;clipped+=int((w.abs()>1.).sum());w.clamp_(-1.,1.)
        assert sha(w)==v['native_w_sha']
        phases[v['phase']]+=1
        cur=(xi>0).float()
        if v['prev'] is not None:
            prev=torch.tensor(v['prev'])
            dwseq=(torch.outer(cur,prev)-.30*torch.outer(prev,cur))/max(1.,float(cur.sum()));dwseq.fill_diagonal_(0)
            seq=(.995*seq+ .12*dwseq).clamp(-1.,1.)
            assert i>0 and torch.equal(prev,(torch.tensor(writes[i-1]['code'])>0).float())
            prior=writes[i-1];key=prior['phase']+'→'+v['phase']
            if prior['pair']!=v['pair']:key='cross_pair'
            elif prior['phase']==v['phase']=='motor' and prior['pos']!=v['pos']:key='motor_token_boundary'
            trans[key]+=1
            if torch.equal(cur,prev):same[key]+=1
        else:trans['reset']+=1
        assert sha(seq)==v['native_seq_sha']
        masses.append((cap/(cap+1.))**(len(writes)-1-max(i,cap-1)))
    assert sha(w)==metadata['weights']['w_ca3'] and sha(seq)==metadata['weights']['w_ca3_seq']
    p_mass=collections.defaultdict(float);per_pair=collections.defaultdict(float)
    for rec,m in zip(writes,masses):p_mass[rec['phase']]+=m;per_pair[rec['pair']]+=m
    onboard=[v for v in metadata['admissions'] if v['event']['accepted']]
    src=torch.tensor([a['source']['cue'] for a in onboard]).unsqueeze(1)
    all_rows=torch.tensor([v['cue'] for v in writes]).unsqueeze(1)
    bank=build(w,seq,torch.zeros_like(w),src,all_rows,[v['prompt'] for v in onboard])
    sym=(seq+seq.T)/2;anti=(seq-seq.T)/2
    audit=dict(n_writes=len(writes),capacity=cap,per_write_decay=cap/(cap+1.),first_to_last_coeff=masses[0]/masses[-1],
               source_weight_mass=p_mass['source'],motor_weight_mass=p_mass['motor'],source_mass_fraction=p_mass['source']/sum(masses),
               pair_masses=dict(per_pair),phase_counts=dict(phases),transition_counts=dict(trans),identical_transition_counts=dict(same),
               seq_symmetric_energy=float(sym.square().sum()/seq.square().sum()),seq_antisymmetric_energy=float(anti.square().sum()/seq.square().sum()),
               clipped_entries=clipped,unique_source_codes=len(torch.unique(bank.anchors,dim=0)),source_codes=len(bank.anchors))
    return bank,src,audit
def evaluate(path):
    d=json.load(open(path));m=d['metadata'];bank,source,audit=reconstruct(m)
    extra=policies(bank,m['writes'],[v['i'] for v in m['admissions'] if v['event']['accepted']],source)
    rows=[]
    for q in d['queries']:
        if q['arm']!='stock':continue
        r=q['records'][q['pre']['record_index']];x=torch.tensor(r['cue']).unsqueeze(0)
        row=dict(seed=q['seed'],index=q['index'],owner=q['owner'],noise=q['noise'],pre=q['pre_score'],arms={})
        for name,(b,arm) in extra.items():
            out,metric,_=retrieve(b,x,r['steps'],arm);row['arms'][name]=dict(score=score(out,b.anchors,q['owner']),sha=sha(out),metric=metric,active=float(out.mean()))
        rows.append(row)
    return dict(seed=m['seed'],audit=audit,rows=rows)
def metrics(rows):
    out={}
    for arm in rows[0]['arms']:
        ans={}
        for noise in (0.,.20):
            q=[r for r in rows if r['owner'] is not None and r['noise']==noise]
            x=[r['arms'][arm]['score'] for r in q]
            ans[str(noise)]=dict(n=len(q),unique=sum(v['unique'] for v in x),target=sum(v['target'] for v in x)/len(x),
                                 margin=sum(v['margin'] for v in x)/len(x),gain=sum(v['target']-r['pre']['target'] for v,r in zip(x,q))/len(x))
        out[arm]=ans
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);runs=[evaluate(x) for x in a.paths]
    groups={}
    for name in ('cal','held'):
        rows=[r for path,run in zip(a.paths,runs) if Path(path).stem.startswith(name) for r in run['rows']]
        if rows:groups[name]=metrics(rows)
    a.out.write_text(json.dumps(dict(runs=runs,metrics=groups),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in groups.items()},indent=2))
