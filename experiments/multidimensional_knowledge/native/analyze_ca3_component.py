"""Fixed detached analysis of authenticated repeat native CA3 component receipts.
Actual inputs/weights/output and independently reconstructed FP32 continuous
states distinguished. Counterfactuals are detached isolated components only;
never claim physical generator/readout improvement.
"""
import argparse,base64,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
import torch
from analyze_native_bridge import decode,summarize
def tensor(row):
    raw=base64.b64decode(row['bytes_b64'],validate=True)
    if hashlib.sha256(raw).hexdigest()!=row['sha256'] or row['dtype']!='torch.float32':raise RuntimeError('invalid native FP32 tensor')
    return torch.frombuffer(bytearray(raw),dtype=torch.float32).reshape(row['shape'])
def metric(m):
    m=np.asarray(m,dtype=np.float64).reshape(len(m),-1)
    dist=np.linalg.norm(m[:,None,:]-m[None,:,:],axis=-1)
    norm=np.linalg.norm(m,axis=1)
    pairs=dist[np.triu_indices(len(m),1)]
    return dict(unique=len({a.tobytes()for a in m}),n=len(m),mean_norm=float(norm.mean()),
                mean_pair_l2=float(pairs.mean()),min_pair_l2=float(pairs.min()),
                active_mean=float((m>0).sum(1).mean()),active_min=int((m>0).sum(1).min()),active_max=int((m>0).sum(1).max()))
def iterate(q,w,n,gain,variant):
    a=q.clone();assoc=q@w['w_ca3_assoc'].T;states=[]
    for _ in range(1 if variant=='one_step' else n):
        rec=a@w['w_ca3'].T;seq=a@w['w_ca3_seq'].T
        rr=2.*rec;ss=.35*seq;aa=2.*assoc;cc=gain*q
        if variant=='no_rec':rr=torch.zeros_like(rr)
        if variant=='no_seq':ss=torch.zeros_like(ss)
        if variant=='no_assoc':aa=torch.zeros_like(aa)
        if variant=='no_direct':cc=torch.zeros_like(cc)
        if variant=='center_rec':rr=rr-rr.mean(dim=-1,keepdim=True)
        if variant=='center_rec_assoc':
            rr=rr-rr.mean(dim=-1,keepdim=True);aa=aa-aa.mean(dim=-1,keepdim=True)
        drive=rr+ss+aa+cc;a=torch.tanh(drive)
        states.append((rec,seq,drive,a))
    return states,assoc
def role_cells(rows,features):
    valid=[(r,v) for r,v in zip(rows,features)if v is not None]
    tr=[(r,v)for r,v in valid if r['factors']['family']==0 and r['factors']['context']==0]
    out={}
    for fam,ctx in ((0,1),(1,0),(1,1)):
        te=[(r,v)for r,v in valid if r['factors']['family']==fam and r['factors']['context']==ctx]
        out[f'{fam}:{ctx}']={k:summarize(tr,te,k)for k in ('order','role','queried_mention')+(('identity',)if fam==0 else ())}
    return out
def analyze(path,panel,prior_path):
    with path.open()as f: raw=[json.loads(l)for l in f]
    if raw[0]['stage']!='weights' or raw[1]['stage']!='start' or raw[-1]['stage']!='terminal' or raw[-1]['rows']!=32 or raw[-1]['physical_ticks']!=192 or not raw[-1]['exact_restore']:raise RuntimeError('fixed complete actual component panel required')
    weights={k:tensor(v)for k,v in raw[0]['actual'].items()}
    pins={k:v['sha256']for k,v in raw[0]['actual'].items()}
    expected=json.loads(panel.read_text());prior=[json.loads(l)for l in prior_path.open()];old={r['case_id']:r for r in prior if r['stage']=='row'}
    rows=raw[2:-1]
    if len(rows)!=32 or len(expected)!=32:raise RuntimeError('wrong inventory')
    names=['native_cont','native_hard','one_step','no_rec','no_assoc','no_seq','no_direct','center_rec','center_rec_assoc']
    features={name:[]for name in ['projection','cue','native_cont','native_hard','hard_k16','hard_median','cue_residual','hard_plus_residual','hard_plus_cue']+names[2:]}
    hard_alts={name:[]for name in names}
    term=[];predicted=[];modality=[];all_ticks=0
    for row,e in zip(rows,expected):
        if row['case_id']!=e['case'] or row['prompt']!=e['prompt'] or row['factors']!=e['factors'] or row['mode']!='consistent':raise RuntimeError('inventory mismatch')
        if {k:v for k,v in row.items()if k!='component'}!=old[row['case_id']]:raise RuntimeError('full previous receipt mismatch')
        c=row['component'];assert c['weight_pins']==pins and len(c['retrieve'])==len(c['projection'])==len(c['dual'])==6
        for p,t in zip(c['projection'],c['retrieve']):
            q=tensor(t['cue']);a,assoc=iterate(q,weights,len(t['steps']),t['cue_gain'],'native_cont')
            if not torch.equal(assoc,tensor(t['assoc'])):raise RuntimeError('association parity')
            for (rec,seq,drive,v),actual in zip(a,t['steps']):
                if not all(torch.equal(x,tensor(actual[k]))for x,k in ((rec,'rec'),(seq,'seq'),(drive,'drive'),(v,'a'))):raise RuntimeError('full reconstructed iteration parity')
            if not torch.equal((a[-1][-1]>0).float(),tensor(t['hard'])):raise RuntimeError('final hard parity')
            term.append({k:float(v)for k,v in t['metrics'].items()});all_ticks+=1
        p,t=c['projection'][-1],c['retrieve'][-1];q=tensor(t['cue']);native=tensor(t['steps'][-1]['a']);h=tensor(t['hard'])
        features['projection'].append(decode(p['projection']));features['cue'].append(q.numpy().ravel());features['native_cont'].append(native.numpy().ravel());features['native_hard'].append(h.numpy().ravel())
        binary=torch.zeros_like(native);binary.scatter_(-1,native.topk(16,dim=-1).indices,1.)
        features['hard_k16'].append(binary.numpy().ravel())
        features['hard_median'].append((native>native.median(dim=-1,keepdim=True).values).float().numpy().ravel())
        denom=float((native*native).sum())
        residual=(q-((q*native).sum()/denom)*native) if denom>1e-12 else q*0
        features['cue_residual'].append(residual.numpy().ravel())
        features['hard_plus_residual'].append(np.r_[h.numpy().ravel(),residual.numpy().ravel()])
        features['hard_plus_cue'].append(np.r_[h.numpy().ravel(),q.numpy().ravel()])
        for name in names:
            if name in ('native_cont','native_hard'):v=native
            else:
                v=iterate(q,weights,len(t['steps']),t['cue_gain'],name)[0][-1][-1]
                features[name].append(v.numpy().ravel())
            hard_alts[name].append((v>0).float().numpy().ravel())
        dual=c['dual'][-1]
        predicted.append(decode(dual['predicted_next']) if dual['predicted_next'] is not None else None)
        modality.append(c['modality'])
    # For concatenation only, train-only centered RMS scaling separately on
    # each side. Constant hard block remains zero, no tiny-noise normalization.
    tr=np.array([r['factors']['family']==0 and r['factors']['context']==0 for r in rows])
    for name in ('hard_plus_residual','hard_plus_cue'):
        m=np.asarray(features[name],np.float64);pieces=[]
        for part in (m[:,:128],m[:,128:]):
            mu=part[tr].mean(0);c0=part-mu;scale=np.sqrt(np.mean(np.sum(c0[tr]**2,axis=1)))
            pieces.append(c0/scale if scale>1e-12 else np.zeros_like(c0))
        features[name]=np.concatenate(pieces,axis=1)
    out={'raw_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'ticks_verified':all_ticks,'rows':len(rows),
         'weight_pins':pins,'weight_summary':{k:dict(rms=float(v.pow(2).mean().sqrt()),mean=float(v.mean()),rowsum_mean=float(v.sum(-1).mean()),rowsum_min=float(v.sum(-1).min()),rowsum_max=float(v.sum(-1).max()))for k,v in weights.items()},
         'native_term_mean':{k:float(np.mean([x[k]for x in term]))for k in term[0]},
         'features':{k:dict(geometry=metric(v),role=role_cells(rows,v))for k,v in features.items()},
         'detached_hard':{k:dict(geometry=metric(v),role=role_cells(rows,v))for k,v in hard_alts.items()},
         'predicted_next_count':sum(x is not None for x in predicted),'predicted_next_unique':len({v.tobytes()for v in predicted if v is not None}),
         'modality_observed_calls':sum(len(v)for v in modality),'modality_call_unique':len({json.dumps(x['codes'],sort_keys=True)for v in modality for x in v})}
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);p.add_argument('--panel',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1)
    r=analyze(a.input,a.panel,a.prior);a.output.write_text(json.dumps(r,indent=2))
    print('verified',r['ticks_verified'],'weights',r['weight_summary'],'terms',r['native_term_mean'])
    for k,v in r['features'].items():print(k,v['geometry']['unique'],v['geometry']['mean_pair_l2'],{m:x.get('correct')for m,x in v['role']['1:1'].items()})
    for k,v in r['detached_hard'].items():print('hard',k,v['geometry']['unique'],v['geometry']['active_mean'],{m:x.get('correct')for m,x in v['role']['1:1'].items()})
    print('predicted next',r['predicted_next_unique'],r['predicted_next_count'],'actual modality',r['modality_observed_calls'],r['modality_call_unique'])
if __name__=='__main__':main()
