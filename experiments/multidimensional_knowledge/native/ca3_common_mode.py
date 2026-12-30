"""Exploratory *detached actual-W* common-mode diagnostic; no native owner.
Variants fixed mathematically, all reported, no learned parameters or test
selection. Source inputs and weights are authenticated actual prior receipts;
perturbation panel only numerical prompt-identity stability, not semantic recall.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from analyze_ca3_component import tensor,metric,role_cells
def center(x):return x-x.mean(dim=-1,keepdim=True)
def recurrence(q,W,n,gain,variant):
    if variant in ('balanced_cue','double_project'):q=center(q)
    a=q.clone()
    recW=W['w_ca3'];seqW=W['w_ca3_seq'];assocW=W['w_ca3_assoc']
    if variant=='double_project':
        def pc(w):return w-w.mean(0,keepdim=True)-w.mean(1,keepdim=True)+w.mean()
        recW=pc(recW);seqW=pc(seqW)
    assoc=q@assocW.T
    for _ in range(n):
        rec=2.*(a@recW.T);seq=.35*(a@seqW.T);assoc2=2.*assoc;cue=gain*q
        if variant in ('center_seq','center_both','center_both_rms','double_project'):seq=center(seq)
        if variant in ('center_both','center_both_rms','no_seq_center_rec','double_project'):rec=center(rec)
        if variant=='no_seq_center_rec':seq=torch.zeros_like(seq)
        drive=rec+seq+assoc2+cue
        if variant=='center_all':drive=center(drive)
        if variant=='center_both_rms':drive=drive/drive.pow(2).mean(dim=-1,keepdim=True).sqrt().clamp(min=1e-6)
        a=torch.tanh(drive)
    return a
def distances(x):
    x=np.asarray(x,np.float64).reshape(len(x),-1)
    return np.linalg.norm(x[:,None]-x[None,:],axis=-1)[np.triu_indices(len(x),1)]
def ranks(x):
    vals=np.asarray(x);order=np.argsort(vals,kind='stable');out=np.empty(len(vals),float)
    start=0
    while start<len(vals):
        stop=start+1
        while stop<len(vals) and vals[order[stop]]==vals[order[start]]:stop+=1
        out[order[start:stop]]=(start+stop-1)/2;start=stop
    return out
def spearman(a,b):
    a=ranks(a);b=ranks(b)
    if a.std()==0 or b.std()==0:return None
    return float(np.corrcoef(a,b)[0,1])
def match(gallery,queries):
    g=np.asarray(gallery,np.float64).reshape(len(gallery),-1)
    q=np.asarray(queries,np.float64).reshape(len(queries),-1)
    d=np.linalg.norm(q[:,None]-g[None,:],axis=-1);o=np.argsort(d,axis=1)
    tie=np.isclose(d[np.arange(len(d)),o[:,0]],d[np.arange(len(d)),o[:,1]],rtol=0.,atol=1e-10)
    correct=o[:,0]==np.arange(len(q))
    return dict(correct=float((correct&~tie).mean()),wrong=float((~correct&~tie).mean()),ties=float(tie.mean()))
def analyze(path):
    raw=[json.loads(l)for l in path.open()];assert raw[-1]['stage']=='terminal' and raw[-1]['rows']==32
    W={k:tensor(v)for k,v in raw[0]['actual'].items()};rows=raw[2:-1]
    obs=[r['component']['retrieve'][-1]for r in rows];q=[tensor(t['cue'])for t in obs]
    # Mathematical variants declared, no model fit or chosen law.
    variants=['native','balanced_cue','center_seq','center_both','center_all','no_seq_center_rec','double_project','center_both_rms']
    rng=np.random.default_rng(202612290148)
    noises={s:[torch.from_numpy(rng.normal(0,s,size=tuple(t.shape)).astype(np.float32)) for t in q] for s in (1e-4,1e-2)}
    refdist=distances([t.numpy().ravel()for t in q])
    out={}
    for variant in variants:
        co=[recurrence(t,W,len(o['steps']),o['cue_gain'],variant)for t,o in zip(q,obs)]
        if variant=='native' and not all(torch.equal(v,tensor(o['steps'][-1]['a'])) for v,o in zip(co,obs)):raise RuntimeError('native continuous replay mismatch')
        hard=[(v>0).float()for v in co]
        cc=[v.numpy().ravel()for v in co];hh=[v.numpy().ravel()for v in hard]
        d=dict(continuous=metric(cc),hard=metric(hh),cue_distance_rank_spearman_cont=spearman(refdist,distances(cc)),
               cue_distance_rank_spearman_hard=spearman(refdist,distances(hh)),
               saturation=float(np.mean([np.mean(np.abs(v)>=.99)for v in cc])),
               continuous_role=role_cells(rows,cc),hard_role=role_cells(rows,hh),perturb={})
        for scale,nn in noises.items():
            qr=[recurrence(t+v,W,len(o['steps']),o['cue_gain'],variant)for t,v,o in zip(q,nn,obs)]
            d['perturb'][str(scale)]={'continuous':match(cc,[v.numpy().ravel()for v in qr]),'hard':match(hh,[(v>0).float().numpy().ravel()for v in qr])}
        out[variant]=d
    return {'scope':'detached actual input/weight component, exploratory no active native law; perturbation same source numerical identity, not language','raw_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'variants':out}
def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    torch.set_num_threads(1);r=analyze(a.input);a.output.write_text(json.dumps(r,indent=2))
    for k,v in r['variants'].items():print(k,'continuous/hard uniq',v['continuous']['unique'],v['hard']['unique'],'sat',round(v['saturation'],3),'rho',v['cue_distance_rank_spearman_cont'],'joint hard',[(x,y.get('correct'))for x,y in v['hard_role']['1:1'].items()],'noise .01',v['perturb']['0.01'])
if __name__=='__main__':main()
