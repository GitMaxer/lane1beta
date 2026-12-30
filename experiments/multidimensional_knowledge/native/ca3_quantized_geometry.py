"""Exploratory capacity/precision of reconstructed actual CA3 state.
Same 32 prompt gallery, not semantic generalization. Actual measured cue and
weights; FP32 recurrence deterministic replay; continuous values reconstructed.
Train8-only quantizer calibration, fixed uniform bounded alternatives. Perturbed
cue tests numeric source stability; no actual native law or hardware claim.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from analyze_ca3_component import tensor,metric,role_cells,iterate
from ca3_common_mode import match
def codec(train,kind,bits):
    if kind=='uniform_tanh':
        lo=np.full(train.shape[1],-1.);hi=np.full(train.shape[1],1.)
    elif kind=='per_coordinate':
        lo=train.min(0);hi=train.max(0)
    else:raise ValueError(kind)
    levels=2**bits-1;scale=np.maximum(hi-lo,1e-12)
    def enc(x):
        norm=(x-lo)/scale
        return np.clip(np.round(norm*levels),0,levels).astype(np.int32)
    return enc
def run(path):
    raw=[json.loads(l)for l in path.open()];rows=raw[2:-1]
    assert raw[-1]['stage']=='terminal' and len(rows)==32
    W={k:tensor(v)for k,v in raw[0]['actual'].items()}
    obs=[r['component']['retrieve'][-1]for r in rows];qs=[tensor(r['cue'])for r in obs]
    tr=np.array([r['factors']['family']==0 and r['factors']['context']==0 for r in rows])
    cp=[];dp=[]
    for q,r in zip(qs,obs):
        st,_=iterate(q,W,len(r['steps']),r['cue_gain'],'native_cont')
        assert torch.equal(st[-1][-1],tensor(r['steps'][-1]['a']))
        cp.append(st[-1][-1].numpy().ravel());dp.append(st[-1][-2].numpy().ravel())
    cp=np.asarray(cp);dp=np.asarray(dp)
    rng=np.random.default_rng(202612290149)
    pert={}
    for s in (1e-4,1e-2):
        pc=[];pd=[]
        for q,o in zip(qs,obs):
            noise=torch.from_numpy(rng.normal(0,s,size=tuple(q.shape)).astype(np.float32))
            st,_=iterate(q+noise,W,len(o['steps']),o['cue_gain'],'native_cont')
            pc.append(st[-1][-1].numpy().ravel());pd.append(st[-1][-2].numpy().ravel())
        pert[s]={'cont':np.asarray(pc),'drive':np.asarray(pd)}
    result={}
    for base,m in [('cont',cp),('drive',dp)]:
        for kind in (('uniform_tanh','per_coordinate') if base=='cont' else ('per_coordinate',)):
            for bits in (2,4,8,16):
                enc=codec(m[tr],kind,bits);gallery=enc(m)
                # raw integer codes; per-coordinate range normalization changes
                # metric, which is an intentional geometry variant.
                result[f'{base}_{kind}_{bits}']={
                    'unique':len({v.tobytes()for v in gallery}),
                    'packed_bytes_per_identity_nominal':int(gallery.shape[1]*bits/8),
                    'calibration_bytes_shared':0 if kind=='uniform_tanh' else 2*gallery.shape[1]*4,
                    'role':role_cells(rows,gallery),
                    'query':{str(s):match(gallery,enc(v[base])) for s,v in pert.items()}}
    for base,m in [('cont',cp),('drive',dp)]:
        center=m[tr].mean(0)
        _,_,vh=np.linalg.svd(m[tr]-center,full_matrices=False)
        for k in (2,4,7):
            basis=vh[:k].T;gallery=(m-center)@basis
            result[f'{base}_pca{k}']={'unique':len({v.tobytes()for v in gallery}),
                'bytes_per_identity':4*k,'basis_and_center_bytes':4*(m.shape[1]*k+m.shape[1]),
                'role':role_cells(rows,gallery),
                'query':{str(s):match(gallery,(v[base]-center)@basis)for s,v in pert.items()}}
    return {'scope':'numeric prompt-gallery identity stability, no semantic or real quantized hardware claim','raw_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'models':result}
def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    torch.set_num_threads(1);r=run(a.input);a.output.write_text(json.dumps(r,indent=2))
    for k,v in r['models'].items():print(k,'unique',v['unique'],'noise .01',v['query']['0.01'],'joint',[(a,b.get('correct'))for a,b in v['role']['1:1'].items()])
if __name__=='__main__':main()
