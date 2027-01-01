import json,sys,hashlib,time
from pathlib import Path
import numpy as np
import panel as rp
from relation_acquisition import A,AH,B,BH
from audit_feature_blocks import raw_feature,PANEL
from native_identity_map import identity_mask
from balanced_identity_mask import design,evaluate

def factor(sid):
    q=PANEL[sid]
    return (identity_mask(516,q.cue.role,q.context.literal,q.operation,q.cue.literal,'identity_context')*
            identity_mask(516,q.cue.role,q.context.literal,q.operation,q.cue.literal,'context_only')).numpy().astype(np.float64)

def rows(ev,sids,complete=False,first=False,remove_factor=False):
    arr=[];keys=[]
    for sid in sids:
        v=ev[sid]
        if complete and not v['correct']:continue
        for r in v['rows']:
            if first and r['position']!=0:continue
            if 'feature'not in r or not r['eventful']:continue
            x=raw_feature(r)
            if remove_factor:x=x*factor(sid)
            if np.linalg.norm(x)>0:arr.append(x);keys.append((sid,r['position']))
    return np.stack(arr)if arr else np.empty((0,516)),keys

def run(path):
    raw=path.read_bytes();doc=json.loads(raw);assert doc['status']=='complete'
    if 'B_arms'in doc:
        d=doc['B_arms']['identity_context'];ev={'A6':doc['A_evaluations']['A6'],**d['evaluations']};label='identity_context';remove=True
    else:
        label='typed_sign'if 'typed_sign'in doc['arms']else'typed'
        ev=doc['arms'][label]['evaluations'];remove=False
    a,ka=rows(ev['A6'],A,complete=True);b,kb=rows(ev['A6'],B,first=True)
    if len(a)<4 or len(b)<2:return dict(seed=doc['seed'],arm=label,source=path.name,status='insufficient',a=len(a),b=len(b))
    m=factor(B[0]);assert all(np.array_equal(m,factor(s))for s in B+BH)
    t=time.perf_counter();bank,z,stats=design(a,b,m,doc['seed']+10200)
    rng=np.random.default_rng(doc['seed']+10250);perm=rng.permutation(516)
    _,sham,ss=design(a,b[:,perm],m,doc['seed']+10200)
    design_s=time.perf_counter()-t
    masks={'raw_context':np.ones_like(m),'fixed_identity':m,'bank_train':bank,'greedy_train':z,'greedy_sham':sham}
    phases={}
    for phase in('A6','B1','B3'):
        x=ev[phase];inv=remove and phase!='A6'
        aa,_=rows(x,A,first=True,remove_factor=inv);ah,_=rows(x,AH,first=True,remove_factor=inv)
        bb,_=rows(x,B,first=True,remove_factor=inv);bh,_=rows(x,BH,first=True,remove_factor=inv)
        groups={'train_train':(aa,bb),'held_held':(ah,bh),'train_held':(aa,bh),'held_train':(ah,bb)}
        phases[phase]={name:{k:evaluate(aa0,bb0,v)for k,v in masks.items()}for name,(aa0,bb0)in groups.items()if len(aa0)and len(bb0)}
    return dict(status='complete',seed=doc['seed'],arm=label,source=path.name,sha=hashlib.sha256(raw).hexdigest(),
                fit_a=ka,fit_b=kb,objective=stats,sham_objective=ss,design_s=design_s,mask_sha={k:hashlib.sha256(v.astype(np.int8).tobytes()).hexdigest()for k,v in masks.items()},phases=phases)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(dict(status='complete',rows=[run(Path(p))for p in sys.argv[2:]]),indent=2)+'\n')
