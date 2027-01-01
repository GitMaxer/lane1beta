import json,sys,hashlib,time,itertools
from pathlib import Path
import numpy as np
from relation_acquisition import A,AH,B,BH
from audit_balanced_identity_mask import rows,factor
from balanced_identity_mask import design,design_matrix,evaluate

def normalize(x):return x/np.linalg.norm(x,axis=1,keepdims=True)
def matrix(a,b):return (normalize(a)[:,None,:]*normalize(b)[None,:,:]).reshape(-1,a.shape[1])
def run(path):
    raw=path.read_bytes();doc=json.loads(raw);assert doc['status']=='complete'
    if 'B_arms'in doc:
        d=doc['B_arms']['identity_context'];ev={**doc['A_evaluations'],**d['evaluations']};label='identity_context';remove=True
    else:
        label='typed_sign'if 'typed_sign'in doc['arms']else'typed';ev=doc['arms'][label]['evaluations'];remove=False
    data={};counts={}
    for ph in ('A2','A4','A6'):
        if ph not in ev:continue
        aa,ka=rows(ev[ph],A,complete=True);bb,kb=rows(ev[ph],B,first=True)
        counts[ph]=dict(a=len(aa),b=len(bb))
        if min(len(aa),len(bb))>=2:data[ph]=(aa,bb)
    if 'A6'not in data:return dict(status='insufficient',seed=doc['seed'],arm=label,counts=counts)
    a,b=data['A6'];fixed=factor(B[0]);seed=doc['seed']+10200;begin=time.perf_counter()
    current_bank,current,curstats=design(a,b,fixed,seed)
    w={'A2':.25,'A4':.25,'A6':1.}
    same=np.concatenate([matrix(aa,bb)*np.sqrt(w[ph])for ph,(aa,bb)in data.items()])
    allc=np.concatenate([matrix(data[p][0],data[q][1])*np.sqrt(w[p]*w[q])for p,q in itertools.product(data,repeat=2)])
    sb,sg,sstat=design_matrix(same,fixed,seed)
    cb,cg,cstat=design_matrix(allc,fixed,seed)
    perm=np.random.default_rng(doc['seed']+10250).permutation(516)
    sham=np.concatenate([matrix(aa,bb[:,perm])*np.sqrt(w[ph])for ph,(aa,bb)in data.items()])
    _,sh,shstat=design_matrix(sham,fixed,seed)
    masks={'fixed':fixed,'current_bank':current_bank,'current_greedy':current,'multi_same_bank':sb,'multi_same_greedy':sg,'multi_cross_bank':cb,'multi_cross_greedy':cg,'multi_sham':sh}
    runtime=time.perf_counter()-begin
    phases={}
    for ph in ('A6','B1','B3'):
        x=ev[ph];inv=remove and ph!='A6'
        aa,_=rows(x,A,first=True,remove_factor=inv);ah,_=rows(x,AH,first=True,remove_factor=inv)
        bb,_=rows(x,B,first=True,remove_factor=inv);bh,_=rows(x,BH,first=True,remove_factor=inv)
        phases[ph]={name:{k:evaluate(a0,b0,v)for k,v in masks.items()}for name,(a0,b0)in {'held_held':(ah,bh),'train_held':(aa,bh),'held_train':(ah,bb),'train_train':(aa,bb)}.items()if len(a0)and len(b0)}
    return dict(status='complete',seed=doc['seed'],arm=label,source=path.name,sha=hashlib.sha256(raw).hexdigest(),
                counts=counts,phases_used=list(data),same_pairs=len(same),cross_pairs=len(allc),design_s=runtime,
                objective=dict(current=curstats,same=sstat,cross=cstat,sham=shstat),phases=phases)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(dict(status='complete',rows=[run(Path(p))for p in sys.argv[2:]]),indent=2)+'\n')
