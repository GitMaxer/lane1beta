"""Frozen detached cross-family factor analysis; never feeds labels into native inference."""
import argparse, base64, hashlib, itertools, json
from pathlib import Path
import numpy as np
DT={'torch.float32':'<f4','torch.float64':'<f8','torch.int64':'<i8','torch.int32':'<i4','torch.bool':'?','torch.int16':'<i2','torch.uint8':'u1'}

def decode(row):
    if row is None:return None
    b=base64.b64decode(row['bytes_b64'],validate=True)
    if hashlib.sha256(b).hexdigest()!=row['sha256']:raise ValueError('raw native vector hash mismatch')
    return np.frombuffer(b,dtype=DT[row['dtype']]).reshape(row['shape']).astype(np.float64).ravel()
def feature(row,name):
    if row['status']!='PASS':return None
    if name in ('raw','chosen'):return decode(row['query'][0][name])
    if name=='decoder_query':return decode(row['dist'][0]['query'])
    if name=='prep':return decode(row['prep'][0]['query'])
    if name=='read':return decode(row['dist'][0]['read'])
    if name.startswith('read_'):
        x=decode(row['dist'][0]['read'])
        if x is None:return None
        a,b={'read_input':(0,64),'read_binding':(128,384),'read_ET':(384,512),'read_rate':(512,516)}[name]
        return x[a:b]
    if name.startswith('hippo_'):return decode(row['hippo'][-1][name[6:]]) if row['hippo'] else None
    if name.startswith('last_'):return decode(row['ticks'][-1][name[5:]])
    raise ValueError(name)
def lab(row,kind):
    f=row['factors'];o=1-2*f['order'];r=1-2*f['role'];s=1-2*f['assignment']
    return {'order':o,'role':r,'queried_mention':o*r,'identity':s*r}[kind]
def summarize(train,test,kind):
    if len(train)!=8 or len(test)!=8:return dict(status='INCOMPLETE_FACTORIAL',train=len(train),test=len(test))
    x=np.array([v for _,v in train]);y=np.array([lab(r,kind) for r,_ in train])
    xx=np.array([v for _,v in test]);yy=np.array([lab(r,kind) for r,_ in test])
    mu=x.mean(0);w=(x-mu).T@y/len(y);v=(xx-xx.mean(0)).T@yy/len(yy)
    n=np.linalg.norm(w);m=np.linalg.norm(v)
    if n==0:return dict(status='ZERO_TRAIN_AXIS',train_energy=0,test_energy=float(m*m),correct=0,ties=8)
    margin=((xx-mu)@w/n)*yy
    eps=1e-12
    actual=int((margin>eps).sum())
    null=[]
    for comb in itertools.combinations(range(8),4):
        z=-np.ones(8);z[list(comb)]=1
        wn=(x-mu).T@z/8;nn=np.linalg.norm(wn)
        null.append(int(((((xx-mu)@wn/nn)*yy)>eps).sum()) if nn else 0)
    return dict(status='MEASURED',correct=actual,wrong=int((margin<-eps).sum()),ties=int((np.abs(margin)<=eps).sum()),
                mean_margin=float(margin.mean()),min_margin=float(margin.min()),train_energy=float(n*n),test_energy=float(m*m),
                cosine=float(w@v/(n*m)) if m else None,balanced_train_permutation_ge=float(np.mean(np.array(null)>=actual)))
def analyze(path):
    with path.open() as f:raw=[json.loads(l) for l in f]
    if raw[0]['stage']!='start' or raw[-1]['stage']!='terminal' or raw[-1]['rows']!=96 or not raw[-1]['exact_restore']:
        raise RuntimeError('terminal exact complete panel required')
    rows=raw[1:-1]
    if len(rows)!=96 or len({(r['mode'],r['case_id']) for r in rows})!=96:raise RuntimeError('incomplete panel')
    names=['raw','chosen','decoder_query','prep','read','read_input','read_binding','read_ET','read_rate',
           'hippo_relay','hippo_ec','hippo_dg','hippo_ca3','last_router','last_afferents','last_mesh']
    result={}
    for mode in ('native','consistent','angle_control'):
        subset=[r for r in rows if r['mode']==mode]
        summary={'eventful':sum(r['dist'][0]['eventful'] for r in subset if r['status']=='PASS'),
                 'active_mode':sum(r['query'][0]['effective']==mode for r in subset if r['status']=='PASS'),
                 'pass_rows':sum(r['status']=='PASS' for r in subset),'features':{}}
        for name in names:
            vals=[(r,feature(r,name)) for r in subset]
            vals=[(r,v) for r,v in vals if v is not None]
            tr=[(r,v) for r,v in vals if r['factors']['family']==0 and r['factors']['context']==0]
            fs={}
            for family,context in [(0,1),(1,0),(1,1)]:
                te=[(r,v) for r,v in vals if r['factors']['family']==family and r['factors']['context']==context]
                fs[f'{family}:{context}']={k:summarize(tr,te,k) for k in ('order','role','queried_mention')+ (('identity',) if family==0 else ())}
            summary['features'][name]=fs
        result[mode]=summary
    return {'source':raw[0]['source'],'native_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'physical_ticks':raw[-1]['physical_ticks'],'rows':len(rows),'modes':result}
def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    res=analyze(a.input);a.output.write_text(json.dumps(res,indent=2))
    for mode,r in res['modes'].items():
        print(mode,'eventful',r['eventful'],'effective_mode',r['active_mode'])
        for name in ('raw','chosen','read','read_ET','hippo_ca3','last_mesh'):
            f=r['features'][name]['1:1']
            print(name,{k:(v.get('correct'),v.get('ties'),v.get('cosine')) for k,v in f.items()})
if __name__=='__main__':main()
