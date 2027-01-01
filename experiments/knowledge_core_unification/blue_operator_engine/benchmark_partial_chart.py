"""Exploratory partial chart on the already observed native low-rank panel.
No new physical ticks. FIT/CAL/HELD splits preserved; earlier HELD evidence
motivates this new analysis, so not an independent prospective test.
"""
import argparse,json,lzma
from pathlib import Path
from hashlib import sha256
import numpy as np
from .native_chart_probe import unpack_receipt
from .partial_chart import qualify,relative

def load(p):
    p=Path(p);b=p.read_bytes()
    d=json.loads(lzma.decompress(b)if p.suffix=='.xz'else b)
    return unpack_receipt(d),sha256(b).hexdigest()
def dense(x,y,cx,cy):
    xm=x.mean(0);ym=y.mean(0);z=x-xm;v=y-ym;g=z.T@z
    vals=[];scale=max(float(np.linalg.norm(z)**2/len(z)),1e-15)
    for a in (1e-6,1e-4,.001,.01,.1,1.,10.):
        w=np.linalg.solve(g+a*scale*np.eye(g.shape[0]),z.T@v)
        err=relative(cy,ym+(cx-xm)@w,ym);vals.append((err,a,w))
    err,a,w=min(vals,key=lambda v:v[0]);return lambda h:ym+(h-xm)@w,err,a
def run(data,sha):
    ids=[r['id']for r in data['rows']];fit=np.array([i for i,r in enumerate(data['rows'])if r['split']=='fit'])
    cal=np.array([i for i,r in enumerate(data['rows'])if r['split']=='cal']);held=np.array([i for i,r in enumerate(data['rows'])if r['split']=='held'])
    rows=[]
    for field in ('mesh_projected64','l5_native64'):
      x=np.stack([data['records'][key]['base'][field]for key in ids]).astype(float)
      for arm in ('A','B','C'):
        y=np.stack([data['records'][key][arm][field]for key in ids]).astype(float);xm=x[fit].mean(0);ym=y[fit].mean(0)
        ref={'identity':relative(y[held],x[held],ym),'mean_shift':relative(y[held],x[held]-xm+ym,ym),'target_mean':relative(y[held],ym,ym)}
        d,calerr,alpha=dense(x[fit],y[fit],x[cal],y[cal]);ref['dense_ridge']=relative(y[held],d(x[held]),ym)
        rec={'field':field,'arm':arm,'held_references':ref,'cal_dense_err':calerr,'dense_alpha':alpha}
        for name,iso in [('isometric',True),('linear',False)]:
            model,info=qualify(x[fit],y[fit],x[cal],y[cal],isometric=iso)
            if model is not None:
                info['held_diagnostic_error']=relative(y[held],model.apply(x[held]),ym)
                if info['status']=='qualified' and info['cal_error']>.95*calerr:
                    info['status']='strong_dense_control_refused'
            rec[name]=info
        rows.append(rec)
    return {'seed':data['seed'],'source_receipt_sha':sha,'prior_ticks':data['physical_ticks'],'added_ticks':0,'rows':rows}
def main():
    p=argparse.ArgumentParser();p.add_argument('receipts',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    rows=[run(*load(r))for r in a.receipts];a.out.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for d in rows:
        print(d['seed'])
        for r in d['rows']:
            print(r['field'],r['arm'],'ref',round(min(r['held_references'].values()),3),'iso',r['isometric']['status'],round(r['isometric'].get('held_diagnostic_error',0),3),'linear',r['linear']['status'],round(r['linear'].get('held_diagnostic_error',0),3))
if __name__=='__main__':main()
