"""Read-only, source-identity partial chart geometry on archived native Blue03M.
No owner reconstruction, no target IDs, no response/score fitting; the original
two owners are separate. Wrapper0 fit, wrapper1 qualification, wrapper2 hold.
Four source identities => at most four identified coordinate directions.
"""
import argparse,base64,gzip,hashlib,json,math
from pathlib import Path
import numpy as np
PINS={'scope_only':'3031b4ca3187726c750dc08cb6db8e7102cb202fad003e109dcdd56343fa9575','event_geometry':'a5e736826b482be14d8a39fcb45f71c7eea578afa7517fb72c35e3bfdf77c48c'}
def need(ok,msg):
    if not ok:raise ValueError(msg)
def unit(x):
    n=np.linalg.norm(x);need(float(n)>1e-10 and np.isfinite(n),'actual finite nonzero source');return x/n
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(t,shape):
    need(type(t)is dict and set(t)=={'shape','dtype','sha256','b64'}and t['shape']==list(shape)and t['dtype']=='float32','exact tensor contract')
    b=base64.b64decode(t['b64'],validate=True);need(sha(b)==t['sha256']and len(b)==4*math.prod(shape),'actual tensor SHA')
    x=np.frombuffer(b,dtype='<f4').astype(np.float64);need(np.isfinite(x).all(),'finite actual tensor');return unit(x),t['sha256']
STAGES=('raw_query','decoder_q','presented','read')
def load(path,mode):
    need(path.name==mode+'.jsonl.gz','exact archived mode path')
    with path.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
    need(actual==PINS[mode],'exact public compressed source')
    result={};pins={};source=None;terminal=None;anchor=None
    with gzip.open(path,'rt')as f:
        for line in f:
            r=json.loads(line)
            if r['stage']=='start':
                need(source is None and r['seed']==3079 and r['mode']==mode,'exact historical owner')
                source=r['owner'];records={x['source_id']:x for x in r['source_declaration']};places={x['source_id']:x for x in r['context_declaration']}
            elif r['stage']=='initial_anchor':anchor=r['sha256']
            elif r['stage']=='terminal':terminal=r
            elif r['stage']=='panel'and r['tag']=='post-A':
                key=r['key'];p=records[key];c=places[key];raw=p['prompt'].encode('utf-8')
                need(p['status']=='witnessed' and sha(raw)==p['raw_sha256'] and p['revision']==0,'actual source declaration')
                role=p['requested_role'];occ=[x for x in p['occurrences']if x['role']==role];need(len(occ)==1,'unique requested source role')
                o=occ[0];need(raw[o['start']:o['end']].decode()==o['literal'] and raw[c['start']:c['end']].decode()==c['literal'],'literal source spans')
                chart=(role,c['literal']);k=(p['template'],chart,o['literal'])
                need(k not in result and p['template']in(0,1,2)and r['ranks'][0]['eventful']and r['ranks'][0]['position']==0,'actual eventful first-source inventory')
                q=[e for e in r['events']if e['stage']=='raw_query'];d=[e for e in r['events']if e['stage']=='decoder_component'and e['pos']==0]
                need(len(q)==len(d)==1 and not d[0]['prefix'],'actual first decoder/source joins')
                rr=[{'raw_query':q[0]['vector'],'decoder_q':d[0]['q'],'presented':d[0]['presented'],'read':d[0]['read']}][0];row={};hashes={}
                for name,t in rr.items():row[name],hashes[name]=decode(t,(516,) if name=='read' else (64,))
                result[k]=row;pins[k]=dict(source=key,raw=p['raw_sha256'],tensors=hashes,owner_after=r['owner_after'])
    need(terminal and terminal['status']=='COMPLETE'and len(result)==48 and anchor and all(v['owner_after']==terminal['final_owner']for v in pins.values()),'actual full owner return')
    charts=tuple(sorted({k[1]for k in result}));names=tuple(sorted({k[2]for k in result}));need(len(charts)==len(names)==4 and all((s,c,n)in result for s in range(3)for c in charts for n in names),'balanced exact source roster')
    return result,pins,charts,names,anchor
def partial(X,Y):
    # Thin fit: no dense unobserved rotation. Cross-covariance factors only
    # within measured source span; never infer coordinates missing from data.
    Qx,Rx=np.linalg.qr(X.T,mode='reduced');Qy,Ry=np.linalg.qr(Y.T,mode='reduced')
    u,s,vt=np.linalg.svd(Rx@Ry.T,full_matrices=False)
    rank=int((s>max(1e-9,s[0]*1e-7)).sum());need(0<rank<=len(X),'measured paired rank')
    return Qx@u[:,:rank],vt[:rank,:]@Qy.T,rank,s[:rank]
def projected(x,U,V):
    p=x@U;cover=float(np.linalg.norm(p));return (unit(p@V) if cover>1e-10 else None),cover
def score(X,prototypes,U=None,V=None):
    rows=[]
    for i,x in enumerate(X):
        if U is None:z=x;cover=1.
        else:z,cover=projected(x,U,V)
        if z is None:rows.append(dict(correct=False,cover=cover,margin=None,cos=None));continue
        s=prototypes@z;rank=int(1+np.sum(s>s[i]));rival=float(np.max(np.delete(s,i)));rows.append(dict(correct=int(s.argmax())==i and s[i]>rival,cover=cover,margin=float(s[i]-rival),cos=float(s[i]),rank=rank))
    return dict(correct=sum(x['correct']for x in rows),n=len(rows),min_cover=min(x['cover']for x in rows),mean_cos=float(np.mean([x['cos']for x in rows if x['cos']is not None]))if any(x['cos']is not None for x in rows)else None,rows=rows)
def run(path,mode):
    data,pins,charts,names,anchor=load(path,mode);report={}
    for st in STAGES:
        rs=[]
        for a in charts:
            for b in charts:
                if a==b:continue
                X=lambda w,c:np.stack([data[w,c,n][st]for n in names])
                X0=X(0,a);Y0=X(0,b)
                U,V,r,s=partial(X0,Y0);S,T,sr,_=partial(X0,np.roll(Y0,1,axis=0))
                row=dict(source=list(a),destination=list(b),rank=r,sham_rank=sr,singular=s.tolist())
                for w,name in [(1,'cal'),(2,'held')]:
                    x=X(w,a);direct=score(x,Y0);true=score(x,Y0,U,V);sham=score(x,Y0,S,T);local=score(X(w,b),Y0)
                    row[name]=dict(raw=direct,partial=true,shuffled=sham,within_chart=local)
                cal=row['cal']['partial'];row['qualified']=cal['correct']==4 and cal['min_cover']>=.5
                # Context and role remain explicit chart identity. Report
                # how much geometry would be erased by partial transport alone.
                hx,hy=X(2,a),X(2,b);orig=[];after=[];left=[]
                for x,y in zip(hx,hy):
                    z,c=projected(x,U,V);orig.append(float(x@y));left.append(max(0.,1-c*c))
                    if z is not None:after.append(float(z@y))
                row['held_actual_pair']=dict(raw_mean_cos=float(np.mean(orig)),transport_mean_cos=float(np.mean(after))if after else None,residual_energy_mean=float(np.mean(left)),matched_count=len(after),chart_identity_retained=True)
                rs.append(row)
        report[st]=rs
    return dict(mode=mode,seed=3079,anchor=anchor,charts=charts,names=names,rows=48,tensor_receipts=[v for _,v in sorted(pins.items())],results=report,execution_permitted=False)
def test():
    # One observed axis only; no imputed orthogonal directions.
    X=np.array([[1.,0.,0.],[-1.,0.,0.]])
    Y=np.array([[0.,1.,0.],[0.,-1.,0.]])
    U,V,r,_=partial(X,Y);need(r==1,'one measured rank')
    z,c=projected(np.array([0.,0.,1.]),U,V);need(z is None and c==0,'unobserved axis withheld')
    z,c=projected(X[0],U,V);need(c>.999 and np.allclose(z,Y[0]),'exact measured map')
    return 3
def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
    print('controls PASS',test(),file=__import__('sys').stderr)
    out=[run(a.directory/(m+'.jsonl.gz'),m)for m in ('scope_only','event_geometry')]
    raw=json.dumps(out,sort_keys=True,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else (_ for _ in ()).throw(TypeError(type(x).__name__)))
    print("RAW_SHA",__import__("hashlib").sha256(raw.encode()).hexdigest(),len(raw))
    result={}
    for m in out:
        result[m['mode']]={}
        for st,rs in m['results'].items():
            qs=[r for r in rs if r['qualified']]
            result[m['mode']][st]={"qualified":len(qs),"cal":{k:int(sum(r['cal'][k]['correct'] for r in rs)) for k in ('raw','partial','shuffled','within_chart')},"held":{k:int(sum(r['held'][k]['correct'] for r in rs)) for k in ('raw','partial','shuffled','within_chart')},"qualified_held":[int(sum(r['held'][k]['correct'] for r in qs)) for k in ('raw','partial','shuffled','within_chart')],"raw_cos":float(np.mean([r['held_actual_pair']['raw_mean_cos'] for r in rs])),"transport_cos":float(np.mean([r['held_actual_pair']['transport_mean_cos'] for r in rs])),"residual":float(np.mean([r['held_actual_pair']['residual_energy_mean'] for r in rs]))}
    print(json.dumps(result,sort_keys=True,allow_nan=False))
if __name__=='__main__':main()
