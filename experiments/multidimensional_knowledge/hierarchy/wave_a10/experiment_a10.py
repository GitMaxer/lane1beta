"""A10 public educational text only; outputs aggregate metrics, never post content."""
import argparse,hashlib,json,re,resource,tarfile,time
from pathlib import Path
import numpy as np
import sklearn
from sklearn.datasets._twenty_newsgroups import strip_newsgroup_header,strip_newsgroup_footer,strip_newsgroup_quoting
from sklearn.feature_extraction.text import HashingVectorizer,TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from sklearn.preprocessing import normalize

SEEDS=(353,359,367); D=4096; CAP=2*1024*1024
SHA='8f1b2514ca22a5ade8fbb9cfa5727df95fa587f4c87b786e15c759fa66d95610'
REDACT=re.compile(r'(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|\b(?:https?://|www\.)\S+')

def sanitize(raw):
    s=raw.decode('latin1');s=strip_newsgroup_header(s);s=strip_newsgroup_footer(s);s=strip_newsgroup_quoting(s)
    s=REDACT.sub(' ',s)
    return ' '.join(s.split())

def source(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA: raise ValueError('dataset SHA mismatch')
    groups={}; rawcounts={'train':0,'test':0}; empty=0
    with tarfile.open(path,'r:gz') as f:
        for member in f:
            if member.isdir(): continue
            parts=Path(member.name).parts
            if not member.isfile() or len(parts)!=3 or parts[0] not in ('20news-bydate-train','20news-bydate-test') or not parts[2].isdigit() or member.size>2_000_000: raise ValueError('unexpected public corpus entry')
            split=parts[0].rsplit('-',1)[1];rawcounts[split]+=1
            doc=sanitize(f.extractfile(member).read());canonical=re.sub(r'[^\w]+',' ',doc.lower()).strip()
            if not canonical:empty+=1;continue
            k=hashlib.sha256(canonical.encode()).digest();groups.setdefault(k,[]).append((split,parts[1],doc))
    if rawcounts!={'train':11314,'test':7532}: raise ValueError(f'wrong official counts {rawcounts}')
    rows=[];cross=conflict=duplicates=0
    for g in groups.values():
        if len({x[0] for x in g})>1:cross+=len(g);continue
        if len({x[1] for x in g})>1:conflict+=len(g);continue
        rows.append(g[0]);duplicates+=len(g)-1
    names=sorted({x[1] for x in rows}); assert len(names)==20
    x=[r[2] for r in rows];y=np.array([names.index(r[1]) for r in rows]);s=np.array([r[0] for r in rows]);
    return x,y,s,names,dict(rawcounts=rawcounts,kept=len(rows),empty=empty,cross_rows=cross,conflict_rows=conflict,duplicates_removed=duplicates,sha256=SHA,sklearn=sklearn.__version__,numpy=np.__version__)

def split(y,s,seed):
    rng=np.random.default_rng(seed);cl=rng.permutation(20);old=sorted(cl[:12]);rare=sorted(cl[12:15]);uv=cl[15:17];ut=cl[17:];known=sorted(old+rare)
    tr=[];rt=[];val=[]
    for c in known:
        ids=rng.permutation(np.flatnonzero((s=='train')&(y==c)));n=300 if c in old else 4
        if len(ids)<n+20:raise ValueError('insufficient rows')
        (tr if c in old else rt).extend(ids[:n]);val.extend(ids[n:n+150])
    va_u=np.flatnonzero((s=='train')&np.isin(y,uv));te=np.flatnonzero((s=='test')&np.isin(y,known+list(ut)))
    tr=np.array(tr);rt=np.array(rt);val=np.r_[val,va_u].astype(int);te=np.array(te)
    assert len(set(np.r_[tr,rt,val,te]))==len(tr)+len(rt)+len(val)+len(te)
    assert set(y[rt])==set(rare) and all(sum(y[rt]==c)==4 for c in rare)
    return tr,rt,val,te,old,rare,known,list(uv),list(ut)

def scores(model,x):
    v=np.asarray(model.decision_function(x));return v,model.classes_

def choice(v,cl):
    order=np.argsort(v,axis=1);row=np.arange(len(v));return cl[order[:,-1]],v[row,order[:,-1]]-v[row,order[:,-2]]

def calibrate(pred,margin,y,known):
    kn=np.isin(y,known);uk=~kn
    candidates=np.r_[-np.inf,np.unique(np.quantile(margin,np.linspace(0,1,101))),np.inf];best=None
    for t in candidates:
        a=margin>=t;fa=np.mean(a[uk]);correct=np.mean((a&(pred==y))[kn]);key=(fa<=.15,correct if fa<=.15 else -fa,-fa,float(t))
        if best is None or key>best[0]:best=(key,float(t))
    return best[1]

def diagproto(x,y,old,known):
    oldmask=np.isin(y,old);xo=x[oldmask];yo=y[oldmask];sq=np.asarray(xo.power(2).sum(axis=0)).ravel();between=np.zeros(D)
    for c in old:
        r=xo[yo==c];m=np.asarray(r.mean(axis=0)).ravel();between+=r.shape[0]*m*m
    var=np.maximum((sq-between)/xo.shape[0],0);scale=1/np.sqrt(var+.5*np.mean(var)+1e-8)
    def centroids(w):
        m=np.stack([np.asarray(x[y==c].mean(axis=0)).ravel() for c in known]);return normalize(m*w,axis=1)
    return ((centroids(np.ones(D)),np.ones(D)),(centroids(scale),scale))

def proto_score(x,p,w):return np.asarray(normalize(x.multiply(w),axis=1)@p.T)

def evaluate(pred,accept,raw,y,known,old,rare,parent):
    p=np.where(accept,pred,-1);kn=np.isin(y,known);ol=np.isin(y,old);ra=np.isin(y,rare);uk=~kn
    # precision includes false positives on unknown and other known classes
    f=lambda labels:float(f1_score(y,p,labels=labels,average='macro',zero_division=0)); coarse=accept&kn
    return dict(rare_f1=f(rare),old_f1=f(old),known_f1=f(known),rare_raw=float(np.mean(raw[ra]==y[ra])),rare_correct_accepted=float(np.mean(p[ra]==y[ra])),known_correct_accepted=float(np.mean(p[kn]==y[kn])),coverage=float(np.mean(accept[kn])),accepted_known_accuracy=float(np.mean(p[coarse]==y[coarse])) if coarse.any() else 0.,unknown_fa=float(np.mean(accept[uk])),coarse_accuracy=float(np.mean(parent[pred[coarse]]==parent[y[coarse]])) if coarse.any() else 0.)

def hybrid_cut(base,pm,pp,y,rare,known):
    eligible=(~base)&np.isin(pp,rare);unknown=~np.isin(y,known);best=None
    for t in np.r_[np.unique(np.quantile(pm,np.linspace(0,1,101))),np.inf]:
        a=eligible&(pm>=t);tp=int(np.sum(a&(pp==y)));n=int(a.sum());fa=np.mean(a[unknown]);precision=tp/max(n,1)
        if tp>=2 and precision>=.75 and fa<=.05:
            key=(tp,precision,-fa,float(t));
            if best is None or key>best[0]:best=(key,float(t),tp,n-tp,float(fa))
    return (np.inf,0,0,0.) if best is None else best[1:]

def run(h,y,s,names,seed):
    tr,rt,va,te,old,rare,known,uv,ut=split(y,s,seed);alltr=np.r_[tr,rt];labels=np.array(known);parent=np.array([n.split('.')[0] for n in names]);idf=TfidfTransformer().fit(h[tr]);x=idf.transform(h);xtr=x[alltr];yt=y[alltr];vv=y[va];tt=y[te];result={};states={};fit_times={}
    for name,model,train in [('before',LogisticRegression(C=10,class_weight='balanced',max_iter=300),tr),('balanced',LogisticRegression(C=10,class_weight='balanced',max_iter=300),alltr),('ordinary',LogisticRegression(C=10,max_iter=300),alltr),('svm',LinearSVC(C=1,class_weight='balanced',max_iter=3000),alltr)]:
        t=time.perf_counter();model.fit(x[train],y[train]);fit_times[name]=time.perf_counter()-t
        v,cl=scores(model,x[va]);p,m=choice(v,cl);cut=calibrate(p,m,vv,old if name=='before' else known);t=time.perf_counter();z,cl=scores(model,x[te]);q,n=choice(z,cl);runtime=time.perf_counter()-t
        result[name]=evaluate(q,n>=cut,q,tt,known,old,rare,parent)|dict(payload=int(model.coef_.nbytes+model.intercept_.nbytes+model.classes_.nbytes+idf.idf_.nbytes),fit_s=fit_times[name],predict_s=runtime,threshold=None if not np.isfinite(cut) else cut)
        states[name]=(p,m,m>=cut,q,n,n>=cut)
    t=time.perf_counter();ps=diagproto(xtr,yt,old,known);fitp=time.perf_counter()-t
    for name,(p,w) in zip(('centroid','conditional'),ps):
        z=proto_score(x[va],p,w);pp,pm=choice(z,labels);cut=calibrate(pp,pm,vv,known);t=time.perf_counter();z=proto_score(x[te],p,w);qp,qm=choice(z,labels);runtime=time.perf_counter()-t
        result[name]=evaluate(qp,qm>=cut,qp,tt,known,old,rare,parent)|dict(payload=int(p.nbytes+w.nbytes+labels.nbytes+idf.idf_.nbytes),fit_s=fitp,predict_s=runtime,threshold=None if not np.isfinite(cut) else cut)
        states[name]=(pp,pm,pm>=cut,qp,qm,qm>=cut)
    bv,_,ba,bp,_,bt=states['balanced'];pv,pm,_,pt,tm,_=states['conditional'];cut,tpc,fpc,fa=hybrid_cut(ba,pm,pv,vv,rare,known);add=(~bt)&np.isin(pt,rare)&(tm>=cut);hp=np.where(add,pt,bp);ha=bt|add
    assert np.array_equal(hp[bt],bp[bt]);assert np.array_equal(ha[bt],bt[bt]);result['hybrid']=evaluate(hp,ha,bp,tt,known,old,rare,parent)|dict(payload=result['balanced']['payload']+sum(a.nbytes for a in ps[1])+labels.nbytes,fit_s=fit_times['balanced']+fitp,predict_s=result['balanced']['predict_s']+result['conditional']['predict_s'],enabled=bool(np.isfinite(cut)),val_true=tpc,val_false=fpc,val_unknown_fa=fa,test_true=int(np.sum(add&(hp==tt))),test_wrong_known=int(np.sum(add&np.isin(tt,known)&(hp!=tt))),test_unknown=int(np.sum(add&~np.isin(tt,known))))
    _,_,_,pre,_,pre_ok=states['before'];anchor=pre_ok&(pre==tt)&np.isin(tt,old)
    for name,(_,_,_,p,_,accepted) in states.items():result[name]['old_retained']=int(np.sum(anchor&accepted&(p==tt)));result[name]['old_before_correct']=int(anchor.sum())
    result['hybrid']['old_retained']=int(np.sum(anchor&ha&(hp==tt)));result['hybrid']['old_before_correct']=int(anchor.sum());assert all(r['payload']<=CAP for r in result.values())
    return dict(seed=seed,old=[names[i] for i in old],rare=[names[i] for i in rare],unknown_cal=[names[i] for i in uv],unknown_test=[names[i] for i in ut],counts=[len(tr),len(rt),len(va),len(te)],models=result)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('archive',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();start=time.perf_counter();docs,y,s,names,prov=source(a.archive);h=HashingVectorizer(n_features=D,ngram_range=(1,2),alternate_sign=False,norm=None,stop_words='english',dtype=np.float64).transform(docs);del docs;print('SOURCE',prov,'nnz',h.nnz,flush=True);rows=[]
    for seed in SEEDS:
        r=run(h,y,s,names,seed);rows.append(r);print(seed,{k:(round(v['rare_f1'],4),round(v['known_f1'],4),round(v['unknown_fa'],4)) for k,v in r['models'].items()},flush=True)
    a.output.write_text(json.dumps(dict(source=prov,rows=rows,runtime_s=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
