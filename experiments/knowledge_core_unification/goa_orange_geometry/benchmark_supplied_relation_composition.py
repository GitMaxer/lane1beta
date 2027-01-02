"""Public CLUTRR supplied relation-label operator test, no path discovery."""
import argparse,json,collections,time
from pathlib import Path
import numpy as np
from .supplied_relation_composition import *
from .benchmark_local_contrastive_revision import timing
SEEDS=(500101,500103,500107,500109,500113,500127)
REGS=(.001,.01,.1)
def pattern_metrics(rows,sets,sch):
    # Macro by base pattern; all observed rows count, ambiguous pattern not
    # collapsed to arbitrary one true output.
    d=collections.defaultdict(list);label_correct=0;single=0;correct=0;covered=0;top=0;amb=0
    for r,s in zip(rows,sets):
        a=bool(r.target in s);b=len(s)==1;c=a and b;t=bool(s and min(s)==r.target)
        lab=bool(b and sch.decoder.get((next(iter(s)),r.gender))==r.target_surface)
        d[r.path].append((a,b,c,t,lab));covered+=a;single+=b;correct+=c;top+=t;label_correct+=lab;amb+=len(s)>1
    v=np.array([np.mean(q,axis=0)for q in d.values()]);return dict(rows=len(rows),patterns=len(d),macro_coverage=float(np.mean(v[:,0])),macro_singleton=float(np.mean(v[:,1])),macro_strict_correct=float(np.mean(v[:,2])),macro_top1_lex=float(np.mean(v[:,3])),macro_label_correct=float(np.mean(v[:,4])),
       coverage=covered/len(rows),singleton=single,correct=correct,false_singleton=single-correct,ambiguous=amb,refused=len(rows)-single,conditional_precision=correct/single if single else None)
def prob_metrics(rows,probs,sch,threshold=None):
    R=len(sch.types);d=collections.defaultdict(list);got=0;accept=0;bad=0;label=0;raw=0
    for r,p in zip(rows,probs):
        a=int(np.argmax(p));ok=a==r.target;raw+=ok;use=threshold is not None and float(p[a])>=threshold;lab=sch.decoder.get((a,r.gender))==r.target_surface;label+=lab;accept+=use;got+=use and ok;bad+=use and not ok
        d[r.path].append((ok,lab,use,use and ok))
    v=np.array([np.mean(a,axis=0)for a in d.values()]);return dict(rows=len(rows),patterns=len(d),macro_accuracy=float(np.mean(v[:,0])),macro_label_accuracy=float(np.mean(v[:,1])),row_accuracy=raw/len(rows),row_label_accuracy=label/len(rows),
        macro_acceptance=float(np.mean(v[:,2])),macro_accepted_correct=float(np.mean(v[:,3])),accepted=accept,accepted_correct=got,false_accept=bad,accepted_precision=got/accept if accept else None)
def calibrate(rows,probs,sch):
    # Each pattern counts equally, require >=5 admitted distinct patterns.
    b=collections.defaultdict(list)
    for r,p in zip(rows,probs):b[r.path].append((float(np.max(p)),int(np.argmax(p)==r.target)))
    opts=[]
    for th in sorted({v[0][0]for v in b.values()}):
        a=[np.mean([q[1]for q in v])for v in b.values()if v[0][0]>=th]
        if len(a)>=5 and np.mean(a)>=.95:opts.append((len(a),float(np.mean(a)),-th))
    return -max(opts)[2]if opts else None
def set_prediction(rows,table,left=False,identity=False):
    cache={};out=[]
    for r in rows:
        path=cancel_identity(r.path,r.nodes)if identity else r.path
        if not path in cache:cache[path]=chart_set(path,table,left)
        out.append(cache[path])
    return out
def prob_prediction(rows,T,left=False,identity=False):
    cache={};out=[]
    for r in rows:
        path=cancel_identity(r.path,r.nodes)if identity else r.path
        if not path in cache:cache[path]=chart_prob(path,T,left)
        out.append(cache[path])
    return out
def inverse_set(rows,table,sch,left=False):
    p=sch.inverse;c={}
    for path in {r.path for r in rows}:
        inv=tuple(p[a]for a in path[::-1]);a=chart_set(path,table,left);b=chart_set(inv,table,left);c[path]=(frozenset(p[i]for i in a)==b)
    return dict(patterns=len(c),exact=sum(c.values()))
def inverse_prob(rows,T,sch,left=False):
    p=np.asarray(sch.inverse);vals=[];eq=[]
    for path in {r.path for r in rows}:
        inv=tuple(p[a]for a in path[::-1]);a=chart_prob(path,T,left);b=chart_prob(inv,T,left);vals.append(float(np.sum(abs(a-b[p]))));eq.append(int(np.argmax(b))==p[int(np.argmax(a))])
    return dict(patterns=len(eq),argmax_equivariant=int(sum(eq)),mean_l1=float(np.mean(vals)),max_l1=float(np.max(vals)))
def group_digest(rows):
    h=hashlib.sha256()
    for r in sorted(rows,key=lambda a:a.sid):h.update(r.sid.encode()+bytes(r.path)+b'\0')
    return h.hexdigest()
def panel(sch,rows,long,seed):
    fit,cal,short=split_patterns(rows,seed);R=len(sch.types);D=6
    groups=[{r.path for r in z}for z in (fit,cal,short,long)]
    if any(groups[i]&groups[j]for i in range(len(groups))for j in range(i)):raise AssertionError("base relation combination leak")
    fit_tab=rule_table(fit);trip=tuple(sorted((a,b,c)for (a,b),v in fit_tab.items()for c in v));aug=inverse_aug(trip,sch.inverse)
    tables={'fit_chart':(fit_tab,False,False),'fit_left':(fit_tab,True,False),'official_chart':(sch.official,False,False),'official_left':(sch.official,True,False),
        'official_inverse_chart':(sch.reverse_closed,False,False),'official_identity_chart':(sch.official,False,True),'fit_identity_chart':(fit_tab,False,True)}
    res={}
    for k,(t,left,idn)in tables.items():
        rec=dict(bytes=3*sum(len(v)for v in t.values()),rules=sum(len(v)for v in t.values()))
        for name,z in [('cal',cal),('short',short),('long',long)]:
            ms,s=timing(lambda:set_prediction(z,t,left,idn),3);rec[name]=dict(pattern_metrics(z,s,sch),ms=ms)
        if not idn:rec['inverse']=inverse_set(long,t,sch,left)
        res[k]=rec
    # Same 6-d left/right role embeddings, same output orientation; local
    # composition probabilities learned only from distinct FIT proof triples.
    configs={};calmods={}
    for mode in ('product','additive','flat'):
        for inv in (False,True):
            tri=aug if inv else trip;opts=[]
            for reg in (.001,.01,.1):
                for restart in (0,1):
                    ms,(v,info)=timing(lambda:fit_local(tri,R,D,mode,reg,seed+restart*971),1);T=tensor(v,R,D,mode)
                    for left in (False,True):
                        q=prob_prediction(cal,T,left);m=prob_metrics(cal,q,sch)
                        opts.append((m['macro_accuracy'],reg,v,ms,info,left,restart))
            a,reg,v,ms,info,left,restart=max(opts,key=lambda x:(x[0],x[1],not x[5],-x[6]))
            ms2,(v,info2)=timing(lambda:fit_local(tri,R,D,mode,reg,seed,initial=v,maxiter=300),1);T=tensor(v,R,D,mode)
            # Fixed continuation and independent CAL choose left or interval.
            choices=[(prob_metrics(cal,prob_prediction(cal,T,l),sch)['macro_accuracy'],l)for l in (False,True)]
            _,left=max(choices,key=lambda a:(a[0],not a[1]));name=mode+('_inverse'if inv else'_actual')
            q=prob_prediction(cal,T,left);th=calibrate(cal,q,sch)
            res[name]=dict(bytes=v.nbytes,transient_tensor_bytes=T.nbytes,mode=mode,inverse_aug=inv,reg=reg,fit_ms=ms+ms2,fit_info=info2,selected_left=left,threshold=th,cal=prob_metrics(cal,q,sch,th),triples=len(tri))
            configs[name]=(T,left,th)
    # Strong direct flat sequence induction, independent of proof reductions.
    opts=[]
    for reg in (.001,.01,.1,1.):
        t=fit_sequence(fit,R,reg);q=[sequence_prob(r.path,R,t)for r in cal];opts.append((prob_metrics(cal,q,sch)['macro_accuracy'],reg,t))
    _,reg,t=max(opts,key=lambda a:(a[0],a[1]));q=[sequence_prob(r.path,R,t)for r in cal];th=calibrate(cal,q,sch)
    res['sequence_flat']=dict(bytes=sum(v.nbytes for v in t),reg=reg,threshold=th,cal=prob_metrics(cal,q,sch,th))
    primary=max(('product_actual','product_inverse'),key=lambda k:res[k]['cal']['macro_accuracy'])
    controls=('fit_chart','fit_left','additive_actual','additive_inverse','flat_actual','flat_inverse','sequence_flat')
    def score(k,s):return res[k][s].get('macro_accuracy',res[k][s].get('macro_strict_correct'))
    strongest=max(controls,key=lambda k:score(k,'cal'));same=max((k for k in controls if res[k]['bytes']<=res[primary]['bytes']),key=lambda k:score(k,'cal'))
    for name,(T,left,th)in configs.items():
        for sp,z in [('short',short),('long',long)]:
            ms,probs=timing(lambda:prob_prediction(z,T,left),1);res[name][sp]=dict(prob_metrics(z,probs,sch,th),ms=ms)
        res[name]['inverse']=inverse_prob(long,T,sch,left)
    for sp,z in [('short',short),('long',long)]:
        ms,q=timing(lambda:[sequence_prob(r.path,R,t)for r in z],1);res['sequence_flat'][sp]=dict(prob_metrics(z,q,sch,th),ms=ms)
    return dict(seed=seed,counts=[len(x)for x in (fit,cal,short,long)],patterns=[len(x)for x in groups],digests=[group_digest(x)for x in (fit,cal,short,long)],fit_triples=len(trip),inverse_aug_triples=len(aug),
       primary=primary,strongest=strongest,same=same,checks={k:{s:score(primary,s)-score(k,s)for s in ('cal','short','long')}for k in (strongest,same,'fit_chart')},joint=bool(all(score(primary,s)-score(k,s)>=.02 for k in (strongest,same,'fit_chart')for s in ('short','long'))),arms=res)
def run(root,out):
    sch,d=load(root);rows=d['train']+d['validation'];seen={r.path for r in rows};long=[r for r in d['test']if len(r.path)>3 and r.path not in seen]
    outrows=[]
    if out.exists():outrows=json.loads(out.read_text())['panels']
    for seed in SEEDS:
        if any(r['seed']==seed for r in outrows):continue
        t=time.perf_counter();p=panel(sch,rows,long,seed);p['wall_seconds']=time.perf_counter()-t;outrows.append(p)
        out.write_text(json.dumps(dict(pins=PINS,types=sch.types,source='CLUTRR/v1 gen_train23_test2to10 supplied ordered label paths and official rules',train_rows=len(rows),long_rows=len(long),long_base_patterns=len({r.path for r in long}),
          official_short_excluded=len(d['test'])-len(long),long_repeat_nodes=sum(len(set(r.nodes))<len(r.nodes)for r in long),panels=outrows),separators=(',',':'),allow_nan=False))
        print(seed,p['primary'],p['checks'],p['wall_seconds'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--clutrr',type=Path,required=True);a.add_argument('--out',type=Path,required=True);p=a.parse_args();run(p.clutrr,p.out)
