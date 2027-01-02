"""Fresh lex-category and lemma-disjoint multi-positive observed direct typed relations."""
import argparse,json,time,collections
from pathlib import Path
import numpy as np
from .benchmark_lexical_relation_geometry import WN_ARCHIVE,WN_NOUN,GROUPS,RELATIONS,load_archive,lexical
from .lexical_directed_contrastive import DIM,LexList,fit_space,hash_vector,sparse_doc,text_scores,split_lemma,lemma,words,sham,rank_stats,raw_score,fit_affine,fit_directed
from .benchmark_local_contrastive_revision import timing
SEEDS=(450101,450103,450107,450109,450113,450127)
REGS=(.01,.1,1.)
def make_list(nodes,edges,features,raw,groups,rel,seed,cap=180,K=32):
    q=[];y=[];m=[];p=[];gg=[];ss=[];cc=[];npf=[];sk=collections.Counter()
    for g in sorted(groups):
        known=collections.defaultdict(set)
        for a,b,r in edges:
            if r==rel and nodes[a].group==g and a!=b:known[a].add(b)
        targets=np.array(sorted({b for v in known.values()for b in v}),int);tx=np.stack([raw[i]for i in targets])
        rng=np.random.default_rng(seed+int(g)*1009+RELATIONS.index(rel)*1237);added=0
        for a in rng.permutation(list(sorted(known))):
            a=int(a);positives=sorted(known[a]);want=len(positives);rivals=np.flatnonzero([int(b)!=a and int(b)not in known[a]for b in targets])
            # All observed eligible positives retained, enough rival positions for
            # independent same-count sham; wide positive sets explicitly excluded.
            if want>=K or min(K-want,len(rivals))<want:
                sk['positive_or_sham_overflow']+=1;continue
            if len(rivals)<1:sk['no_rival']+=1;continue
            score=tx@raw[a];need=min(K-want,len(rivals));nh=need//2
            hard=rivals[np.lexsort((targets[rivals],-score[rivals]))[:nh]]
            rest=np.setdiff1d(rivals,hard,assume_unique=True);rd=rng.choice(rest,need-nh,replace=False)
            ids=np.r_[positives,targets[hard],targets[rd]];perm=rng.permutation(len(ids));ids=ids[perm]
            pp=np.isin(ids,positives);n=len(ids)
            if set(ids[pp])!=set(positives)or pp.sum()!=want or len(set(ids))!=n:raise AssertionError("all local observed positives present")
            aa=np.zeros((K,DIM));aa[:n]=np.stack([features[int(b)]for b in ids]);mm=np.arange(K)<n;pv=np.zeros(K,bool);pv[:n]=pp;ci=np.full(K,-1,int);ci[:n]=ids
            text=' '+' '.join(words(' '.join(nodes[a].lemmas)+' '+nodes[a].definition))+' '
            overlap=any((' '+l+' ')in text for b in positives for l in lemma(nodes[b])if l)
            q.append(features[a]);y.append(aa);m.append(mm);p.append(pv);gg.append(g);ss.append(a);cc.append(ci);npf.append(not overlap);added+=1
            if added==cap:break
        if added==0:raise ValueError(f'empty group {g} {rel}')
        sk['queries_'+str(g)]=added
    return LexList(np.stack(q),np.stack(y),np.stack(m),np.stack(p),np.asarray(gg),np.asarray(ss),np.stack(cc),np.asarray(npf)),dict(sk)
def verify(nodes,*inventories):
    senses=[];lemmas=[];groups=[]
    for inv in inventories:
        s=set(map(int,inv.source))|set(map(int,inv.candidate[inv.mask]));l={l for i in s for l in lemma(nodes[i])};g=set(inv.groups)
        for a,b,c in zip(senses,lemmas,groups):
            if s&a or l&b or g&c:raise AssertionError("sense/lemma/category split leak")
        senses.append(s);lemmas.append(l);groups.append(g)
    return [dict(senses=len(s),lemmas=len(l),categories=len(g))for s,l,g in zip(senses,lemmas,groups)]
def raw_text(inv,raw,sparse,space):
    a=np.zeros(inv.mask.shape);b=np.zeros_like(a);c=np.zeros_like(a)
    for i,src in enumerate(inv.source):
        for j in np.flatnonzero(inv.mask[i]):
            t=int(inv.candidate[i,j]);a[i,j]=-raw[int(src)]@raw[t]
            cos,bm=text_scores(sparse[int(src)],sparse[t],space);b[i,j]=-cos;c[i,j]=-bm
    return a,b,c
def zscores(s,mask):
    n=mask.sum(axis=1);mu=np.sum(np.where(mask,s,0.),axis=1)/n
    z=s-mu[:,None];sd=np.sqrt(np.sum(np.where(mask,z*z,0.),axis=1)/n)
    return z/np.maximum(sd[:,None],1e-8)
def arm_record(cal,held,fn,n,fit_ms=0.,extra=None):
    a=rank_stats(fn(cal),cal);ms,s=timing(lambda:fn(held),3)
    return dict(bytes=n,cal=a,held=rank_stats(s,held),fit_ms=fit_ms,held_ms=ms,extra=extra or {})
def evaluate(fit,cal,held,raw,sparse,space,seed):
    # All model and blend choices use FIT/CAL; HELD scores evaluated after selection.
    ca,cb,cc=raw_text(cal,raw,sparse,space);hiddens={};calrec={};chosen={}
    for name,s in [('raw128',ca),('sparse_cos',cb),('bm25',cc)]:
        calrec[name]=dict(bytes=0,cal=rank_stats(s,cal))
    blend=[]
    for v in (.25,.5,.75):
        s=v*zscores(cb,cal.mask)+(1-v)*zscores(cc,cal.mask);blend.append((rank_stats(s,cal)['macro_mrr'],v))
    _,bv=max(blend);calrec['blend']=dict(bytes=8,cal=rank_stats(bv*zscores(cb,cal.mask)+(1-bv)*zscores(cc,cal.mask),cal),extra=dict(weight=bv))
    chosen['hash64']=(lambda inv:raw_score(inv,'cos'),0,0.,{})
    for name,r in [('affine',None),('low_affine',4)]:
        opts=[]
        for reg in (.001,.01,.1,1.):
            ms,t=timing(lambda:fit_affine(fit,reg,r),1);val=rank_stats(raw_score(cal,name,t),cal)['macro_mrr'];opts.append((val,reg,t,ms))
        val,reg,t,ms=max(opts,key=lambda x:(x[0],x[1]));chosen[name]=(lambda inv,t=t,name=name:raw_score(inv,name,t),sum(a.nbytes for a in t),ms,dict(reg=reg,all_cal=[(o[1],o[0])for o in opts]))
    wrong=sham(fit,seed+971)
    for mode in ('rawdiag','diag','rank4','full'):
        for kind in (('actual',)if mode=='rawdiag'else('actual','sham')):
            label=mode+'_'+kind;p=fit.pos if kind=='actual'else wrong;opts=[]
            for reg in REGS:
                ms,(t,info)=timing(lambda:fit_directed(fit,p,mode,reg,seed+71),1);val=rank_stats(raw_score(cal,mode,t),cal)['macro_mrr']
                opts.append((val,reg,t,ms,info))
            val,reg,t,ms,info=max(opts,key=lambda x:(x[0],x[1]))
            # Frozen continuation of selected optimizer on same FIT objective, no held retuning.
            ms2,(t,info2)=timing(lambda:fit_directed(fit,p,mode,reg,seed+71,initial=t,maxiter=300),1)
            chosen[label]=(lambda inv,t=t,mode=mode:raw_score(inv,mode,t),t.nbytes,ms+ms2,dict(reg=reg,initial=info,continued=info2,all_cal=[dict(reg=o[1],mrr=o[0],**o[4])for o in opts]))
    for k,(fn,n,ms,extra)in chosen.items():calrec[k]=dict(bytes=n,cal=rank_stats(fn(cal),cal),fit_ms=ms,extra=extra)
    primary=max(('diag_actual','rank4_actual','full_actual'),key=lambda k:calrec[k]['cal']['macro_mrr'])
    controls=[k for k in calrec if not k.endswith('_sham')and not k in ('diag_actual','rank4_actual','full_actual')]
    cbudget=max((k for k in controls if calrec[k]['bytes']<=calrec[primary]['bytes']),key=lambda k:calrec[k]['cal']['macro_mrr'])
    call=max(controls,key=lambda k:calrec[k]['cal']['macro_mrr']);shamname=primary.replace('_actual','_sham')
    t=time.perf_counter();ha,hb,hc=raw_text(held,raw,sparse,space);textms=(time.perf_counter()-t)*1e3
    for name,s in [('raw128',ha),('sparse_cos',hb),('bm25',hc),('blend',bv*zscores(hb,held.mask)+(1-bv)*zscores(hc,held.mask))]:
        calrec[name].update(held=rank_stats(s,held),held_ms=textms if name!='blend'else 0.)
    for k,(fn,n,ms,extra)in chosen.items():
        tms,s=timing(lambda:fn(held),3);calrec[k].update(held=rank_stats(s,held),held_ms=tms)
    def gate(c,sp):
        a=calrec[primary][sp];b=calrec[c][sp];g=a['macro_mrr']-b['macro_mrr'];w=sum(a['per_group'][k]['mrr']>b['per_group'][k]['mrr']for k in b['per_group'])
        return dict(gain=g,wins=w,pass_gate=bool(g>=.01 and w>=2))
    checks={k:{s:gate(k,s)for s in ('cal','held')}for k in (cbudget,call,shamname)}
    return dict(primary=primary,budget_control=cbudget,all_control=call,sham=shamname,checks=checks,joint=bool(all(q['pass_gate']for a in checks.values()for q in a.values())),arms=calrec,
        fit_pos=int(fit.pos.sum()),fit_sham=int(wrong.sum()),no_sham_overlap=bool(not np.any(wrong&fit.pos)),held_feature_cache_bytes=int(held.q.nbytes+held.y.nbytes),held_scores=int(held.mask.sum()),cal_scores=int(cal.mask.sum()),fit_scores=int(fit.mask.sum()))
def run(path,out):
    nodes,edges,names=load_archive(path);rows=[]
    if out.exists():rows=json.loads(out.read_text())['panels']
    raw={}
    for seed in SEEDS:
        order=np.random.default_rng(seed).permutation(GROUPS);groups=(order[:5],order[5:8],order[8:])
        keep,part=split_lemma(nodes,groups);eligible=[(a,b,r)for a,b,r in edges if a in keep and b in keep and nodes[a].group==nodes[b].group]
        ids=sorted({i for a,b,r in eligible for i in (a,b)})
        space=fit_space([nodes[i]for i in keep if part[nodes[i].group]==0])
        f={};sparse={}
        for i in ids:
            if i not in raw:raw[i]=lexical(nodes[i])
            f[i]=hash_vector(nodes[i],space);sparse[i]=sparse_doc(nodes[i],space)
        for rel in RELATIONS:
            if any(r['seed']==seed and r['relation']==rel for r in rows):continue
            t=time.perf_counter();q=[make_list(nodes,eligible,f,raw,gg,rel,seed)for gg in groups];fit,cal,held=[r[0]for r in q]
            disjoint=verify(nodes,fit,cal,held);r=evaluate(fit,cal,held,raw,sparse,space,seed)
            r.update(seed=seed,relation=rel,groups=[z.tolist()for z in groups],inventories=[z.digest()for z in (fit,cal,held)],inventory_counts=[len(z.q)for z in (fit,cal,held)],disjoint=disjoint,
                skips=[z[1]for z in q],eligible_edges=len(eligible),kept_synsets=len(keep),idf_numeric_bytes=space.numeric_bytes,idf_key_bytes=space.key_bytes,idf_fit_docs=space.n,wall_seconds=time.perf_counter()-t)
            rows.append(r);out.write_text(json.dumps(dict(archive=WN_ARCHIVE,member=WN_NOUN,panels=rows),separators=(',',':'),allow_nan=False))
            print(seed,rel,r['primary'],r['checks'],r['wall_seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wordnet',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.wordnet,a.out)
