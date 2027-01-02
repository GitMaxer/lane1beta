"""Fresh lexical-first gated ambiguity refinement, finite observed positives."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_lexical_relation_geometry import WN_ARCHIVE,WN_NOUN,GROUPS,RELATIONS,load_archive,lexical
from .lexical_directed_contrastive import DIM,fit_space,hash_vector,sparse_doc,split_lemma,sham,rank_stats,raw_score,fit_directed
from .benchmark_lexical_directed_contrastive import make_list,verify,raw_text,zscores
from .lexical_ambiguity_refinement import margin,subset,gate_score,directed_features,lexical_features,fit_residual,acceptance,fit_acceptance
from .benchmark_local_contrastive_revision import timing
SEEDS=(460101,460103,460107,460109,460113,460127)
REGS=(.01,.1,1.)
def select_gate(cal,base,d,qs):
    choices=[]
    for th in qs:
        for a in (0.,.125,.25,.5,1.):
            s,g=gate_score(base,d,cal.mask,float(th),a);q=rank_stats(s,cal)
            choices.append(dict(mrr=q['macro_mrr'],threshold=float(th),alpha=a,admitted=int(g.sum())))
    return max(choices,key=lambda r:(r['mrr'],-r['admitted'],-r['alpha'],-r['threshold']))
def get_inputs(inv,nodes,raw,sparse,space,w):
    ms,(a,b,c)=timing(lambda:raw_text(inv,raw,sparse,space),1)
    base=w*zscores(b,inv.mask)+(1-w)*zscores(c,inv.mask)
    hms,H=timing(lambda:directed_features(inv),1)
    lms,L=timing(lambda:lexical_features(inv,nodes,raw,sparse,space,b,c,raw_score(inv,'cos')),1)
    return base,H,L,dict(text_ms=ms,directed_feature_ms=hms,lex_feature_ms=lms,directed_feature_bytes=H.nbytes,lex_feature_bytes=L.nbytes)
def eval_accept(scores,inv,cal_score,cal):
    th,opts=fit_acceptance(cal_score,cal)
    return dict(threshold=th,options=opts,cal=acceptance(cal_score,cal,th if th is not None else np.inf),held=acceptance(scores,inv,th if th is not None else np.inf))
def evaluate(fit,cal,held,nodes,raw,sparse,space,seed):
    # Strong exact sparse lexical fusion selected on CAL, no directed residual.
    fms,(_,fc,fb)=timing(lambda:raw_text(fit,raw,sparse,space),1)
    cms,(_,cc,cb)=timing(lambda:raw_text(cal,raw,sparse,space),1)
    lexical_opts=[]
    for w in np.linspace(0,1,11):
        b=w*zscores(cc,cal.mask)+(1-w)*zscores(cb,cal.mask)
        lexical_opts.append((rank_stats(b,cal)['macro_mrr'],float(w)))
    _,w=max(lexical_opts,key=lambda q:(q[0],q[1]))
    bf=w*zscores(fc,fit.mask)+(1-w)*zscores(fb,fit.mask);bc=w*zscores(cc,cal.mask)+(1-w)*zscores(cb,cal.mask)
    fm=margin(bf,fit.mask);qs=np.quantile(fm,[.1,.2,.35,.5]);fm=fm<=qs[-1];sub= subset(fit,fm)
    wpos=sham(sub,seed+125)
    fhd,Hf=timing(lambda:directed_features(fit),1);chd,Hc=timing(lambda:directed_features(cal),1)
    fl,Lf=timing(lambda:lexical_features(fit,nodes,raw,sparse,space,fc,fb,raw_score(fit,'cos')),1)
    cl,Lc=timing(lambda:lexical_features(cal,nodes,raw,sparse,space,cc,cb,raw_score(cal,'cos')),1)
    features={'directed':(Hf,Hc),'simple':(Lf,Lc)}
    models={};recs={}
    for mode,(F,C)in features.items():
        for kind in ('actual','sham'):
            name=mode+'_'+kind;p=sub.pos if kind=='actual'else wpos;opts=[]
            for reg in REGS:
                ms,(t,info)=timing(lambda:fit_residual(sub,bf[fm],F[fm],p,reg),1)
                d=C@t;g=select_gate(cal,bc,d,qs);opts.append((g,reg,t,ms,info))
            v,reg,t,ms,info=max(opts,key=lambda a:(a[0]['mrr'],-a[0]['admitted'],-a[0]['alpha'],a[1]))
            # Frozen continuation and CAL reselection of gate on same data only.
            ms2,(t,info2)=timing(lambda:fit_residual(sub,bf[fm],F[fm],p,reg,initial=t,maxiter=300),1)
            g=select_gate(cal,bc,C@t,qs);models[name]=(mode,t,g)
            recs[name]=dict(bytes=t.nbytes,reg=reg,choice=g,fit_ms=ms+ms2,fit_info=info2,all_cal=[dict(reg=a[1],**a[0])for a in opts])
    # Strong fresh direct full model (all FIT), and low-margin rank fusion with it.
    opts=[]
    for reg in REGS:
        ms,(t,info)=timing(lambda:fit_directed(fit,fit.pos,'full',reg,seed+111),1)
        opts.append((rank_stats(raw_score(cal,'full',t),cal)['macro_mrr'],reg,t,ms,info))
    _,reg,full,ms,info=max(opts,key=lambda a:(a[0],a[1]));ms2,(full,info2)=timing(lambda:fit_directed(fit,fit.pos,'full',reg,seed+111,initial=full,maxiter=300),1)
    df=zscores(raw_score(cal,'full',full),cal.mask);g=select_gate(cal,bc,df,qs)
    recs['full_fusion']=dict(bytes=full.nbytes,reg=reg,choice=g,fit_ms=ms+ms2,fit_info=info2)
    recs['full_direct']=dict(bytes=full.nbytes,reg=reg,fit_ms=ms+ms2,fit_info=info2)
    recs['baseline']=dict(bytes=0,choice=dict(threshold=-1.,alpha=0.,admitted=0))
    cs={'baseline':bc,'full_direct':raw_score(cal,'full',full)}
    cg={'baseline':np.zeros(len(cal.q),bool),'full_direct':np.ones(len(cal.q),bool)}
    for name,(mode,t,g)in models.items():cs[name],cg[name]=gate_score(bc,features[mode][1]@t,cal.mask,g['threshold'],g['alpha'])
    # g was overwritten by loop variable above; use frozen full fusion record.
    gf=recs['full_fusion']['choice'];cs['full_fusion'],cg['full_fusion']=gate_score(bc,df,cal.mask,gf['threshold'],gf['alpha'])
    for k in cs:recs[k]['cal']=rank_stats(cs[k],cal)
    primary=max(('directed_actual','full_fusion'),key=lambda k:(recs[k]['cal']['macro_mrr'],-recs[k]['bytes']))
    simple='simple_actual';shamname=max(('directed_sham','simple_sham'),key=lambda k:recs[k]['cal']['macro_mrr'])
    # Only now access held text scoring and transform.
    bh,Hh,Lh,prep=get_inputs(held,nodes,raw,sparse,space,w)
    fs={'baseline':bf,'full_direct':raw_score(fit,'full',full)};hs={'baseline':bh,'full_direct':raw_score(held,'full',full)}
    fg={'baseline':np.zeros(len(fit.q),bool),'full_direct':np.ones(len(fit.q),bool)};hg={'baseline':np.zeros(len(held.q),bool),'full_direct':np.ones(len(held.q),bool)}
    for name,(mode,t,g)in models.items():
        fs[name],fg[name]=gate_score(bf,features[mode][0]@t,fit.mask,g['threshold'],g['alpha'])
        FH=Hh if mode=='directed'else Lh
        ms,(hs[name],hg[name])=timing(lambda:gate_score(bh,FH@t,held.mask,g['threshold'],g['alpha']),3);recs[name]['prepared_held_ms']=ms
    fs['full_fusion'],fg['full_fusion']=gate_score(bf,zscores(fs['full_direct'],fit.mask),fit.mask,gf['threshold'],gf['alpha'])
    ms,(hs['full_fusion'],hg['full_fusion'])=timing(lambda:gate_score(bh,zscores(raw_score(held,'full',full),held.mask),held.mask,gf['threshold'],gf['alpha']),3);recs['full_fusion']['prepared_held_ms']=ms
    recs['full_direct']['prepared_held_ms']=timing(lambda:raw_score(held,'full',full),3)[0]
    for k in hs:
        recs[k].update(fit_known=rank_stats(fs[k],fit),held=rank_stats(hs[k],held),cal_admitted=int(cg[k].sum()),held_admitted=int(hg[k].sum()),held_outside_scores=int(held.mask[~hg[k]].sum()),
          acceptance=eval_accept(hs[k],held,cs[k],cal),held_multi_admitted=int(np.sum(hg[k]&(held.pos.sum(axis=1)>1))))
    def compare(ctrl,sp):
        rr=cal if sp=='cal'else held;S=cs if sp=='cal'else hs;G=cg[primary]if sp=='cal'else hg[primary]
        a=recs[primary][sp];b=recs[ctrl][sp];gain=a['macro_mrr']-b['macro_mrr'];wins=sum(a['per_group'][k]['mrr']>b['per_group'][k]['mrr']for k in b['per_group'])
        subgain=None
        if G.any():
            subinv=subset(rr,G);subgain=rank_stats(S[primary][G],subinv)['macro_mrr']-rank_stats(S[ctrl][G],subinv)['macro_mrr']
        return dict(gain=gain,wins=wins,admitted=int(G.sum()),admitted_gain=subgain,pass_gate=bool(gain>=.01 and wins>=2 and subgain is not None and subgain>=.02))
    checks={k:{s:compare(k,s)for s in ('cal','held')}for k in ('baseline',simple,shamname)}
    return dict(primary=primary,sham=shamname,checks=checks,joint=bool(all(q['pass_gate']for a in checks.values()for q in a.values())),arms=recs,lex_weight=w,lex_cal=lexical_opts,
      gate_thresholds=qs.tolist(),fit_low_queries=int(fm.sum()),fit_low_positive=int(sub.pos.sum()),fit_low_sham=int(wpos.sum()),fit_low_groups=len(set(sub.groups)),
      fit_scores=int(fit.mask.sum()),cal_scores=int(cal.mask.sum()),held_scores=int(held.mask.sum()),fit_preparation=dict(text_ms=fms,directed_feature_ms=fhd,lex_feature_ms=fl,directed_feature_bytes=Hf.nbytes,lex_feature_bytes=Lf.nbytes),
      cal_preparation=dict(text_ms=cms,directed_feature_ms=chd,lex_feature_ms=cl,directed_feature_bytes=Hc.nbytes,lex_feature_bytes=Lc.nbytes),held_preparation=prep)
def run(path,out):
    nodes,edges,names=load_archive(path);rows=[]
    if out.exists():rows=json.loads(out.read_text())['panels']
    raw={}
    for seed in SEEDS:
        order=np.random.default_rng(seed).permutation(GROUPS);groups=(order[:5],order[5:8],order[8:])
        keep,part=split_lemma(nodes,groups);eligible=[(a,b,r)for a,b,r in edges if a in keep and b in keep and nodes[a].group==nodes[b].group]
        ids=sorted({i for a,b,r in eligible for i in (a,b)});space=fit_space([nodes[i]for i in keep if part[nodes[i].group]==0])
        f={};sparse={}
        for i in ids:
            if i not in raw:raw[i]=lexical(nodes[i])
            f[i]=hash_vector(nodes[i],space);sparse[i]=sparse_doc(nodes[i],space)
        for rel in RELATIONS:
            if any(r['seed']==seed and r['relation']==rel for r in rows):continue
            t=time.perf_counter();q=[make_list(nodes,eligible,f,raw,gg,rel,seed)for gg in groups];fit,cal,held=[r[0]for r in q]
            disjoint=verify(nodes,fit,cal,held);r=evaluate(fit,cal,held,nodes,raw,sparse,space,seed)
            r.update(seed=seed,relation=rel,groups=[z.tolist()for z in groups],inventories=[z.digest()for z in (fit,cal,held)],inventory_counts=[len(z.q)for z in (fit,cal,held)],disjoint=disjoint,
                skips=[z[1]for z in q],eligible_edges=len(eligible),kept_synsets=len(keep),idf_numeric_bytes=space.numeric_bytes,idf_key_bytes=space.key_bytes,idf_fit_docs=space.n,wall_seconds=time.perf_counter()-t)
            rows.append(r);out.write_text(json.dumps(dict(archive=WN_ARCHIVE,member=WN_NOUN,panels=rows),separators=(',',':'),allow_nan=False))
            print(seed,rel,r['primary'],r['checks'],r['wall_seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wordnet',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.wordnet,a.out)
