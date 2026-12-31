"""M188 domain membership radius differs from exact source identity.\nActual motion/source provenance establishes co-observation; two qualified\nviews need not identify the unique motion within a physical domain.\nNested random-sign BPE hypervectors vs native64 and sparse controls.\n"""
import argparse,json
from pathlib import Path
import numpy as np
from .benchmark_kit_motion_caption import rows,physical,encode
from .benchmark_scope_operator import Native
from .paired_physical_embedding import kmeans,nearest,mutual_information
from .local_dendritic_intervention import unit
from .numeric_leaf_support import threshold,qualify

def run(seed,rs,cache):
    groups=sorted({r['group'] for r in rs});rng=np.random.default_rng(seed);groups=list(rng.permutation(groups));nf=max(1,int(.4*len(groups)));nc=max(1,int(.2*len(groups)));ns=max(1,int(.2*len(groups)))
    sets=[set(groups[:nf]),set(groups[nf:nf+nc]),set(groups[nf+nc:nf+nc+ns]),set(groups[nf+nc+ns:])]
    split={k:[i for i,r in enumerate(rs) if r['group'] in g] for k,g in zip(('fit','cal','support','held'),sets)}
    if min(map(len,split.values()))<5:return dict(seed=seed,qualified=False,counts={k:len(v) for k,v in split.items()})
    fi,ca,su,he=(split[k] for k in ('fit','cal','support','held'))
    x=np.stack([physical(r,0) for r in rs]);y=np.stack([physical(r,1) for r in rs]);a=np.concatenate((x[fi],y[fi]));mu=a.mean(0);sd=np.maximum(a.std(0),.05);_,_,vt=np.linalg.svd((a-mu)/sd,full_matrices=False)
    options=[]
    for d in (4,8,16):
        if d>=len(fi):continue
        z=(x-mu)/sd@vt[:d].T;w=(y-mu)/sd@vt[:d].T
        for k in (3,4,6,8):
            if k*3>2*len(fi):continue
            c=kmeans(np.concatenate((z[fi],w[fi])),k,seed+d*31+k)
            f=nearest(np.concatenate((z[fi],w[fi])),c);l=nearest(z[ca],c);r=nearest(w[ca],c)
            if np.min(np.bincount(f,minlength=k))<3 or len(set(l))<2 or len(set(r))<2:continue
            vals=[]
            for j in range(4):
                p=list(rng.permutation(len(ca)));p=dict(zip(p,p[1:]+p[:1]));vals.append(mutual_information(l,r[[p[i] for i in range(len(ca))]],k))
            mi=mutual_information(l,r,k);null=float(np.mean(vals));agree=float(np.mean(l==r))
            options.append((mi-null-.02*k,d,k,c,z,w,mi,null,agree))
    if not options:return dict(seed=seed,qualified=False,counts={k:len(v) for k,v in split.items()})
    _,d,k,c,z,w,mi,null,agree=max(options,key=lambda o:o[0])
    def domains(i):
        # Both views must agree, and relative distance support compared on
        # CAL; source ID is never an input to geometry route.
        ds=[np.sort(np.sum((c-v)**2,axis=1)) for v in (z[i],w[i])]
        aa,bb=nearest(z[i:i+1],c)[0],nearest(w[i:i+1],c)[0]
        margin=min((v[1]-v[0])/max(v[1],1e-12) for v in ds)
        support=-max(v[0] for v in ds)
        return int(aa) if aa==bb else None,float(margin),float(support)
    # CAL one view agreement and independent mismatched views. Fit only
    # physical model in prior step; CAL threshold includes hard mismatches.
    def pair(z0,w0):
        da=np.sum((c-z0)**2,axis=1);db=np.sum((c-w0)**2,axis=1);i=np.argmin(da);j=np.argmin(db);ds,dt=np.sort(da),np.sort(db)
        return int(i) if i==j else None,float(min((ds[1]-ds[0])/max(ds[1],1e-12),(dt[1]-dt[0])/max(dt[1],1e-12))),float(-max(ds[0],dt[0]))
    # Different physical clips can legitimately share one domain. Do not
    # use same-domain but different source identity as a negative. Source
    # identity is separately established by exact archive provenance.
    # CAL-only class-specific radius/margin, supported by >=3 subject groups.
    cal_by={}
    for i in ca:
        q,m,s=pair(z[i],w[i])
        if q is not None:cal_by.setdefault(q,[]).append((i,m,s))
    gate={}
    for q,vals in cal_by.items():
        if len({rs[i]['group'] for i,m,s in vals})<3:continue
        gate[q]=(float(np.quantile([m for i,m,s in vals],.1)),float(np.quantile([s for i,m,s in vals],.1)))
    def domain(i):
        q,m,s=domains(i);g=gate.get(q)
        return q if g is not None and m>=g[0] and s>=g[1] else None
    dmap={i:domain(i) for i in ca+su+he}
    # Each source motion contributes a single normalized caption bundle.
    # No held caption, label, or physical field enters text memory.
    vocab=sorted({v for i in su for q in rs[i]['captions'] if q in cache for v in cache[q]['bpe']});vi={v:j for j,v in enumerate(vocab)}
    df=np.zeros(len(vi))
    for i in su:
        for t in {v for q in rs[i]['captions'] if q in cache for v in cache[q]['bpe']}:df[vi[t]]+=1
    idf=np.log((len(su)+1)/(df+1))+1
    H=rng.choice((-1.,1.),size=(len(vi),512))
    def cue(q,mode):
        if mode not in ('bpe_tfidf','bpe_hash128','bpe_hash256','bpe_hash512'):return np.asarray(cache[q][mode])
        v=np.zeros(len(vi))
        for t in cache[q]['bpe']:
            if t in vi:v[vi[t]]+=1
        v=v*idf
        if mode!='bpe_tfidf':v=v@H[:,:int(mode[8:])]
        return unit(v) if np.linalg.norm(v)>0 else v
    def contrib(mode):
        out=[]
        for i in su:
            if dmap[i] is None:continue
            a=[cue(q,mode) for q in rs[i]['captions'] if q in cache]
            if not a or np.linalg.norm(np.sum(a,axis=0))<=1e-12:continue
            out.append((i,dmap[i],unit(np.sum(a,axis=0))))
        return out
    def build(obs):
        result={}
        for i,k,v in obs:result.setdefault(k,[]).append(v)
        return {k:unit(np.sum(v,axis=0)) for k,v in result.items() if len({rs[i]['group'] for i,k0,_ in obs if k0==k})>=2 and np.linalg.norm(np.sum(v,axis=0))>1e-12}
    def predictor(q,proto,mode):
        if not proto:return None,0.,0.
        v=cue(q,mode)
        if np.linalg.norm(v)<=1e-12:return None,0.,0.
        rank=sorted((float(v@p),d) for d,p in proto.items())[::-1]
        return rank[0][1],rank[0][0]-(rank[1][0] if len(rank)>1 else -1),rank[0][0]
    def evaluate(part,proto,mode,g):
        acc=dict(total=0,physical_qualified=0,correct=0,wrong=0,unqualified_accepted=0,refused=0)
        for i in part:
            for q in rs[i]['captions']:
                if q not in cache:continue
                acc['total']+=1;target=dmap[i];acc['physical_qualified']+=int(target is not None)
                pred,m,s=predictor(q,proto,mode)
                if pred is None or (g is not None and not qualify(g,m,s)):acc['refused']+=1
                elif pred==target:acc['correct']+=1
                else:acc['wrong']+=1;acc['unqualified_accepted']+=int(target is None)
        return acc
    allm={}
    for mode in ('native64','native_position64','hdc512','bpe_tfidf','bpe_hash128','bpe_hash256','bpe_hash512'):
        obs=contrib(mode);proto=build(obs)
        # Exact source-local removal, independently rebuilt prototype.
        if obs:
            removed=obs[0][0];retained=[r for r in obs if r[0]!=removed];after=build(retained)
            changed={obs[0][1]};unaffected=sum(k0 not in changed and k0 in after and np.array_equal(v,after[k0]) for k0,v in proto.items())
        else:unaffected=0
        # Equal dose source permutation; deranged clips, domain labels
        # shuffled from actual observed domain, not invented semantic classes.
        swap=list(range(len(obs)));rng.shuffle(swap);perm=dict(zip(swap,swap[1:]+swap[:1]));wrong=build([(i,obs[perm[j]][1],v) for j,(i,k0,v) in enumerate(obs)]) if obs else {}
        vals=[]
        for i in ca:
            for q in rs[i]['captions']:
                if q not in cache:continue
                p,m,s=predictor(q,proto,mode);vals.append((m,s,int(p is not None and p==dmap[i])))
        tg=threshold(vals)
        # threshold=None is a strict refusal, not ungated.
        strict=evaluate(he,proto,mode,tg) if tg is not None else dict(total=sum(q in cache for i in he for q in rs[i]['captions']),physical_qualified=sum(q in cache for i in he if dmap[i] is not None for q in rs[i]['captions']),correct=0,wrong=0,unqualified_accepted=0,refused=sum(q in cache for i in he for q in rs[i]['captions']))
        cal_strict=evaluate(ca,proto,mode,tg) if tg is not None else dict(correct=0,wrong=0)
        allm[mode]=dict(support_sources=len(obs),domains=len(proto),cal_gate=tg,cal_strict=cal_strict,cal_ungated=evaluate(ca,proto,mode,None),held_ungated=evaluate(he,proto,mode,None),held_strict=strict,mispaired_ungated=evaluate(he,wrong,mode,None),unaffected_geometry_exact=unaffected)
    safe=[m for m,v in allm.items() if v['cal_strict']['correct']>0 and v['cal_strict']['wrong']==0];chosen=max(safe,key=lambda m:(allm[m]['cal_strict']['correct'],m)) if safe else None
    return dict(seed=seed,qualified=True,selected=chosen,counts={k:len(v) for k,v in split.items()},subject_groups={k:len(g) for k,g in zip(split,sets)},dimension=d,domains=k,cal_mutual_information=mi,cal_null=null,cal_agreement=agree,physical_gate=gate,qualified_physical={k:sum(dmap[i] is not None for i in v) for k,v in split.items() if k!='fit'},models=allm)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--min-clips',type=int,default=60);p.add_argument('--limit',type=int);a=p.parse_args()
    rs,manifest=rows(a.assets,a.limit);assert len(rs)>=a.min_clips
    native=Native(a.assets,186101);cache=encode(native,rs,186101);panels=[]
    for seed in (187101,187111,187121,187131,187141,187151):
        v=run(seed,rs,cache);panels.append(v);print(seed,v.get('qualified'),v.get('qualified_physical'),{m:z['held_strict'] for m,z in v.get('models',{}).items()},flush=True)
    a.out.write_text(json.dumps(dict(scope='actual natural captions, class-specific CAL physical domain radius distinct from source identity, nested BPE HDC 128/256/512; held query only',source='https://doi.org/10.1089/big.2016.0028',manifest=manifest,clips=len(rs),caption_count=len(cache),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
