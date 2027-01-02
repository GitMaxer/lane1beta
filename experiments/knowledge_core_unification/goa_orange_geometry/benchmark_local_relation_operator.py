"""G60 explicit local lexical reference pairs, category-held ranking audit."""
import argparse,collections,hashlib,json
from pathlib import Path
from time import perf_counter
import numpy as np
from .benchmark_lexical_relation_geometry import load_archive,lexical,GROUPS,RELATIONS,WN_ARCHIVE,WN_NOUN
from .local_relation_operator import fit_local,LocalOperator,rank_scores

SEEDS=(23141,23143,23147);BUDGETS=(8,16,32);CAP=64
SIMPLE=('raw64','centroid','global_translation','local_translation','weighted.2','weighted.5','dual.1','dual1')
GEOMETRY=('rotor','complex.1','complex1','ortho4','ortho8','affine4.1','affine4_1','affine8.1','affine8_1')
AUDIT=('raw128','global_full')

def digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        x=np.ascontiguousarray(a);h.update(str(x.shape).encode()+b'\0'+str(x.dtype).encode()+b'\0');h.update(x.tobytes())
    return h.hexdigest()
def model_digest(m):return digest(*m.arrays)

def build_sources(path):
    nodes,edges,_=load_archive(path);local={}
    for g in GROUPS:
        for r in RELATIONS:
            local[g,r]=tuple((a,b)for a,b,rel in edges if rel==r and nodes[a].group==g and nodes[b].group==g and a!=b)
    ids=np.array(sorted({i for a in local.values()for pair in a for i in pair}),dtype=np.int64)
    x=np.stack([lexical(nodes[int(i)])for i in ids]);ix={int(k):i for i,k in enumerate(ids)}
    return local,ids,x,ix

def project(x,seed):
    U=np.linalg.qr(np.random.default_rng(seed+991).normal(size=(128,64)),mode='reduced')[0]
    z=x@U;z=z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-12)
    return z,digest(U)

def supports_and_inventory(pairs,g,r,seed,x,ix):
    rng=np.random.default_rng(seed+g*1009+RELATIONS.index(r)*1237)
    support=[];used=set()
    for i in rng.permutation(len(pairs)):
        a,b=pairs[int(i)]
        if a not in used and b not in used:
            support.append((a,b));used.update((a,b))
        if len(support)==max(BUDGETS):break
    if len(support)<max(BUDGETS):return None
    known=collections.defaultdict(set)
    for a,b in pairs:known[a].add(b)
    targets=np.array(sorted({b for a,b in pairs if b not in used}),np.int64)
    tx=x[[ix[int(b)]for b in targets]]
    queries=[];candidates=[];positives=[]
    for a in rng.permutation(np.array(sorted(known),np.int64)):
        a=int(a)
        if a in used:continue
        poslist=sorted(known[a]-used)
        if not poslist:continue
        legal=np.array([i for i,b in enumerate(targets)if int(b) not in known[a]and int(b)!=a],np.int64)
        if len(legal)<31:continue
        pos=int(rng.choice(poslist));score=tx@x[ix[a]]
        hard=legal[np.lexsort((targets[legal],-score[legal]))[:15]]
        remaining=np.setdiff1d(legal,hard,assume_unique=True);rd=rng.choice(remaining,size=16,replace=False)
        cand=np.r_[pos,targets[hard],targets[rd]];perm=rng.permutation(32);cand=cand[perm];p=int(np.where(perm==0)[0][0])
        assert a not in used and not set(map(int,cand))&used and len(set(map(int,cand)))==32
        assert all(int(b)not in known[a]for j,b in enumerate(cand)if j!=p)
        queries.append(a);candidates.append(cand);positives.append(p)
        if len(queries)==CAP:break
    if len(queries)<16:return None
    return np.array(support,np.int64),np.array(queries,np.int64),np.stack(candidates),np.array(positives,np.int64)

def global_models(local,fit,r,seed,x,ix):
    refs=[]
    for g in fit:
        ls=local[g,r];rng=np.random.default_rng(seed+g*503)
        refs.extend(ls[int(i)]for i in rng.choice(len(ls),min(256,len(ls)),replace=False))
    ref=np.array(refs,np.int64);a=x[[ix[int(i)]for i in ref[:,0]]];b=x[[ix[int(i)]for i in ref[:,1]]]
    return {'global_translation':fit_local(a,b,'translation'),'global_full':fit_local(a,b,'full',ridge=1.)},digest(ref,a,b),len(ref)

def build_local(x,y,name):
    if name=='raw64':return LocalOperator('raw',())
    if name in ('centroid','rotor'):return fit_local(x,y,name)
    if name=='local_translation':return fit_local(x,y,'translation')
    if name.startswith('weighted'):return fit_local(x,y,'weighted',temp=.2 if name.endswith('.2')else .5)
    if name.startswith('dual'):return fit_local(x,y,'dual',ridge=.1 if name.endswith('.1')else 1.)
    if name.startswith('complex'):return fit_local(x,y,'complex',ridge=.1 if name.endswith('.1')else 1.)
    if name.startswith('ortho'):return fit_local(x,y,'orthogonal',rank=int(name[-1]))
    if name.startswith('affine'):
        return fit_local(x,y,'affine',rank=int(name[6]),ridge=.1 if name.endswith('.1')else 1.)
    raise ValueError(name)

def metric(scores,p):
    gold=scores[np.arange(len(p)),p];greater=(scores>gold[:,None]+1e-12).sum(-1);ties=(np.abs(scores-gold[:,None])<=1e-12).sum(-1)
    rr=np.array([np.mean(1./np.arange(g+1,g+t+1))for g,t in zip(greater,ties,strict=True)])
    top=np.where(greater==0,1./ties,0.)
    return dict(n=len(p),mrr=float(rr.mean()),top1=float(top.mean()),mean_rank=float(np.mean(greater+(ties+1)/2)))

def evaluate_context(local,g,r,seed,x,x128,ix,global_m):
    inv=supports_and_inventory(local[g,r],g,r,seed,x,ix)
    if inv is None:return None
    support,qid,cid,p=inv;q=x[[ix[int(i)]for i in qid]];ci=np.array([[ix[int(i)]for i in row]for row in cid]);c=x[ci]
    raw128=np.einsum('nd,nkd->nk',x128[[ix[int(i)]for i in qid]],x128[ci]);out={}
    for K in BUDGETS:
        ref=support[:K];a=x[[ix[int(i)]for i in ref[:,0]]];b=x[[ix[int(i)]for i in ref[:,1]]];rows={}
        for name in (*SIMPLE,*GEOMETRY,*AUDIT):
            start=perf_counter()
            if name=='raw128':s=raw128;mem=0
            else:
                m=global_m[name]if name in global_m else build_local(a,b,name)
                s=rank_scores(m.predict(q),c);mem=m.numeric_nbytes
            ms=(perf_counter()-start)*1000;rows[name]=dict(**metric(s,p),numeric_bytes=mem,ms=ms)
        out[str(K)]=dict(support_sha=digest(ref,a,b),support_pairs=K,metrics=rows)
    return dict(group=g,inventory_sha=digest(qid,cid,p,q,c),queries=len(qid),max_support_sha=digest(support),budgets=out)

def means(rows,K):
    return {name:float(np.mean([r['budgets'][str(K)]['metrics'][name]['mrr']for r in rows]))for name in (*SIMPLE,*GEOMETRY,*AUDIT)}

def run_cal(local,z,x128,ix):
    panels=[]
    for seed in SEEDS:
        x,proj=project(x128,seed);groups=np.random.default_rng(seed).permutation(GROUPS);F,C,H=groups[:5],groups[5:8],groups[8:]
        for r in RELATIONS:
            gm,fit_sha,fit_count=global_models(local,F,r,seed,x,ix)
            rows=[v for g in C if (v:=evaluate_context(local,int(g),r,seed,x,x128,ix,gm))is not None]
            gates={}
            for K in BUDGETS:
                if not rows:raise ValueError('no CAL inventory')
                sc=means(rows,K);control=max(SIMPLE,key=lambda a:(sc[a],a));geo=max(GEOMETRY,key=lambda a:(sc[a],a));gains=[v['budgets'][str(K)]['metrics'][geo]['mrr']-v['budgets'][str(K)]['metrics'][control]['mrr']for v in rows]
                selected=geo if len(rows)==3 and sc[geo]-sc[control]>.02 and min(gains)>0 else control
                gates[str(K)]=dict(control=control,candidate=geo,selected=selected,cal_mrr=sc,cal_group_gains=gains)
            panels.append(dict(seed=seed,relation=r,fit_groups=F.tolist(),cal_groups=C.tolist(),held_groups=H.tolist(),projection_sha=proj,global_fit_sha=fit_sha,global_fit_pairs=fit_count,global_model_shas={k:model_digest(v)for k,v in gm.items()},gates=gates,cal_rows=rows))
    return dict(archive_sha=WN_ARCHIVE,noun_sha=WN_NOUN,panels=panels)

def run_held(local,ids,x128,ix,gate):
    if gate['archive_sha']!=WN_ARCHIVE or gate['noun_sha']!=WN_NOUN:raise ValueError('source/gate mismatch')
    panels=[]
    for p in gate['panels']:
        seed=p['seed'];r=p['relation'];x,proj=project(x128,seed);gm,sha,n=global_models(local,p['fit_groups'],r,seed,x,ix)
        assert proj==p['projection_sha']and sha==p['global_fit_sha']and n==p['global_fit_pairs']and {k:model_digest(v)for k,v in gm.items()}==p['global_model_shas']
        rows=[v for g in p['held_groups']if (v:=evaluate_context(local,int(g),r,seed,x,x128,ix,gm))is not None]
        out={}
        for K in BUDGETS:
            g=p['gates'][str(K)];sc=means(rows,K)
            out[str(K)]=dict(**g,held_mrr=sc,held_group_gains=[v['budgets'][str(K)]['metrics'][g['candidate']]['mrr']-v['budgets'][str(K)]['metrics'][g['control']]['mrr']for v in rows])
        panels.append(dict(seed=seed,relation=r,held_groups=p['held_groups'],gates=out,held_rows=rows))
    summary={}
    for r in RELATIONS:
        for K in BUDGETS:
            pp=[p for p in panels if p['relation']==r];g=[p['gates'][str(K)]for p in pp]
            summary[f'{r}/{K}']=dict(splits=len(g),held_groups=sum(len(p['held_rows'])for p in pp),queries=sum(v['queries']for p in pp for v in p['held_rows']),promotions=sum(v['selected'] in GEOMETRY for v in g),held_promoted_wins=sum(v['selected']in GEOMETRY and v['held_mrr'][v['selected']]>v['held_mrr'][v['control']]for v in g),mean_control=float(np.mean([v['held_mrr'][v['control']]for v in g])),mean_selected=float(np.mean([v['held_mrr'][v['selected']]for v in g])),mean_hypothetical_candidate=float(np.mean([v['held_mrr'][v['candidate']]for v in g])),held_mrr={name:float(np.mean([v['held_mrr'][name]for v in g]))for name in(*SIMPLE,*GEOMETRY,*AUDIT)})
    return dict(source_sha=WN_ARCHIVE,noun_sha=WN_NOUN,caveat='Actual direct lexical pointers, fixed lexical hash coordinates, explicit local observed support pairs, category-disjoint global FIT/CAL/HELD; support and every eval entity disjoint within each group. Observed target retrieval not missing fact verification, no graph or native.',summary=summary,panels=panels)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wordnet',type=Path,required=True);p.add_argument('--phase',choices=('cal','held'),required=True);p.add_argument('--gate',type=Path);a=p.parse_args()
    local,ids,x,ix=build_sources(a.wordnet)
    print(json.dumps(run_cal(local,ids,x,ix)if a.phase=='cal'else run_held(local,ids,x,ix,json.loads(a.gate.read_text())),indent=2))
