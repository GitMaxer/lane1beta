"""GTDB R220 ar53 metadata explicit two-view lineage-string translation."""
import argparse,csv,gzip,json
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
from .taxonomy_cross_space import parse_lineage,group_weights,features,GeometryModel,FrequencyModel,exact_names,majority,calibrate,evaluate

ARCHIVE_SHA='cf2bb46db5e731034c527e243c194720834f593daac87a177bf3033565a91c6c'
SEEDS=(19001,19009,19013,19031,19037,19051)
RANKS=(3,4,5);LAMBDAS=(.001,.01,.1,1.)

def file_hash(p):return sha256(p.read_bytes()).hexdigest()
def save(p,x):
    raw=json.dumps(x,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode();p.write_bytes(gzip.compress(raw,mtime=0));return file_hash(p)

class Union:
    def __init__(self,n):self.p=list(range(n))
    def root(self,i):
        while self.p[i]!=i:self.p[i]=self.p[self.p[i]];i=self.p[i]
        return i
    def merge(self,a,b):
        a,b=self.root(a),self.root(b);self.p[max(a,b)]=min(a,b)

def read_archive(path):
    if file_hash(path)!=ARCHIVE_SHA:raise ValueError('wrong official archive')
    with gzip.open(path,'rt')as f:
        reader=csv.DictReader(f,delimiter='\t')
        # Only required taxonomy/provenance fields consumed; no sequences,
        # genomic features, locations, biological function or phenotype.
        raw=[(r['accession'],r['ncbi_genbank_assembly_accession'],r['gtdb_genome_representative'],r['ncbi_species_taxid'],parse_lineage(r['gtdb_taxonomy']),parse_lineage(r['ncbi_taxonomy']))for r in reader]
    if len(set(r[0]for r in raw))!=len(raw):raise ValueError('nonunique accession')
    raw.sort();u=Union(len(raw));seen={}
    for i,(acc,alias,rep,taxid,g,n) in enumerate(raw):
        keys=[('assembly',acc.split('_',1)[-1]),('representative',rep),('pair',g,n),('gtdb_species',g)]
        if alias not in ('','none','na'):keys.append(('assembly',alias))
        if n[-1]:
            keys.append(('ncbi_species',n))
            if taxid not in ('','none','na','0','-1'):keys.append(('ncbi_species_taxid',taxid))
        for k in keys:
            if k in seen:u.merge(i,seen[k])
            else:seen[k]=i
    pair_seen=set();rows=[]
    for i,(acc,alias,rep,taxid,g,n) in enumerate(raw):
        if (g,n)in pair_seen:continue
        pair_seen.add((g,n));rows.append((acc,u.root(i),g,n))
    return rows,dict(raw_accessions=len(raw),unique_pairs=len(rows),duplicate_pairs_removed=len(raw)-len(rows),species_components=len(set(v[1]for v in rows)),source_domains_disagree=sum(g[0]!=n[0]for _,_,g,n in rows),max_species_component=max(Counter(v[1]for v in rows).values()))

def split_rows(rows,direction,rank,scope,seed):
    # Source parent context holdout; merge all related species groups
    # sharing a parent name so neither axis leaks across partitions.
    a=2+direction;b=3-direction;chosen=[r for r in rows if scope=='species'or r[a][rank-1]]
    groups=sorted(set(r[1]for r in chosen));mapping={g:i for i,g in enumerate(groups)};u=Union(len(groups));seen={}
    if scope=='context':
        for v in chosen:
            k=v[a][rank-1];g=mapping[v[1]]
            if k in seen:u.merge(g,seen[k])
            else:seen[k]=g
    comp={g:u.root(i)for g,i in mapping.items()};G=sorted(set(comp.values()));rng=np.random.default_rng(seed);G=rng.permutation(G);n=len(G);nfit=max(1,int(.6*n));ncal=max(1,int(.2*n));sets=(set(G[:nfit]),set(G[nfit:nfit+ncal]),set(G[nfit+ncal:]))
    if any(not x for x in sets):raise ValueError('insufficient split groups')
    parts=tuple([r for r in chosen if comp[r[1]]in v]for v in sets)
    if scope=='context':
        cc=tuple({v[a][rank-1]for v in p}for p in parts)
        assert not any(x&y for i,x in enumerate(cc)for y in cc[i+1:])
    ss=tuple({r[1]for r in p}for p in parts);assert not any(x&y for i,x in enumerate(ss)for y in ss[i+1:])
    return parts,n,len(rows)-len(chosen)

def prepare(archive,out):
    out.mkdir(parents=True,exist_ok=True);rows,stats=read_archive(archive);cases=[]
    for direction in (0,1):
      for rank in RANKS:
       for scope in ('species','context'):
        for seed in SEEDS:
            parts,ng,excluded=split_rows(rows,direction,rank,scope,seed);a=2+direction;b=3-direction;stem=f'{direction}-{rank}-{scope}-{seed}'
            src={};tar={};counts=[]
            for name,part in zip(('fit','cal','held'),parts,strict=True):
                x=[(r[0],r[1],r[a][:rank+1])for r in part];y=[(r[0],r[b][:rank+1])for r in part];src[name]=x
                p=out/(stem+'-'+name+'-target.json.gz');tar[name+'_target']=p.name;tar[name+'_sha']=save(p,y)
                counts.append(dict(partition=name,rows=len(x),groups=len({r[1]for r in part}),source_parent_contexts=len({r[a][rank-1]for r in part if r[a][rank-1]}),target_known=sum(bool(r[b][rank])for r in part),source_rank_known=sum(bool(r[a][rank])for r in part)))
            p=out/(stem+'-source.json.gz');s=save(p,src)
            cases.append(dict(direction='GTDB_to_NCBI'if direction==0 else'NCBI_to_GTDB',rank=('order','family','genus')[rank-3],rank_index=rank,scope=scope,seed=seed,group_components=ng,excluded_missing_parent=excluded,counts=counts,source=p.name,source_sha=s,**tar))
    (out/'manifest.json').write_text(json.dumps(dict(version='goa.gtdb-r220-cross-space.v1',archive_sha=ARCHIVE_SHA,stats=stats,cases=cases),sort_keys=True,indent=2))

def load(p,expected):
    if file_hash(p)!=expected:raise ValueError('source shard hash')
    return json.loads(gzip.decompress(p.read_bytes()))

def fit_select(x,y,g,kind,seed,rank=None):
    if kind=='orthogonal':return .01
    gg=np.asarray(g);groups=sorted(set(g));rng=np.random.default_rng(seed);folds=np.array_split(rng.permutation(groups),3);loss={l:[]for l in LAMBDAS}
    for fold in folds:
        v=np.isin(gg,fold);t=~v
        if not v.any()or not t.any():continue
        ix=np.flatnonzero(t);iv=np.flatnonzero(v);train=[x[i]for i in ix];target=[y[i]for i in ix];valid=[x[i]for i in iv];Y=np.asarray([features(y[i])for i in iv]);w=group_weights(gg[v])
        for lam in LAMBDAS:
            m=GeometryModel(train,target,gg[t],kind,lam,rank);p=m.vector(valid);loss[lam].append(float(w@np.mean((p-Y)**2,axis=1)))
    return min(LAMBDAS,key=lambda l:(np.mean(loss[l])if loss[l]else np.inf,l))

def case(root,meta):
    start=perf_counter();src=load(root/meta['source'],meta['source_sha']);source_ms=1000*(perf_counter()-start)
    def target(name):
        p=root/meta[name+'_target'];y=load(p,meta[name+'_sha']);assert [r[0]for r in y]==[r[0]for r in src[name]];return [tuple(r[1])for r in y]
    FY=target('fit');x=[tuple(r[2])for r in src['fit']];g=np.asarray([r[1]for r in src['fit']]);keep=np.asarray([bool(v[-1])for v in FY]);X=[a for a,k in zip(x,keep,strict=True)if k];Y=[a for a,k in zip(FY,keep,strict=True)if k];G=g[keep]
    Cx=[tuple(r[2])for r in src['cal']];Hx=[tuple(r[2])for r in src['held']];cg=np.asarray([r[1]for r in src['cal']]);hg=np.asarray([r[1]for r in src['held']]);assert not set(g)&set(cg)and not set(g)&set(hg)and not set(cg)&set(hg)
    vocab=set(v[-1]for v in Y);models=[]
    if not Y:raise ValueError('no FIT known target rows')
    maj=majority(Y,G,1)[0];models.append(('majority',lambda x:[maj]*len(x),len(maj.label.encode())+8,0,0.,0.,None,0))
    for normalized in (False,True):
        models.append(('normalized_name'if normalized else'exact_name',lambda x,a=normalized:exact_names(x,vocab,a),sum(len(v.encode())for v in vocab),0,0.,0.,None,0))
    for n in (1,3):
        t=perf_counter();m=FrequencyModel(X,Y,G,n);ms=1000*(perf_counter()-t);models.append((f'frequency{n}',m.predict,m.logical_bytes,0,ms,0.,None,0))
    for kind in ('global','orthogonal','factorized','local'):
        t=perf_counter();l=fit_select(X,Y,G,kind,meta['seed']+meta['rank_index']*100);cvms=1000*(perf_counter()-t);t=perf_counter();m=GeometryModel(X,Y,G,kind,l);ms=1000*(perf_counter()-t);models.append((kind,m.predict,m.model_bytes,m.vocab_bytes,ms,cvms,l,len(m.local)))
    # Strong exact reduced-rank ridge under local model's *actual* budget.
    rank=max(1,min(32,(m.model_bytes-64*8)//(2*64*8)));t=perf_counter();l=fit_select(X,Y,G,'lowrank',meta['seed']+meta['rank_index']*100,rank);cvms=1000*(perf_counter()-t);t=perf_counter();low=GeometryModel(X,Y,G,'lowrank',l,rank);ms=1000*(perf_counter()-t);assert low.model_bytes<=m.model_bytes
    models.append(('matched_lowrank',low.predict,low.model_bytes,low.vocab_bytes,ms,cvms,l,rank))
    pred=[];digest=sha256()
    for name,predict,mb,vb,fitms,cvms,lam,nlocal in models:
        t=perf_counter();cp=predict(Cx);hp=predict(Hx);read_ms=1000*(perf_counter()-t)
        digest.update(json.dumps([(a.label,a.confidence)for a in cp+hp],separators=(',',':')).encode());pred.append((name,cp,hp,mb,vb,fitms,cvms,lam,nlocal,read_ms))
    commit=digest.hexdigest();CY=target('cal');HY=target('held');cy=[a[-1]for a in CY];hy=[a[-1]for a in HY];rows=[]
    def context_groups(paths,groups):
        uu=Union(len(paths));seen={}
        for i,(p,g)in enumerate(zip(paths,groups,strict=True)):
            for k in (('species',int(g)),('parent',p[-2])):
                if k in seen:uu.merge(i,seen[k])
                else:seen[k]=i
        return np.asarray([uu.root(i)for i in range(len(paths))])
    cqual=context_groups(Cx,cg)if meta['scope']=='context'else cg;hqual=context_groups(Hx,hg)if meta['scope']=='context'else hg
    for name,cp,hp,mb,vb,fitms,cvms,lam,nlocal,ms in pred:
        t=calibrate(cp,cy,cqual,accuracy=.9);ce=evaluate(cp,cy,cqual,t);he=evaluate(hp,hy,hqual,t);ces=evaluate(cp,cy,cg,t);hes=evaluate(hp,hy,hg,t)
        known_name=np.asarray([v in vocab for v in hy]);known_source=np.asarray([bool(v[-1])for v in Hx]);unknown_target=np.asarray([not bool(v)for v in hy])
        def subset(mask):
            ix=np.flatnonzero(mask)
            return evaluate([hp[i]for i in ix],[hy[i]for i in ix],hqual[ix],t)if len(ix)else None
        seen_eval=subset(known_name);unseen_eval=subset(~known_name&~unknown_target);missing_source_eval=subset(~known_source&~unknown_target);wq=group_weights(hqual);vocab_upper=float(wq[known_name].sum()/max(wq[~unknown_target].sum(),1e-15))
        rows.append(dict(direction=meta['direction'],rank=meta['rank'],scope=meta['scope'],seed=meta['seed'],arm=name,cal=ce,held=he,cal_species_weighted=ces,held_species_weighted=hes,cal_qualification_groups=len(set(cqual)),held_qualification_groups=len(set(hqual)),held_seen_target=seen_eval,held_unseen_target=unseen_eval,held_missing_source_rank=missing_source_eval,held_vocabulary_accuracy_upper=vocab_upper,held_target_label_in_fit=int(known_name.sum()),held_source_rank_known=int(known_source.sum()),fit_rows=len(X),fit_groups=len(set(G)),fit_target_vocab=len(vocab),model_bytes=mb,shared_target_codebook_bytes=vb,fit_ms=fitms,fit_cv_ms=cvms,ridge=lam,local_contexts=nlocal if name=='local'else 0,reduced_rank=nlocal if name=='matched_lowrank'else None,read_cal_held_ms=ms,source_shard_bytes=(root/meta['source']).stat().st_size,fit_target_file_bytes=(root/meta['fit_target']).stat().st_size,cal_target_file_bytes=(root/meta['cal_target']).stat().st_size,held_target_audit_bytes=(root/meta['held_target']).stat().st_size,source_read_ms=source_ms,execution_permitted=False))
    return dict(direction=meta['direction'],rank=meta['rank'],scope=meta['scope'],seed=meta['seed'],prediction_commitment=commit,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.archive:prepare(a.archive,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());cases=[]
    for c in m['cases']:
        cases.append(case(a.shards,c));print(c['direction'],c['rank'],c['scope'],c['seed'],file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version=m['version'],manifest=m,cases=cases),sort_keys=True,allow_nan=False))
