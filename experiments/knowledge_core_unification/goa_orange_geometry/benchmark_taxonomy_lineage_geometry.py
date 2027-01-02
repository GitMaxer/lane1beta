"""GEO11 directly supplied GTDB typed lineage rank geometry, not graph search."""
from dataclasses import dataclass
from pathlib import Path
import argparse,collections,gzip,hashlib,json,time
import numpy as np
from .taxonomy_lineage_geometry import (WIDTHS,GEOMETRY_MODES,CONTROL_MODES,VARIANTS,META_WIDTH,checked_prefix,lcp,rank_steps,fit_chart,pair_arrays,LineageGeometry,audit_fingerprints,fingerprint_code,fingerprint_distance)

PINS={
'ar53':('c89ca02f3c824c7c143132857fcf791f3b5015e7c59c2303765d8e11f5f44876','8f824c59973a0655ab979f4496833be4aef28ee1fe55ab7bf311dc4180f726ce','d__Archaea'),
'bac120':('0e4318af347bf1afa31d323bdc82000b2a3823d6e67eac6a585465313207766d','03dd92ecf0d5ee24d79df2cb913439b99a69f7ffb5a7785947b4a6f8c4b07652','d__Bacteria')}
SEEDS=(110901,110907,110913)
SPLITS=(5,4) # family, order

@dataclass(frozen=True)
class Corpus:
    source:str
    source_sha:str
    content_sha:str
    genome_count:int
    lineages:tuple

    @property
    def summary(self):return dict(source=self.source,source_sha256=self.source_sha,content_sha256=self.content_sha,genome_count=self.genome_count,unique_complete_lineages=len(self.lineages),rank_unique_counts=[len({a[:k] for a in self.lineages}) for k in range(1,8)])


def load(path,source):
    if source not in PINS:raise ValueError('unknown pinned source')
    pin,content_pin,domain=PINS[source];h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    if h.hexdigest()!=pin:raise ValueError('archive digest changed')
    raw=hashlib.sha256();accessions=set();lineages=set()
    with gzip.open(path,'rb') as f:
        for line in f:
            raw.update(line);accession,t=line.decode('utf-8').rstrip('\n').split('\t');p=checked_prefix(t.split(';'))
            if len(p)!=7 or p[0]!=domain or not accession or accession in accessions:raise ValueError('invalid/duplicate explicit source row')
            accessions.add(accession);lineages.add(p)
    if raw.hexdigest()!=content_pin:raise ValueError('decompressed source changed')
    return Corpus(source,pin,content_pin,len(accessions),tuple(sorted(lineages)))


@dataclass(frozen=True)
class Inventory:
    source_sha:str
    lineages:tuple
    pairs:tuple
    candidates:tuple # (query, tuple of supplied explicit prefix candidates, true index)
    group_depth:int

    @property
    def sha(self):
        h=hashlib.sha256(b'GEO11:inventory:v1\0'+self.source_sha.encode()+str(self.group_depth).encode())
        for a,b in self.pairs:
            h.update(';'.join(a).encode()+b'\0'+';'.join(b).encode()+b'\n')
        for q,cs,p in self.candidates:
            h.update(';'.join(q).encode()+b'\0'+str(p).encode()+b'\0')
            for c in cs:h.update(';'.join(c).encode()+b'\0')
            h.update(b'\n')
        return h.hexdigest()

    @property
    def target(self):return np.array([rank_steps(a,b) for a,b in self.pairs],dtype=np.float64)

    @property
    def counts(self):
        counts=collections.Counter();retr=collections.Counter();list_lengths=collections.Counter()
        for a,b in self.pairs:
            k=lcp(a,b);counts['ancestor' if k==min(len(a),len(b)) else f'lcp{k}']+=1
        for q,c,p in self.candidates:retr[str(len(c[p]))]+=1;list_lengths[str(len(c))]+=1
        return dict(lineages=len(self.lineages),groups=len({a[:self.group_depth] for a in self.lineages}),pair_count=len(self.pairs),pair_types=dict(counts),ancestor_queries=len(self.candidates),ancestor_rank_counts=dict(retr),candidate_length_counts=dict(list_lengths))


def split_lineages(lineages,depth,seed):
    groups=sorted({a[:depth] for a in lineages});rng=np.random.default_rng(seed+depth*509);order=rng.permutation(len(groups));n=len(groups)
    if n<12:raise ValueError('insufficient disjoint lineage groups')
    sets=[{groups[j] for j in v} for v in (order[:n//2],order[n//2:3*n//4],order[3*n//4:])]
    splits=[tuple(a for a in lineages if a[:depth] in s) for s in sets]
    if any((set(a)&set(b) or {x[:depth] for x in a}&{x[:depth] for x in b}) for i,a in enumerate(splits) for b in splits[:i]):raise AssertionError('group leakage')
    return splits


def sampled_inventory(lineages,source_sha,depth,seed,*,pair_cap=100,ancestor_cap=300,query_cap=60):
    lineages=tuple(sorted(set(lineages)));rng=np.random.default_rng(seed);pairs=[];seen=set()
    # Group supplied strings by their literal prefixes and next rank. This is
    # direct equality bucketing, not a graph adjacency or traversal algorithm.
    for r in range(1,7):
        groups=collections.defaultdict(lambda:collections.defaultdict(list))
        for i,p in enumerate(lineages):groups[p[:r]][p[r]].append(i)
        elig=sorted(k for k,v in groups.items() if len(v)>1)
        if not elig:continue
        added=0
        for _ in range(pair_cap*50):
            g=groups[elig[int(rng.integers(len(elig)))]];keys=sorted(g);ii,jj=rng.choice(len(keys),2,replace=False);a=lineages[int(rng.choice(g[keys[ii]]))];b=lineages[int(rng.choice(g[keys[jj]]))];da=int(rng.integers(r+1,8));db=int(rng.integers(r+1,8));a=a[:da];b=b[:db]
            pair=tuple(sorted((a,b)))
            if pair in seen:continue
            if lcp(a,b)!=r:raise AssertionError('incorrect explicit prefix pair')
            seen.add(pair);pairs.append(pair);added+=1
            if added==pair_cap:break
    added=0
    for _ in range(ancestor_cap*50):
        p=lineages[int(rng.integers(len(lineages)))];da,db=sorted(map(int,rng.choice(np.arange(1,8),2,replace=False)));pair=(p[:da],p[:db]);pair=tuple(sorted(pair))
        if pair in seen:continue
        seen.add(pair);pairs.append(pair);added+=1
        if added==ancestor_cap:break
    candidates=[]
    for r in range(2,7):
        pool=sorted({p[:r] for p in lineages});index={p:i for i,p in enumerate(pool)};siblings=collections.defaultdict(list)
        for i,p in enumerate(pool):siblings[p[:-1]].append(i)
        k=min(16,len(pool))
        if k<4:continue
        qs=rng.choice(len(lineages),min(query_cap,len(lineages)),replace=False)
        for j in qs:
            q=lineages[int(j)];pos=index[q[:r]];hard=[x for x in siblings[q[:r-1]] if x!=pos];hard_ids=list(map(int,rng.choice(hard,min(7,len(hard),k-1),replace=False))) if hard else []
            remaining=np.array([i for i in range(len(pool)) if i!=pos and i not in hard_ids],dtype=np.int64);extra=list(map(int,rng.choice(remaining,k-1-len(hard_ids),replace=False)))
            ids=np.array([pos]+hard_ids+extra,dtype=np.int64);order=rng.permutation(k);ids=ids[order];true=int(np.where(order==0)[0][0]);cs=tuple(pool[int(i)] for i in ids)
            if len(set(cs))!=k or cs[true]!=q[:r]:raise AssertionError('invalid explicit candidate list')
            candidates.append((q,cs,true))
    if not pairs or not candidates:raise ValueError('insufficient direct inventory')
    return Inventory(source_sha,lineages,tuple(pairs),tuple(candidates),depth)


def pair_stats(dist,inv):
    target=inv.target;d=np.asarray(dist,dtype=np.float64)
    if d.shape!=target.shape or not np.isfinite(d).all() or np.any(d<0):raise ValueError('invalid chart distances')
    diff=d-target;groups=collections.defaultdict(list)
    for i,(a,b) in enumerate(inv.pairs):
        k=lcp(a,b);groups['ancestor' if k==min(len(a),len(b)) else f'lcp{k}'].append(i)
        groups['equal_depth' if len(a)==len(b) else 'unequal_depth'].append(i)
    def row(j):
        e=diff[j];t=target[j];return dict(count=len(j),rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(np.abs(e))),mean_relative_error=float(np.mean(np.abs(e)/np.maximum(t,1.))),max_abs=float(np.max(np.abs(e))))
    return dict(**row(np.arange(len(d))),by_type={k:row(j) for k,j in sorted(groups.items())})


def eval_pairs(model,inv):
    t=time.perf_counter();a,b=pair_arrays(model,inv.pairs);encode_ms=1000*(time.perf_counter()-t)
    t=time.perf_counter();d=model.score_distance(a,b);ms=1000*(time.perf_counter()-t)
    return pair_stats(d,inv),encode_ms,ms


def retr_arrays(model,inv):
    unique=sorted({a for q,cs,p in inv.candidates for a in (q,*cs)});bank=model.encode_many(unique);ind={p:i for i,p in enumerate(unique)};a=[];b=[];sizes=[]
    for q,cs,p in inv.candidates:
        a.extend([ind[q]]*len(cs));b.extend(ind[c] for c in cs);sizes.append(len(cs))
    return bank[a],bank[b],sizes


def rank_stats(d,sizes,inv):
    if len(d)!=sum(sizes) or not np.isfinite(d).all():raise ValueError('invalid candidate distances')
    stats=collections.defaultdict(list);start=0
    for (q,cs,p),k in zip(inv.candidates,sizes):
        a=d[start:start+k];start+=k;pos=a[p];others=np.delete(a,p);r=1+int(np.sum(others<=pos));margin=float(np.min(others)-pos)
        stats[len(cs[p])].append((r,margin))
    def row(v):
        rank=np.array([x[0] for x in v]);margins=np.array([x[1] for x in v]);return dict(count=len(v),top1=int(np.sum(rank==1)),mrr=float(np.mean(1/rank)),positive_margin_count=int(np.sum(margins>0)),tie_or_wrong_count=int(np.sum(margins<=0)),median_margin=float(np.median(margins)))
    return dict(**row([x for v in stats.values() for x in v]),by_rank={str(k):row(v) for k,v in sorted(stats.items())})


def eval_retr(model,inv):
    t=time.perf_counter();a,b,sizes=retr_arrays(model,inv);encode_ms=1000*(time.perf_counter()-t);t=time.perf_counter();d=model.score_distance(a,b);ms=1000*(time.perf_counter()-t);return rank_stats(d,sizes,inv),encode_ms,ms


def fingerprint_eval(inv,width):
    t=time.perf_counter();a=np.stack([fingerprint_code(x,width) for x,y in inv.pairs]);b=np.stack([fingerprint_code(y,width) for x,y in inv.pairs]);enc_ms=1000*(time.perf_counter()-t);t=time.perf_counter();d=fingerprint_distance(a,b);ms=1000*(time.perf_counter()-t)
    if not np.array_equal(d,inv.target):raise AssertionError('audited fingerprint mismatch')
    left=[];right=[];sizes=[]
    for q,cs,p in inv.candidates:
        a=fingerprint_code(q,width);left.extend([a]*len(cs));right.extend(fingerprint_code(c,width) for c in cs);sizes.append(len(cs))
    retr=rank_stats(fingerprint_distance(np.stack(left),np.stack(right)),sizes,inv)
    if retr['top1']!=len(inv.candidates):raise AssertionError('audited prefix retrieval mismatch')
    return dict(pair=pair_stats(d,inv),retrieval=retr,code_numeric_bytes=width*8,unpadded_fingerprint_numeric_bytes=56,metadata_reserved_numeric_bytes=META_WIDTH*8,pair_encode_ms=enc_ms,pair_score_ms=ms)


def panel(fit,cal,held,external,width,seed):
    rows={};models={}
    for mode in GEOMETRY_MODES+CONTROL_MODES:
        variants=[]
        for v in VARIANTS[mode]:
            t=time.perf_counter();m=fit_chart(fit.pairs,mode,v,width,seed,fit.sha);fit_ms=1000*(time.perf_counter()-t);cs,ce,cm=eval_pairs(m,cal);variants.append((cs['rmse'],m,cs,ce,cm,fit_ms))
        _,m,cs,ce,cm,fit_ms=min(variants,key=lambda v:v[0]);models[mode]=m;hs,he,hm=eval_pairs(m,held);hr,hre,hrm=eval_retr(m,held)
        rows[mode]=dict(variant=m.variant,cal_pair=cs,held_pair=hs,held_retrieval=hr,fit_ms=fit_ms,cal_encode_ms=ce,cal_score_ms=cm,held_encode_ms=he,held_pair_score_ms=hm,held_retrieval_encode_ms=hre,held_retrieval_score_ms=hrm,code_numeric_bytes=m.code_numeric_bytes,metadata_numeric_bytes=m.metadata_numeric_bytes,metadata=m.metadata.tolist(),state_sha256=m.state_digest,all_cal=[dict(variant=x[1].variant,rmse=x[0]) for x in variants])
    geom=min(GEOMETRY_MODES,key=lambda x:rows[x]['cal_pair']['rmse']);control=min(CONTROL_MODES,key=lambda x:rows[x]['cal_pair']['rmse']);guarded=geom if rows[geom]['cal_pair']['rmse']<.98*rows[control]['cal_pair']['rmse'] else control
    ex={}
    if external is not None:
        for mode in (geom,control):
            m=models[mode];ss,se,sm=eval_pairs(m,external);sr,sre,srm=eval_retr(m,external);ex[mode]=dict(pair=ss,retrieval=sr,encode_ms=se,score_ms=sm,retrieval_encode_ms=sre,retrieval_score_ms=srm,state_sha256=m.state_digest)
    return dict(seed=seed,width=width,group_depth=fit.group_depth,fit_sha256=fit.sha,cal_sha256=cal.sha,held_sha256=held.sha,fit_counts=fit.counts,cal_counts=cal.counts,held_counts=held.counts,cal_geometry_selected=geom,cal_control_selected=control,guarded_selected=guarded,rows=rows,fingerprint_control_held=fingerprint_eval(held,width),external_source_sha256=external.sha if external else None,external_rows=ex)


def summary(panels):
    out={}
    for depth in SPLITS:
        for width in WIDTHS:
            pp=[p for p in panels if p['group_depth']==depth and p['width']==width]
            if not pp:continue
            def agg(rs,external=False):
                ps=[r['pair' if external else 'held_pair'] for r in rs];qs=[r['retrieval' if external else 'held_retrieval'] for r in rs];return dict(mean_rmse=float(np.mean([r['rmse'] for r in ps])),mean_mae=float(np.mean([r['mae'] for r in ps])),pair_count=sum(r['count'] for r in ps),ancestor_top1=sum(r['top1'] for r in qs),ancestor_count=sum(r['count'] for r in qs),ancestor_mrr=float(np.mean([r['mrr'] for r in qs])),mean_score_ms=float(np.mean([r['score_ms' if external else 'held_pair_score_ms'] for r in rs])))
            a=dict(panels=len(pp),promoted=sum(p['guarded_selected'] in GEOMETRY_MODES for p in pp),geometry_held_wins=sum(p['rows'][p['cal_geometry_selected']]['held_pair']['rmse']<p['rows'][p['cal_control_selected']]['held_pair']['rmse'] for p in pp),geometry_selected=agg([p['rows'][p['cal_geometry_selected']] for p in pp]),control_selected=agg([p['rows'][p['cal_control_selected']] for p in pp]),guarded=agg([p['rows'][p['guarded_selected']] for p in pp]),arms={m:agg([p['rows'][m] for p in pp]) for m in GEOMETRY_MODES+CONTROL_MODES})
            if pp[0]['external_rows']:
                a['external_geometry_selected']=agg([p['external_rows'][p['cal_geometry_selected']] for p in pp],True);a['external_control_selected']=agg([p['external_rows'][p['cal_control_selected']] for p in pp],True);a['external_guarded']=agg([p['external_rows'][p['guarded_selected']] for p in pp],True);a['external_geometry_wins']=sum(p['external_rows'][p['cal_geometry_selected']]['pair']['rmse']<p['external_rows'][p['cal_control_selected']]['pair']['rmse'] for p in pp)
            out[f'{"family" if depth==5 else "order"}/{width}D']=a
    return out


def run(ar_path,bac_path=None,quick=False):
    ar=load(ar_path,'ar53');bac=load(bac_path,'bac120') if bac_path else None;fingerprint_count=audit_fingerprints(ar.lineages+(bac.lineages if bac else ()))
    print(f'Loaded archaea {ar.genome_count}/{len(ar.lineages)} source lineages; bacteria {bac.genome_count if bac else 0}/{len(bac.lineages) if bac else 0}; fingerprint audit {fingerprint_count} prefixes',flush=True)
    ext=None
    if bac:
        rng=np.random.default_rng(110947);ids=rng.choice(len(bac.lineages),min(12000,len(bac.lineages)),replace=False);ext=sampled_inventory(tuple(bac.lineages[int(i)] for i in ids),bac.source_sha,5,110947,pair_cap=20 if quick else 100,ancestor_cap=40 if quick else 300,query_cap=10 if quick else 60)
    panels=[]
    for seed in SEEDS[:1] if quick else SEEDS:
        for depth in SPLITS:
            s=split_lineages(ar.lineages,depth,seed);fit,cal,held=[sampled_inventory(x,ar.source_sha,depth,seed+depth*701+j*19,pair_cap=20 if quick else 100,ancestor_cap=40 if quick else 300,query_cap=10 if quick else 60) for j,x in enumerate(s)]
            for width in WIDTHS:
                t=time.perf_counter();panels.append(panel(fit,cal,held,ext,width,seed));print(f'{seed} group depth {depth} {width}D {time.perf_counter()-t:.1f}s',flush=True)
    return dict(scope='Detached direct typed lineage-prefix rank geometry, no graph paths, no phylogenetic divergence, no authority/HKB/native use, no entity weights. Repeated folds overlap higher prefixes and external target panel, not independent samples.',ar53=ar.summary,bac120=bac.summary if bac else None,source_url='https://data.gtdb.ecogenomic.org/releases/release220/220.0/',audited_unique_fingerprints=fingerprint_count,external_inventory_sha256=ext.sha if ext else None,external_counts=ext.counts if ext else None,external_fingerprint={str(w):fingerprint_eval(ext,w) for w in WIDTHS} if ext else None,quick=quick,panels=panels,summary=summary(panels))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archaea',type=Path,required=True);p.add_argument('--bacteria',type=Path);p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO11_GTDB_RESULTS.json'));a=p.parse_args();d=run(a.archaea,a.bacteria,a.quick);a.output.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
