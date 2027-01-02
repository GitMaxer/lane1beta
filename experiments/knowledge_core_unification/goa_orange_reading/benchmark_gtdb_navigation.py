"""R17 locked GTDB observed prefix C64 navigation benchmark."""
from __future__ import annotations
from dataclasses import dataclass,replace
import argparse,collections,gzip,hashlib,json,time
from pathlib import Path
import numpy as np
from .gtdb_navigation import (METHODS,checked_prefix,encode_array,score_dimensions,navigation_scores,
    perturb,ObservedPrefixInventory,audit_fingerprints,fingerprint56,retagged_alias)

POLICY_SHA='b0a3608f1e06075563044f8eb5d57b69282d0b0fa847b6883274efed9a75c806'
PINS={
'ar53':('c89ca02f3c824c7c143132857fcf791f3b5015e7c59c2303765d8e11f5f44876','8f824c59973a0655ab979f4496833be4aef28ee1fe55ab7bf311dc4180f726ce','d__Archaea'),
'bac120':('0e4318af347bf1afa31d323bdc82000b2a3823d6e67eac6a585465313207766d','03dd92ecf0d5ee24d79df2cb913439b99a69f7ffb5a7785947b4a6f8c4b07652','d__Bacteria')}
SEEDS=(110901,110907,110913);DEPTHS=(5,4)
REGIMES=('noise:0.0','noise:0.05','noise:0.1','noise:0.25','noise:0.5','swap_roles','phase_pi','phase_2pi')
CAL_REGIMES=('noise:0.1','noise:0.25')
MODES=('full','prefix')

def load_policy():
    p=Path(__file__).with_name('R17_GTDB_PROTOCOL.json')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=POLICY_SHA:raise ValueError('R17 policy modified after lock')
    return json.loads(p.read_bytes())

@dataclass(frozen=True)
class Corpus:
    source:str
    source_sha:str
    content_sha:str
    genome_count:int
    lineages:tuple
    @property
    def summary(self):return dict(source=self.source,source_sha256=self.source_sha,content_sha256=self.content_sha,genome_count=self.genome_count,unique_complete_lineages=len(self.lineages),rank_unique_counts=[len({a[:k]for a in self.lineages})for k in range(1,8)])

def load(path,source):
    pin,content_pin,domain=PINS[source]
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=pin:raise ValueError('GTDB archive digest changed')
    raw=hashlib.sha256();accessions=set();lineages=set()
    with gzip.open(path,'rb')as f:
        for line in f:
            raw.update(line);accession,t=line.decode('utf-8').rstrip('\n').split('\t');p=checked_prefix(t.split(';'))
            if len(p)!=7 or p[0]!=domain or not accession or accession in accessions:raise ValueError('invalid/duplicate explicit source row')
            accessions.add(accession);lineages.add(p)
    if raw.hexdigest()!=content_pin:raise ValueError('decompressed source changed')
    return Corpus(source,pin,content_pin,len(accessions),tuple(sorted(lineages)))

def split_lineages(lineages,depth,seed):
    # GEO11 identical group split.
    groups=sorted({a[:depth]for a in lineages});rng=np.random.default_rng(seed+depth*509);order=rng.permutation(len(groups));n=len(groups)
    sets=[{groups[j]for j in v}for v in(order[:n//2],order[n//2:3*n//4],order[3*n//4:])]
    splits=[tuple(a for a in lineages if a[:depth]in s)for s in sets]
    assert not any(set(a)&set(b)or{p[:depth]for p in a}&{p[:depth]for p in b}for i,a in enumerate(splits)for b in splits[:i])
    return splits

def aliases(lineages):
    by_name=collections.defaultdict(set)
    for x in lineages:
        for k in range(1,8):by_name[x[k-1][3:]].add(x[:k])
    cross=[];same=[]
    for name,p in by_name.items():
        counts=collections.Counter(map(len,p))
        if len(counts)>1:cross.append((name,len(p),sorted(counts)))
        if max(counts.values())>1:same.append((name,len(p),sorted(counts)))
    return dict(cross_rank_name_groups=len(cross),same_depth_distinct_prefix_name_groups=len(same),cross_examples=sorted(cross)[:10],same_depth_examples=sorted(same)[:10])

def query_inventory(lineages,rank,group_depth,seed,partition):
    rng=np.random.default_rng(seed+group_depth*701+partition*19+rank*1009+17000)
    ids=rng.choice(len(lineages),min(60,len(lineages)),replace=False)
    return tuple(lineages[int(i)]for i in ids)

def exact_oracle(inv,queries,pins):
    before=time.process_time_ns();exact=0;bad=0
    for i,(q,pin) in enumerate(zip(queries,pins)):
        expected=np.frombuffer(pin.fingerprint,dtype='<u8')
        matches=np.flatnonzero(np.all(inv.fingerprints==expected,axis=1))
        if len(matches)!=1 or not inv.qualify(pin,int(matches[0])):raise AssertionError('audited exact source oracle mismatch')
        exact+=1
    return dict(count=exact,exact=exact,qualified=exact,false_accepted=bad,score_cpu_ms=(time.process_time_ns()-before)/1e6,identity_candidate_bytes=inv.fingerprints.nbytes*len(queries))

def alias_guard(inv,queries,pins):
    z=dict(unobserved_aliases=0,unobserved_refusals=0,forged_refusals=0,known_aliases=0,known_alias_wrong_candidate_refused=0,degenerate=0,wrong_observed_pin_refused=0,malformed_rank_refused=0,foreign_inventory_refused=0)
    for q,pin in zip(queries,pins):
        expected=q[:inv.depth];pos=inv.position(expected);alias=retagged_alias(expected)
        if alias==expected:z['degenerate']+=1
        else:
            try:alias_pin=inv.issue(alias)
            except ValueError:
                z['unobserved_aliases']+=1;z['unobserved_refusals']+=1
                try:inv.qualify(replace(pin,prefix=alias,fingerprint=fingerprint56(alias)),pos)
                except ValueError:z['forged_refusals']+=1
                else:raise AssertionError('forged alias source pin accepted')
            else:
                z['known_aliases']+=1;assert not inv.qualify(alias_pin,pos);z['known_alias_wrong_candidate_refused']+=1
        if len(inv.prefixes)>1:
            other=(pos+1)%len(inv.prefixes);wrong=inv.issue(inv.prefixes[other]);assert not inv.qualify(wrong,pos);z['wrong_observed_pin_refused']+=1
        malformed=list(expected);malformed[0],malformed[-1]=malformed[-1],malformed[0]
        try:inv.issue(tuple(malformed))
        except ValueError:z['malformed_rank_refused']+=1
        else:raise AssertionError('typed rank collision accepted')
    other=ObservedPrefixInventory(inv.prefixes,inv.depth,inv.archive_sha);pin=other.issue(queries[0][:inv.depth])
    try:inv.qualify(pin,inv.position(queries[0][:inv.depth]))
    except ValueError:z['foreign_inventory_refused']+=1
    else:raise AssertionError('foreign inventory pin accepted')
    return z

def stats(scores,targets,inv,pins):
    n,q=scores.shape;actual=np.asarray([scores[t,i]for i,t in enumerate(targets)],dtype=np.float32)
    ranks=np.count_nonzero(scores>=actual[None,:],axis=0)
    # Stable candidate ordering is literal prefix order. Ties are conservative
    # in rank metrics; actual stable top5 qualification reported separately.
    t=time.process_time_ns();order=np.argsort(-scores,axis=0,kind='stable')[:min(5,n)];rank_cpu=(time.process_time_ns()-t)/1e6
    accepted=0;rejected=0;bad=0;top1qualified=0
    t=time.process_time_ns()
    for j,pin in enumerate(pins):
        for k,i in enumerate(order[:,j]):
            ok=inv.qualify(pin,int(i))
            if ok:
                accepted+=1;top1qualified+=int(k==0)
                if int(i)!=targets[j]:bad+=1
            else:rejected+=1
    qual=(time.process_time_ns()-t)/1e6
    if bad:raise AssertionError('false source accepted')
    return dict(count=q,top1=int(np.sum(ranks==1)),top5=int(np.sum(ranks<=5)),mrr=float(np.mean(1/ranks)),top1_qualified=top1qualified,top5_qualified=accepted,abstained=q-accepted,wrong_candidates_rejected=rejected,false_accepted=bad,tie_or_wrong=int(np.sum(ranks>1)),rank_cpu_ms=rank_cpu,qualification_cpu_ms=qual)

def evaluate(lineages,archive_sha,group_depth,seed,partition,regimes,query_seed=None):
    query_seed=seed if query_seed is None else query_seed
    depths=[]
    for depth in range(2,8):
        inv=ObservedPrefixInventory(lineages,depth,archive_sha)
        queries=query_inventory(lineages,depth,group_depth,query_seed,partition)
        pins=tuple(inv.issue(q[:depth])for q in queries);targets=np.array([inv.position(p.prefix)for p in pins]);oracle=exact_oracle(inv,queries,pins);guard=alias_guard(inv,queries,pins)
        query_hash=hashlib.sha256(b'\n'.join(';'.join(x).encode()for x in queries)).hexdigest()
        rows={}
        for method in METHODS:
            st=time.process_time_ns();c=np.stack([encode_array(p,method,seed)for p in inv.prefixes]);prep=(time.process_time_ns()-st)/1e6
            assert c.dtype==np.float32 and c.shape==(len(inv.prefixes),64)
            collision=len(c)-len(set(map(bytes,c)))
            m=dict(method=method,candidate_bytes=c.nbytes,authority_bytes=inv.fingerprints.nbytes,global_metadata_reserved_bytes=64,source_encode_cpu_ms=prep,exact_code_duplicate_rows=collision,score_dimensions=score_dimensions(method,depth),modes={})
            for mode in MODES:
                st=time.process_time_ns();raw=np.stack([encode_array(q if mode=='full'else q[:depth],method,seed)for q in queries]);encode_ms=(time.process_time_ns()-st)/1e6
                arm=dict(query_encode_cpu_ms=encode_ms,regimes={})
                for regime in regimes:
                    st=time.process_time_ns();q=np.stack([perturb(v,lineage,depth,mode,query_seed,regime)for v,lineage in zip(raw,queries)]);perturb_ms=(time.process_time_ns()-st)/1e6
                    st=time.process_time_ns();scores=navigation_scores(method,depth,c,q);cpu=(time.process_time_ns()-st)/1e6
                    z=stats(scores,targets,inv,pins);z.update(score_cpu_ms=cpu,perturb_cpu_ms=perturb_ms,logical_score_coordinate_bytes=len(c)*len(q)*score_dimensions(method,depth)*4,
                              relative_geometry_delta_max=float(np.max(np.linalg.norm(q-raw,axis=1)/np.linalg.norm(raw,axis=1))),query_count=len(q))
                    arm['regimes'][regime]=z
                m['modes'][mode]=arm
            rows[method]=m
        depths.append(dict(depth=depth,candidates=len(inv.prefixes),queries=len(queries),inventory_sha=inv.inventory_sha,query_sha=query_hash,exact_source_oracle=oracle,alias_guards=guard,methods=rows))
    return dict(depths=depths,lineage_count=len(lineages),group_count=len({p[:group_depth]for p in lineages}),group_depth=group_depth,seed=seed,query_seed=query_seed,partition=partition)

def aggregate(panel,method,regimes,modes=MODES):
    zs=[d['methods'][method]['modes'][mode]['regimes'][r]for d in panel['depths']for mode in modes for r in regimes]
    n=sum(z['count']for z in zs)
    return dict(count=n,top1=sum(z['top1']for z in zs),top5=sum(z['top5']for z in zs),top5_qualified=sum(z['top5_qualified']for z in zs),false_accepted=sum(z['false_accepted']for z in zs),mrr=sum(z['mrr']*z['count']for z in zs)/n,score_cpu_ms=sum(z['score_cpu_ms']for z in zs),logical_score_coordinate_bytes=sum(z['logical_score_coordinate_bytes']for z in zs))

def select(cal):
    agg={m:aggregate(cal,m,CAL_REGIMES)for m in METHODS}
    control=max(METHODS[:3],key=lambda m:(agg[m]['top1'],-METHODS.index(m)))
    fpe=max(METHODS[3:],key=lambda m:(agg[m]['top1'],-METHODS.index(m)))
    a,b=agg[fpe],agg[control];guard=a['top1']/a['count']>b['top1']/b['count']+.02 and a['top5']/a['count']>=b['top5']/b['count']
    return dict(control=control,fpe=fpe,cal=agg,guarded_candidate=fpe if guard else control,cal_fpe_passed=guard)

def main():
    p=argparse.ArgumentParser();p.add_argument('--archaea',type=Path,required=True);p.add_argument('--bacteria',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    policy=load_policy();ar=load(a.archaea,'ar53');bac=load(a.bacteria,'bac120');audit=audit_fingerprints(ar.lineages+bac.lineages)
    rng=np.random.default_rng(110947);ids=rng.choice(len(bac.lineages),12000,replace=False);external=tuple(sorted(bac.lineages[int(i)]for i in ids))
    result=dict(policy_sha=POLICY_SHA,source_url='https://data.gtdb.ecogenomic.org/releases/release220/220.0/',policy=policy,ar53=ar.summary,bac120=bac.summary,audited_prefix_fingerprints=audit,source_aliases=dict(archaea=aliases(ar.lineages),bacteria=aliases(bac.lineages)),panels=[],external_by_seed={})
    for seed in SEEDS:
        for gd in DEPTHS:
            fit,cal,held=split_lineages(ar.lineages,gd,seed)
            cp=evaluate(cal,ar.source_sha,gd,seed,1,CAL_REGIMES);selection=select(cp)
            hp=evaluate(held,ar.source_sha,gd,seed,2,REGIMES)
            result['panels'].append(dict(seed=seed,group_depth=gd,fit_count=len(fit),fit_groups=len({p[:gd]for p in fit}),cal=cp,selection=selection,held=hp))
            print('HELD complete',seed,gd,selection['control'],selection['fpe'],flush=True)
            a.output.write_text(json.dumps(result,indent=2)+'\n')
        # Encoding seed stays frozen from each fold, external query inventory
        # and perturbation use fixed external partition seed as declared.
        # evaluate seed=seed currently also drives query inventory; override
        # external inventory/perturbation seed separately in evaluate below.
        result['external_by_seed'][str(seed)]=evaluate(external,bac.source_sha,5,seed,3,REGIMES,query_seed=110947)
        print('EXTERNAL complete',seed,flush=True);a.output.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
