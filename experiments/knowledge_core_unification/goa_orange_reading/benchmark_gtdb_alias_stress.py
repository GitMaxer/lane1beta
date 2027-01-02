"""R17 addendum: deliberately invalid mixed-rank alias stress, no authority."""
import argparse,collections,hashlib,itertools,json,statistics,time
from pathlib import Path
import numpy as np
from .benchmark_gtdb_navigation import load,split_lineages,SEEDS,DEPTHS,load_policy
from .gtdb_navigation import METHODS,ObservedPrefixInventory,encode_array,perturb,navigation_scores

ALIAS_POLICY_SHA='0a118f0addf605cb87d0c8e50787320d27d340b7edda949a7c37c90795fe595f'
REGIMES=('noise:0.0','noise:0.25','noise:0.5','swap_roles')

def load_alias_policy():
    p=Path(__file__).with_name('R17_ALIAS_STRESS_PROTOCOL.json')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=ALIAS_POLICY_SHA:raise ValueError('alias policy changed')
    return json.loads(p.read_bytes())

def alias_pairs(lineages,seed,group_depth):
    by_name=collections.defaultdict(set)
    for x in lineages:
        for i in range(1,len(x)+1):by_name[x[i-1][3:]].add(x[:i])
    groups=collections.defaultdict(list)
    for name,prefixes in sorted(by_name.items()):
        for a,b in itertools.combinations(sorted(prefixes,key=lambda p:(len(p),p)),2):
            if len(a)==len(b):continue
            groups['same_chain'if a==b[:len(a)]else'different_chain'].append((a,b))
    rng=np.random.default_rng(seed+group_depth*709+17017);sample=[]
    for group in ('same_chain','different_chain'):
        pairs=groups[group];ids=rng.choice(len(pairs),min(64,len(pairs)),replace=False)if pairs else []
        sample.extend((group,*pairs[int(i)])for i in ids)
    return dict((k,len(v))for k,v in groups.items()),sample

def evaluate(lineages,archive_sha,seed,group_depth,query_seed=None):
    query_seed=seed if query_seed is None else query_seed
    counts,pairs=alias_pairs(lineages,query_seed,group_depth)
    rows={};keys=[];invs={};authority=0
    for group,a,b in pairs:
        for direction,target,wrong in (('shorter_target',a,b),('longer_target',b,a)):
            d=len(target)
            if d not in invs:invs[d]=ObservedPrefixInventory(lineages,d,archive_sha)
            inv=invs[d];pin=inv.issue(target);assert inv.qualify(pin,inv.position(target))
            try:inv.issue(wrong)
            except ValueError:authority+=1
            else:raise AssertionError('wrong-depth source was accepted')
            keys.append((group,direction,target,wrong))
    for method in METHODS:
        st=time.process_time_ns();prefixes=sorted({p for _,_,x,y in keys for p in (x,y)});codes={p:encode_array(p,method,seed)for p in prefixes};prep=(time.process_time_ns()-st)/1e6
        margins=collections.defaultdict(list);cpu=0.
        for group,direction,target,wrong in keys:
            c=np.stack([codes[target],codes[wrong]])
            for regime in REGIMES:
                q=perturb(codes[target],target,len(target),'prefix',query_seed,regime)[None,:]
                st=time.process_time_ns();z=navigation_scores(method,len(target),c,q);cpu+=(time.process_time_ns()-st)/1e6
                margins[(group,direction,regime)].append(float(z[0,0]-z[1,0]))
        stats={}
        for (g,d,r),v in margins.items():
            a=np.asarray(v);stats[f'{g}/{d}/{r}']=dict(count=len(v),target_win=int(np.sum(a>1e-6)),tie=int(np.sum(np.abs(a)<=1e-6)),wrong_depth_win=int(np.sum(a< -1e-6)),median_margin=statistics.median(v))
        rows[method]=dict(source_code_bytes=len(prefixes)*256,source_encode_cpu_ms=prep,score_cpu_ms=cpu,stats=stats)
    return dict(seed=seed,group_depth=group_depth,query_seed=query_seed,available_pairs_by_class=counts,sampled_pairs=len(pairs),directed_tests=len(keys),wrong_depth_authority_refusals=authority,source_examples=[dict(group=g,shorter=a,longer=b)for g,a,b in pairs[:5]],methods=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--archaea',type=Path,required=True);p.add_argument('--bacteria',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    base=load_policy();policy=load_alias_policy();ar=load(a.archaea,'ar53');bac=load(a.bacteria,'bac120');rng=np.random.default_rng(110947);ids=rng.choice(len(bac.lineages),12000,replace=False);external=tuple(sorted(bac.lineages[int(i)]for i in ids))
    result=dict(policy_sha=ALIAS_POLICY_SHA,policy=policy,source_pin=[ar.source_sha,bac.source_sha],panels=[],external_by_seed={})
    for seed in SEEDS:
        for gd in DEPTHS:
            _,_,held=split_lineages(ar.lineages,gd,seed);result['panels'].append(evaluate(held,ar.source_sha,seed,gd))
        result['external_by_seed'][str(seed)]=evaluate(external,bac.source_sha,seed,5,query_seed=110947)
        a.output.write_text(json.dumps(result,indent=2)+'\n')
        print('alias stress complete',seed,flush=True)

if __name__=='__main__':main()
