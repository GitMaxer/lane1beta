"""Initialization-only balanced alpha permutation, detached actual DendriticTree."""
import argparse,hashlib,inspect,itertools,json,statistics,sys
from pathlib import Path
import torch
from ziwago.core.dendrite import DendriticTree
NATIVE='2ef59005ca505b76a4092f927aa0299fb65716b833dfe2ff4eadfdfbae281523'
PANEL='c5b6357e5c1aefd2c0ab045e1479d40f98508397da75a77a91873493ae8a8249'
P71_CODE='25f53596d8faf3c265f582aa02bbd7c781ca19f4c63fdead44b1aad0fd6adabe'
# Fixed before any source evaluation: six affine rank schedules at two fixed phase offsets.
# Global rotations alone map to different somatic row groups but are not independent designs.
MAPS=tuple(tuple((a*k+b)%7 for k in range(7)) for a in range(1,7) for b in (0,3))
TIMES=(4,32);SEM=('role','reverse','attribute')
CONTROLS=('stock_native','typed_native','deranged_native','typed_cyclic','typed_shift','deranged_selected','stock_selected')
def need(ok,msg):
    if not ok: raise ValueError(msg)
def fsha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def balanced(alpha,perm):
    n,k=alpha.shape;need(k==7 and sorted(perm)==list(range(k)),'exact rank permutation')
    ranks=torch.sort(alpha,dim=-1,descending=True).values
    index=(torch.arange(n)[:,None]+torch.tensor(perm)[None,:])%k
    out=torch.empty_like(alpha);out.scatter_(1,index,ranks)
    need(torch.equal(torch.sort(out,dim=-1,descending=True).values,ranks),'exact positive row multiset')
    counts=torch.nn.functional.one_hot(index,num_classes=k).sum(dim=0)
    need(int(counts.max()-counts.min())<=1,'balanced rank count by branch')
    need(bool((out>0).all()),'positive alpha unchanged')
    return out,counts
def partition(rows,pairs):
    fam=sorted({tuple(sorted(x['pair']))for x in rows});need(len(fam)==2,'two fixed source groups')
    groups={}
    for i,f in enumerate(fam):
        ids=[j for j,r in enumerate(rows)if tuple(sorted(r['pair']))==f]
        ix={j:k for k,j in enumerate(ids)}
        pp={k:[(ix[a],ix[b])for a,b in v if a in ix and b in ix]for k,v in pairs.items()}
        need(len(ids)==16 and all(len(v)==8 for v in pp.values()),'fixed family split')
        groups['FIT'if i==0 else'HELD']=dict(family=list(f),ids=ids,pairs=pp)
    return groups
def metrics(z,out,pairs):
    return {f:z.pair_stats(out,p,False)for f,p in pairs.items()}
def run(z,rows,x,pairs,seed,layout,perm=None,gain=1.):
    tree=DendriticTree(z.N,z.D,n_branch=z.K,seed=seed);counts=z.masked(tree,layout)
    original=tree.alpha.clone()
    index_counts=None
    if perm is not None:tree.alpha,index_counts=balanced(original,perm)
    sums0=original.double().sum(0);sums=tree.alpha.double().sum(0)
    # Multiset sorting before reduction gives an order-independent exact conservation check.
    need(torch.equal(torch.sort(original,dim=-1).values,torch.sort(tree.alpha,dim=-1).values),'row values, norms and total exact up to reduction order')
    anchors=[z.sha(t)for t in (tree.w_syn,tree.alpha,tree.w_branch_cascade,tree.w_apical_gate)]
    grid=dict(alpha_sha=anchors[1],row_multiset_sha=z.sha(torch.sort(tree.alpha,dim=-1).values),
        original_column_dose=sums0.tolist(),column_dose=sums.tolist(),column_max_relative_delta=float(((sums-sums0).abs()/sums0).max()),
        total_dose=float(torch.sort(original.flatten()).values.double().sum()),rank_counts=None if index_counts is None else index_counts.tolist(),
        fan_in=counts,mask_sha=z.sha(tree.mask),W_sha=anchors[0])
    x=x*gain;ap=torch.stack([z.apical(r,'neutral')for r in rows]);s=torch.zeros(len(rows),z.N)
    tree.strict_event_integrity=True;tree.reset_state(len(rows));snaps={}
    for tick in range(1,33):
        rc=[];out=tree.step(x,s,apical_potential=ap,dt=1.,plateau_receipt=rc)
        need(len(rc)==1 and torch.equal(rc[0],tree._last_on.bool()),'native plateau receipt')
        if tick in TIMES:
            linear=(tree._last_branch_act*tree.alpha.unsqueeze(0)).sum(-1)
            need(torch.equal((8.*torch.tanh(.18*linear+.025*linear.square())).clamp(0,8),out),'exact native soma formula')
            snaps[str(tick)]=dict(metrics=metrics(z,out,pairs),linear=metrics(z,linear,pairs),mean_soma=float(out.mean()),
                saturation=float((out>=7.99).float().mean()),plateau=float(tree._last_on.mean()),
                upstream=[z.sha(t)for t in (tree.branch_v,tree.plateau,tree._last_branch_act,tree._last_on)],soma_sha=z.sha(out))
    need(anchors==[z.sha(t)for t in (tree.w_syn,tree.alpha,tree.w_branch_cascade,tree.w_apical_gate)],'no parameter mutation')
    return dict(layout=layout,rank_map=None if perm is None else list(perm),gain=gain,input_sha=z.sha(x),apical_sha=z.sha(ap),init=grid,snaps=snaps)
def dist(s,f):return s['metrics'][f]['mean_relative_distance']
def gap(s,f):return dist(s,f)-dist(s,'context')
def fit_score(r):
    # Maximin nuisance-adjusted semantic separation; no target or language outcomes.
    gs=[gap(s,f) for s in r['snaps'].values() for f in SEM]
    return (min(gs),statistics.mean(gs))
def choose(rows):
    need(all(r['family']=='FIT'for r in rows),'FIT-only selection input')
    need(len(rows)==len(MAPS) and [tuple(r['rank_map'])for r in rows]==list(MAPS),'fixed map bank')
    return max(rows,key=lambda r:fit_score(r)) # deterministic first-on-tie
def gate(candidate,controls):
    fails=[]
    for tick,s in candidate['snaps'].items():
        own=controls['typed_native']['snaps'][tick]
        for f in SEM:
            if gap(s,f)<=max(gap(q['snaps'][tick],f) for q in controls.values()):fails.append((tick,f,'not stronger than all controls'))
            if dist(s,f)<dist(own,f):fails.append((tick,f,'semantic below typed-native'))
        if dist(s,'context')>dist(own,'context'):fails.append((tick,'context','nuisance increased'))
        if s['saturation']>own['saturation'] or s['plateau']>own['plateau']:fails.append((tick,'state','saturation or plateau increased'))
    return fails
def experiment(p71):
    need(fsha(inspect.getsourcefile(DendriticTree))==NATIVE,'pinned native source')
    need(fsha(p71/'SOURCE_PANEL.json')==PANEL and fsha(p71/'zoning.py')==P71_CODE,'pinned P71 input source')
    sys.path.insert(0,str(p71));import zoning as z
    rows=json.loads((p71/'SOURCE_PANEL.json').read_text())['rows'];groups=partition(rows,z.pairsets(rows));need(set(groups)=={'FIT','HELD'},'fixed split')
    base=torch.stack([z.decode(q['base'])for q in rows]);records=[];calls=0;scopechecks=0
    for seed in z.SEEDS:
        c=torch.bincount(DendriticTree(z.N,z.D,n_branch=z.K,seed=seed).mask,minlength=z.K).tolist()
        xx=torch.stack([z.typed_input(r,x,c)for r,x in zip(rows,base)])
        ids=groups['FIT']['ids']; rr=[rows[i]for i in ids];pairs=groups['FIT']['pairs'];x=xx[ids]
        fit=[]
        for m in MAPS:
            res=run(z,rr,x,pairs,seed,'typed',m);calls+=32;fit.append(dict(family='FIT',**res))
        best=choose(fit);perm=tuple(best['rank_map']);shift=tuple((p+1)%7 for p in perm)
        need(shift!=perm,'matched cyclic shift of selected columns')
        configs={'stock_native':('stock_typed',None),'typed_native':('typed',None),'deranged_native':('deranged',None),
            'typed_cyclic':('typed',MAPS[0]),'typed_shift':('typed',shift),'deranged_selected':('deranged',perm),
            'stock_selected':('stock_typed',perm),'candidate':('typed',perm)}
        evaluation={}
        for family in ('FIT','HELD'):
            ids=groups[family]['ids'];rr=[rows[i]for i in ids];pairs=groups[family]['pairs'];x=xx[ids]
            evaluation[family]={}
            for gain in ((1.,)if family=='FIT'else(1.,4.)):
                out={}
                for name,(layout,m)in configs.items():
                    out[name]=run(z,rr,x,pairs,seed,layout,m,gain=gain);calls+=32
                refs={'typed':'typed_native','stock_typed':'stock_native','deranged':'deranged_native'}
                for name,r in out.items():
                    ref=out[refs[r['layout']]]
                    need(r['init']['mask_sha']==ref['init']['mask_sha']and r['init']['W_sha']==ref['init']['W_sha']and r['init']['row_multiset_sha']==ref['init']['row_multiset_sha'],'matched physical and original row data')
                    for t,s in r['snaps'].items():
                        need(s['upstream']==ref['snaps'][t]['upstream'],'same upstream branch voltage, plateau and actual drive')
                        scopechecks+=1
                need(sorted(out['candidate']['init']['column_dose'])==sorted(out['typed_shift']['init']['column_dose']),'same column dose multiset under cyclic shift')
                if family=='FIT':
                    need(out['candidate']['snaps']==best['snaps'],'exact selected FIT replay')
                failures=gate(out['candidate'],{k:v for k,v in out.items()if k!='candidate'})
                evaluation[family][str(gain)]=dict(arms=out,failures=failures,pass_gate=not failures)
        records.append(dict(seed=seed,selected_map=list(perm),fit_scores=[dict(rank_map=r['rank_map'],score=list(fit_score(r)))for r in fit],evaluation=evaluation))
    return dict(scope='Detached actual DendriticTree at initialization; actual source vectors with reconstructed factor lanes, not CorticalColumn x_ff or learned language',
        maps=[list(p)for p in MAPS],groups={k:{'family':v['family'],'indices':v['ids'],'pair_counts':{f:len(q)for f,q in v['pairs'].items()}}for k,v in groups.items()},
        calls=calls,component_source_steps=calls*16,scope_checks=scopechecks,records=records,
        pass_counts={k:sum(r['evaluation'][k]['1.0']['pass_gate']for r in records)for k in groups})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--p71',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    a.out.write_text(json.dumps(experiment(a.p71),indent=2,allow_nan=False)+'\n')
