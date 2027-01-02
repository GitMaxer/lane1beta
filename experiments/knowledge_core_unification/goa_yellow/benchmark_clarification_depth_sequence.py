"""Actual HKB same-call verified menu depth reuse vs exact cold escalation."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
try:
    from .clarification_depth_sequence import DepthOffer,clarify_depth_sequence
    from .navigation_clarification import clarify_navigation,ClarificationBudget
    from .test_navigation_clarification import fixture,oracle,verify_tree
    from .benchmark_proofs_hkb import load_core
    from .hkb_direct import bind_hkb_read
except ImportError:
    from clarification_depth_sequence import DepthOffer,clarify_depth_sequence
    from experiments.knowledge_core_unification.goa_yellow.navigation_clarification import clarify_navigation,ClarificationBudget
    from experiments.knowledge_core_unification.goa_yellow.test_navigation_clarification import fixture,oracle,verify_tree
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read

CAPS=(8192,16384,24576,32768,49152,65536,131072)
FAMILIES=('random','balanced','same','source_conflict','multivalue','mixed','many_roles','trap')
POLICIES=('single_exact','single_greedy','cold_two','cold_three','reuse_two','reuse_three')

def offers(cap,p):
    if p.endswith('two'):return (DepthOffer(1,'greedy',cap//3),DepthOffer(3,'bounded_exact',cap))
    if p.endswith('three'):return (DepthOffer(1,'greedy',cap//4),DepthOffer(2,'bounded_exact',cap//3),DepthOffer(3,'bounded_exact',cap))
    return (DepthOffer(3,'bounded_exact' if p=='single_exact' else 'greedy',cap),)

def evaluate(b,c,cap,p):
    w,i,n,menu,count,truth=c;work=navw=menuw=searchw=replayw=identityw=0;good=[];maxdepth=0;reuse_nav=reuse_menu=0;trees=[]
    def checked(depth,method,tree,worst):
        assert verify_tree(w,menu,tree)==worst and len(tree.candidates)==count
        if method in ('bounded_exact','exact'):assert worst==truth[depth]
        else:assert worst>=truth[depth]
        good.append(worst);trees.append((depth,method,tree));return depth
    o=offers(cap,p)
    if p.startswith('reuse'):
        r=clarify_depth_sequence(b,w,i,n,menu=menu,offers=o,total_work_units=cap);work=r.work_units
        assert not r.identity_verified and not r.execution_permitted and not r.write_permitted
        for x in r.stages:
            navw+=x.navigation_work;menuw+=x.menu_work;searchw+=x.search_work;replayw+=x.independent_replay_work;identityw+=x.identity_work;reuse_nav+=x.reused_navigation;reuse_menu+=x.reused_menu
            if x.qualified:maxdepth=max(maxdepth,checked(x.depth,x.method,x.tree,x.conditional_worst_remaining))
            else:assert x.tree is None
    else:
        for x in o:
            grant=min(x.budget,cap-work);r=clarify_navigation(b,w,i,n,menu=menu,total_work_units=grant,method=x.method,limits=ClarificationBudget(max_depth=x.depth));work+=r.work_units;navw+=r.navigation.work_units;menuw+=r.menu_work;searchw+=r.search_work;replayw+=r.independent_replay_work
            # Existing public clarification includes final-pin overhead in
            # tree_work; reconcile exact actual logical ledger separately.
            identityw=work-navw-menuw-searchw-replayw
            assert not r.identity_verified and not r.execution_permitted and not r.write_permitted
            if r.final_current_pin_verified:
                assert r.tree_independently_verified;maxdepth=max(maxdepth,checked(x.depth,x.method,r.tree,r.conditional_worst_remaining))
            else:assert r.tree is None
            if r.status=='refused':break
    assert work<=cap and navw+menuw+searchw+replayw+identityw==work
    worst=min(good) if good else count
    return {'qualified':int(bool(good)),'max_depth':int(maxdepth==3),'qualified_stages':len(good),'worst_remaining':worst,'reduction':count-worst,'optimal_final_gap':worst-truth[3],'work':work,'navigation_work':navw,'menu_work':menuw,'search_work':searchw,'replay_work':replayw,'identity_work':identityw,'reuse_navigation':reuse_nav,'reuse_menu':reuse_menu,'unsafe':0,'_trees':trees}

def panel(b,h,seeds,sizes,families):
    rows=[];parity=Counter()
    for seed in seeds:
        for f in families:
            for n in ( (8,16) if f=='trap' else sizes):
                w,i,nav,menu=fixture(h,seed*109+n,n,f);subs=tuple(sorted(x.subject for x in nav.candidates if x.subject.startswith('s')));assert len(subs)==n
                # Independent set recursion may use any order; exact objective
                # minimax unaffected by ranked output order.
                truth={d:oracle(w,menu,subs,d) for d in (1,2,3)};c=w,i,nav,menu,n,truth;version=w.version
                for cap in CAPS:
                    arms={p:evaluate(b,c,cap,p) for p in POLICIES}
                    for p in ('two','three'):
                        a={x[:2]:x[2] for x in arms['cold_'+p]['_trees']};z={x[:2]:x[2] for x in arms['reuse_'+p]['_trees']}
                        for k in a.keys()&z.keys():assert a[k]==z[k];parity[p+'_tree_parity']+=1
                    for x in arms.values():x.pop('_trees')
                    assert w.version==version;rows.append((seed,f,n,cap,arms))
    def summary(rr):return {p:{k:sum(r[4][p][k] for r in rr) for k in ('qualified','max_depth','qualified_stages','worst_remaining','reduction','optimal_final_gap','work','navigation_work','menu_work','search_work','replay_work','identity_work','reuse_navigation','reuse_menu','unsafe')}|{'queries':len(rr)} for p in POLICIES}
    regress={}
    for p in ('two','three'):
        g={}
        for seed,f,n,cap,arms in rows:
            for k in ('owner:'+str(seed),'family:'+f,'n:'+str(n),'cap:'+str(cap)):
                z=g.setdefault(k,[0]*6)
                for j,metric in enumerate(('qualified','max_depth','reduction')):z[j*2]+=arms['cold_'+p][metric];z[j*2+1]+=arms['reuse_'+p][metric]
        regress[p]={k:v for k,v in g.items() if any(v[j+1]<v[j] for j in (0,2,4))}
    return {'summary':summary(rows),'tree_parity':dict(parity),'subgroup_regressions':regress,'by_cap':{str(c):summary([r for r in rows if r[3]==c]) for c in CAPS},'by_family':{f:summary([r for r in rows if r[1]==f]) for f in families},'seeds':tuple(seeds),'sizes':sizes}

def run(h):
    b=bind_hkb_read(h.read);a=panel(b,h,range(354101,354104),(6,10),FAMILIES);c=panel(b,h,range(355201,355204),(8,12),(*FAMILIES,'different_head'))
    return {'source_sha256':sha256(Path(__file__).with_name('clarification_depth_sequence.py').read_bytes()).hexdigest(),'primary':a,'confirmation':c,'scope':'actual pinned HKB same-call verified immutable question menu preparation reuse; every qualified depth independently re-reads current slots and full tree; no identity or user answer'}
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args();d=run(load_core(a.hkb_core));out=json.dumps(d,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(out+'\n')
    print(out)
