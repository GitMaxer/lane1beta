"""Read-only independent arithmetic/source audit of frozen VOI archives.

No imports of router benchmark/author learner, no new model/world generation,
no provider reveal. Only actual frozen metadata and source pin checks. Optional
standalone shadow module executed on bounded aggregate features only.
"""
import argparse,ast,gzip,json,random,importlib.util,sys
from collections import Counter,defaultdict
from hashlib import sha256,sha1
from fractions import Fraction as F
from pathlib import Path
try:
    from .group_event_risk_certificate import upper_cp
except ImportError:
    from group_event_risk_certificate import upper_cp

if not __debug__:raise RuntimeError('independent audit requires assertions enabled')

PIN='8cfbb195f8884e46a73074b7478d3adc4c03ca13'
PINS={
 'U16_FROZEN_SWITCH_POLICY.json':'13381e3ff69c98353e409d468889f6c9bee0a25f13d75edd098275b9f513703b',
 'U16_TIGHT_REACH_VOI_RESULTS.json.gz':'6b0274504d104ea0b4eae497cdc0453e7ab93abb947fa3aeb3318f3880cc1eb2',
 'U16_SWITCH_COHORT_RESULTS.json.gz':'686aeef4ee7a5128c8ffb43c39a0f91b3920913ee7a96230e9305fdd0fa13cda',
 'benchmark_u16_tight_reach_voi.py':'ec4ed2f7f22e59a06cccf8fb6f9ef45de96d7f9c1b614072c6168069f99e1524',
 'benchmark_u16_switch_cohort.py':'2b7e836633ae27de7eef0e5b94e3348fa489f0e7b1df5dcfa598d9c33df42105',
 'U16_SWITCH_COHORT_PROTOCOL.md':'63075581ec87c430f732969e2388ea7a4e26b5394d94de73a48572440b3fc297',
 'U16_TIGHT_REACH_VOI_PROTOCOL.md':'a152e851512b262965179ef0eda17164452b6fd250962a089b8804c58e90dbd2',
 'frozen_voi_shadow.py':'f99c7a3f032aa3362a0ecb70770ee7463e4deac53d37c4a5ec8c49a727bed8f9',
}
FAMILIES=('reciprocal','decoy','guarded_shared','mixed')
STATIC=('reach','completion','cheapest','pair','uniform','guarantee','terminal','upper_safe')
LEVEL=F(1,320)
CAP=2048
GRANT=3*CAP+16+1+512


def sha(b):return sha256(b).hexdigest()
def read_pinned(root,name):
    x=(root/name).read_bytes()
    if sha(x)!=PINS[name]:raise ValueError('archive/source pin mismatch '+name)
    return x
def lower_cp(n,k,level):return 1-upper_cp(n,n-k,level)
def key(f):
    return (f['guard'],f['reach'],f['guaranteed'],f['terminal'],f['guard_paths'],
            f['guard_total'],f['pair'],round(f['completion'],3),f['upper'])


def rebuild_table(fit):
    by=defaultdict(lambda:defaultdict(list))
    for r in fit:
        if r['eligible']:
            for a in r['actions']:by[key(a['features'])][r['seed']].append(a['gain'])
    valid={k:owners for k,owners in by.items() if len(owners)>=8}
    m=sum(2*k[-1] for k in valid);level=F(1,20*max(1,m))
    out=[]
    for k,owners in sorted(valid.items()):
        n=len(owners);lo=F(0);hi=F(0);tails=[]
        for j in range(1,k[-1]+1):
            all_=sum(all(g>=j for g in gs) for gs in owners.values())
            any_=sum(any(g>=j for g in gs) for gs in owners.values())
            a,b=lower_cp(n,all_,level),upper_cp(n,any_,level);lo+=a;hi+=b
            tails.append(dict(j=j,n=n,all_success=all_,any_success=any_,lower=float(a),upper=float(b)))
        out.append([list(k),dict(n=n,lower=float(max(F(k[2]),lo)),upper=float(min(F(k[-1]),hi)),
                                floor=k[2],reach_upper=k[-1],tails=tails,per_tail_level=str(level))])
    return out,m


def choose(features,name,seed=0,actions=None):
    if not features:return None
    if name=='uniform':return random.Random(seed+761).randrange(len(features))
    if name.startswith('oracle'):
        assert actions is not None
        return min(range(len(actions)),key=lambda i:(-actions[i]['gain'],actions[i]['post_work']+actions[i]['external'],i))
    def rank(i):
        f=features[i]
        if name=='reach':return -f['reach'],-f['completion'],i
        if name=='completion':return -f['completion'],f['guard'],-f['reach'],i
        if name=='cheapest':return f['cheapest'],i
        if name=='pair':return -f['pair'],-f['reach'],f['guard'],i
        if name=='guarantee':return -f['guaranteed'],-f['reach'],-f['completion'],i
        if name=='terminal':return -f['terminal'],-f['guard_paths'],-f['reach'],-f['completion'],i
        if name=='upper_safe':return (f['upper']==0,-f['guaranteed'],-f['reach'],-f['terminal'],-f['guard_paths'],i)
        raise ValueError(name)
    return min(range(len(features)),key=rank)


def frozen_policy(features,table):
    base=choose(features,'guarantee')
    if base is None:return base,base,False
    v=table.get(key(features[base]))
    if v is None:return base,base,False
    opts=[]
    for i,f in enumerate(features):
        a=table.get(key(f))
        if a is not None and a['lower']>v['upper']:
            opts.append((-(a['lower']-v['upper']),i))
    return (base,min(opts)[1],True) if opts else (base,base,False)


def result(r,i,name):
    if name=='oracle_free':fee=0
    elif name in ('guarantee','terminal'):fee=r['cheap_fee']+r['rich_fee']+1
    elif name=='upper_safe':fee=r['cheap_fee']+r['rich_fee']+r['bound_fee']+1
    elif name in ('oracle_paid','learn'):fee=sum(r[k] for k in ('cheap_fee','rich_fee','bound_fee','model_fee'))
    else:fee=r['cheap_fee']+1
    a=r['actions'][i] if i is not None else None
    work=r['base_work']+fee+(a['external']+a['post_work'] if a else 0)
    cap=r['base_work']+GRANT
    assert work<=cap
    return dict(quality=r['base_quality']+(a['gain'] if a else 0),gain=a['gain'] if a else 0,work=work,cap=cap,action=i)


def audit_panel(rows,table,cohort,shadow=None,policy_raw=None):
    n,base=(640,726101) if cohort else (192,736101)
    assert len(rows)==n
    counts=Counter();sums=Counter();sub=defaultdict(Counter);broad=defaultdict(list);ds=[]
    for i,r in enumerate(rows):
        seed=base+i*13
        assert r['seed']==seed and r['family']==random.Random(seed+259311).choice(FAMILIES)
        if not r['eligible']:
            assert set(r)=={'seed','family','eligible'}
            counts['refused']+=1;continue
        counts['eligible']+=1
        assert not r['bound_errors'] and type(r['base_quality']) is int and 0<=r['base_quality']<=3
        assert 0<=r['base_work']<=3*CAP
        fs=tuple(a['features'] for a in r['actions'])
        assert len(fs)<=3 and r['model_fee']==6+3*len(fs)
        fees=sum(r[k] for k in ('cheap_fee','rich_fee','bound_fee','model_fee'))
        assert 0<=fees<=512
        sums['screen_work']+=r['base_work']+fees
        assert all(type(f) is dict and f['role'] in ('a','b','mode') and
                   0<=f['guaranteed']<=f['upper']<=f['reach']<=3 and
                   f['upper']==(min(f['reach'],f['guard_paths']) if f['guard'] else f['reach'])
                   for f in fs)
        c,p,switch=frozen_policy(fs,table)
        assert (r['champion_action'],r['policy_action'],r['switched'])==(c,p,switch)
        if shadow is not None:
            z=shadow.suggest(fs,policy_raw)
            assert (z.baseline_index,z.suggested_index,z.switched,z.inference_work)==(c,p,switch,r['model_fee'])
            assert not any((z.authoritative_current_view,z.hkb_write_permitted,z.execution_permitted,z.production_admitted))
            counts['shadow_parity']+=1
        if switch:
            counts['switches']+=1
            assert c!=p and fs[c]['upper']<=1 and fs[p]['upper']<=1
        else:counts['non_switch']+=1
        selected={c,p} if cohort and switch else set(range(len(fs))) if not cohort else set()
        selected.discard(None)
        for j,a in enumerate(r['actions']):
            if j not in selected:
                assert set(a)=={'features'};continue
            expected={'features','gain','quality','external','post_work','unaffected','affected','new_slots_affected'}
            assert set(a)==expected and a['external']==17
            assert a['affected']+a['unaffected']==3 and a['new_slots_affected']>=0
            assert a['quality']==r['base_quality']+a['gain']<=3
            f=a['features'];assert f['guaranteed']<=a['gain']<=f['upper']<=f['reach']
            assert a['post_work']<=3*CAP and a['external']+a['post_work']+fees<=GRANT
            sums['reveal_work']+=a['external']+a['post_work'];counts['reveals']+=1
            sums['unaffected']+=a['unaffected'];sums['new_slots']+=a['new_slots_affected']
        if cohort and not switch:
            assert 'champion_result' not in r and 'policy_result' not in r;continue
        old,new=result(r,c,'guarantee'),result(r,p,'learn')
        assert old==r['champion_result'] and new==r['policy_result']
        d=new['quality']-old['quality']
        if switch:
            ds.append(d);sub[r['family']]['switches']+=1;sub[r['family']]['wins']+=int(d>0);sub[r['family']]['losses']+=int(d<0);sub[r['family']]['gain']+=d
        sums['baseline_quality']+=old['quality'];sums['policy_quality']+=new['quality']
        sums['baseline_work']+=old['work'];sums['policy_work']+=new['work']
        if d==0:sums['matched_old']+=old['work'];sums['matched_new']+=new['work']
        if not cohort:
            for name in (*STATIC,'oracle_free','oracle_paid','learn'):
                a=p if name=='learn' else choose(fs,name,r['seed'],r['actions'] if name.startswith('oracle') else None)
                broad[name].append((r['seed'],r['family'],result(r,a,name),switch if name=='learn' else False))
    wins=sum(d>0 for d in ds);loss=sum(d<0 for d in ds);sw=len(ds)
    stats=dict(counts=dict(counts),sums=dict(sums),switch_wins=wins,switch_losses=loss,switch_ties=sw-wins-loss,
        switch_gain=sum(ds),loss_upper=str(upper_cp(sw,loss,LEVEL)),
        positive_lower=str(lower_cp(sw,wins,LEVEL)),
        signed_binary_lower=str(lower_cp(sw,wins,LEVEL)-upper_cp(sw,loss,LEVEL)),
        by_family={k:dict(v) for k,v in sorted(sub.items())})
    if not cohort:
        def metric(x):return dict(n=len(x),quality=sum(z[2]['quality'] for z in x),gain=sum(z[2]['gain'] for z in x),work=sum(z[2]['work'] for z in x),switches=sum(z[3] for z in x))
        stats['broad_metrics']={k:metric(v) for k,v in broad.items()}
        a,b,o=(broad[k] for k in ('guarantee','learn','oracle_paid'))
        opp=[i for i in range(len(a)) if o[i][2]['quality']>a[i][2]['quality']]
        missed=sum(b[i][2]['quality']<o[i][2]['quality'] for i in opp)
        diff=[y[2]['quality']-x[2]['quality'] for x,y in zip(a,b)]
        lower=sum((lower_cp(len(diff),sum(d>=j for d in diff),LEVEL)-upper_cp(len(diff),sum(d<=-j for d in diff),LEVEL) for j in (1,2,3)),F(0))
        stats.update(oracle_opportunity=len(opp),missed_opportunity=missed,
                     miss_upper=str(upper_cp(len(opp),missed,LEVEL)),broad_signed_lower=str(lower),
                     subgroup_no_loss=all(sum(x[2]['quality'] for x in b if x[1]==fam)>=sum(x[2]['quality'] for x in a if x[1]==fam) for fam in FAMILIES))
    return stats


def audit(root,reference,manifest):
    raw={n:read_pinned(root,n) for n in PINS}
    old=json.loads(gzip.decompress(raw['U16_TIGHT_REACH_VOI_RESULTS.json.gz']))
    d=json.loads(gzip.decompress(raw['U16_SWITCH_COHORT_RESULTS.json.gz']))
    p=json.loads(raw['U16_FROZEN_SWITCH_POLICY.json'])
    assert p['source_raw_gzip_sha256']==PINS['U16_TIGHT_REACH_VOI_RESULTS.json.gz']
    assert p['policy_source_sha256']==old['source_sha256']==PINS['benchmark_u16_tight_reach_voi.py']
    assert old['protocol_sha256']==PINS['U16_TIGHT_REACH_VOI_PROTOCOL.md']
    assert d['source_sha256']==PINS['benchmark_u16_switch_cohort.py'] and d['protocol_sha256']==PINS['U16_SWITCH_COHORT_PROTOCOL.md']
    assert d['policy_sha256']==PINS['U16_FROZEN_SWITCH_POLICY.json']
    assert p['champion']==old['champion']==d['champion']=='guarantee'
    assert old['cal_pass'] is old['gate_pass'] is False and d['previous_cal_veto_preserved'] is True and d['production_admitted'] is False
    assert d['author_pin']==old['author_pin']==PIN and d['source_files']==old['source_files']==62 and d['bound_errors']==0
    assert d['preaction_parity_previous']==16
    pins=json.loads(manifest.read_bytes());assert pins['commit']==PIN and len(pins['files'])==62
    for row in pins['files']:
        b=(reference/row['p']).read_bytes()
        assert sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==row['sha']
    # Audit dependencies against their own frozen prior experiment source metadata.
    deps={}
    for tag in ('VOI','MULTI_REMOVAL_VOI','ONE_STEP_VOI'):
        z=json.loads(gzip.decompress((root/f'U16_{tag}_RESULTS.json.gz').read_bytes()))
        fn='benchmark_u16_'+tag.lower()+'.py'
        b=(root/fn).read_bytes();assert z['source_sha256']==sha(b)
        deps[fn]=sha(b)
    prior_table,m=rebuild_table(old['parts']['fit'])
    assert prior_table==old['learned_table']==p['learned_table'] and m==old['cp_tests']==10
    table={tuple(k):v for k,v in prior_table}
    # Prior split seed blocks exactly disjoint from subsequent panel.
    prior_seeds={r['seed'] for rs in old['parts'].values() for r in rs}
    current=[r['seed'] for r in d['cohort']+d['broad']]
    assert len(current)==len(set(current)) and not prior_seeds.intersection(current)
    # Source audit: actual selection before resolve and no outcome field yet.
    code=ast.parse(raw['benchmark_u16_switch_cohort.py'])
    panel_func=next(x for x in code.body if isinstance(x,ast.FunctionDef) and x.name=='panel')
    panel_src=ast.unparse(panel_func)
    assert panel_src.index("assert all((set(a) == {'features'}")<panel_src.index('T.policy(')<panel_src.index('resolve(r, ctx')
    prep=next(x for x in code.body if isinstance(x,ast.FunctionDef) and x.name=='prepare')
    assert all(not(isinstance(x,ast.Attribute) and x.attr in ('hidden','reveal')) for x in ast.walk(prep))
    res=next(x for x in code.body if isinstance(x,ast.FunctionDef) and x.name=='resolve')
    ressrc=ast.unparse(res)
    assert ressrc.index('reveal(')<ressrc.index('check_receipt(')<ressrc.index('split.hidden')
    # Standalone pure aggregate policy code; hash pinned. Import no benchmark.
    spec=importlib.util.spec_from_file_location('audited_frozen_voi_shadow',root/'frozen_voi_shadow.py')
    shadow=importlib.util.module_from_spec(spec);sys.modules[spec.name]=shadow;spec.loader.exec_module(shadow)
    c=audit_panel(d['cohort'],table,True,shadow,raw['U16_FROZEN_SWITCH_POLICY.json'])
    b=audit_panel(d['broad'],table,False,shadow,raw['U16_FROZEN_SWITCH_POLICY.json'])
    oldc=d['cohort_summary']; assert (c['counts']['eligible'],c['counts']['switches'],c['switch_wins'],c['switch_losses'],c['switch_ties'])==(oldc['eligible'],oldc['switches'],oldc['wins'],oldc['losses'],oldc['ties'])
    for k in ('policy_work','policy_quality','matched_old','matched_new'):
        assert c['sums'][k]==oldc[k]
    assert c['sums']['baseline_quality']==oldc['champion_quality'] and c['sums']['baseline_work']==oldc['champion_work']
    assert float(F(c['loss_upper']))==oldc['loss_upper'] and float(F(c['signed_binary_lower']))==oldc['paired_mean_gain_lower']
    assert b['broad_metrics']==d['broad_summary']['metric']
    br=d['broad_summary']['risk_descriptive_shift_only']
    assert (b['oracle_opportunity'],b['missed_opportunity'],float(F(b['miss_upper'])),float(F(b['loss_upper'])),float(F(b['broad_signed_lower'])))==(br['oracle_opportunity_owners'],br['missed_opportunity_owners'],br['miss_upper'],br['loss_upper'],br['paired_mean_gain_lower'])
    for name,x in (('cohort',c),('broad',b)):
        stats=d['research_work'][name]
        assert stats['revisions']==x['counts']['reveals']
        assert stats['queries']==3*(x['counts']['eligible']+x['counts']['reveals'])
        assert stats['work']==x['sums']['screen_work']+x['sums']['reveal_work']
    assert sum(x['counts']['shadow_parity'] for x in (c,b))==830
    assert sum(x['sums']['unaffected'] for x in (c,b))==1320
    assert sum(x['sums']['new_slots'] for x in (c,b))==764
    return dict(pins=PINS,dependency_source_pins=deps,external_manifest_blobs=62,fit_table_exact=True,fit_cp_tests=m,
                prior_cal_veto_preserved=True,source_order_check=True,cohort=c,broad=b,
                actual_row_proof_replayed=False,actual_iid_assumptions_independently_proved=False,production_admitted=False)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',required=True,type=Path);a.add_argument('--reference',required=True,type=Path);a.add_argument('--manifest',required=True,type=Path);a.add_argument('--output',required=True,type=Path);ns=a.parse_args()
    o=audit(ns.root,ns.reference,ns.manifest);ns.output.write_text(json.dumps(o,indent=2,sort_keys=True)+'\n')
