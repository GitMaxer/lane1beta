"""Independent exact metadata audit of new frozen hard-zero/no-action VOI.
No new worlds/model, HKB read, source proof replay, or native execution.
"""
import argparse,ast,gzip,json,sys,importlib.util,random
from collections import Counter,defaultdict
from hashlib import sha256,sha1
from fractions import Fraction as F
from pathlib import Path
try:
    from .audit_frozen_voi_positive import (read_pinned,rebuild_table,frozen_policy,choose,result,key,lower_cp,upper_cp,STATIC,FAMILIES,LEVEL,CAP,GRANT,PIN)
    from .audit_shifted_voi_768 import diff,metrics,signed,PINS_768
except ImportError:
    from audit_frozen_voi_positive import (read_pinned,rebuild_table,frozen_policy,choose,result,key,lower_cp,upper_cp,STATIC,FAMILIES,LEVEL,CAP,GRANT,PIN)
    from audit_shifted_voi_768 import diff,metrics,signed,PINS_768
if not __debug__:raise RuntimeError('audit requires assertions enabled')
PINS_ZERO={k:v for k,v in PINS_768.items() if 'ZERO' in k or 'zero_filter' in k}
PINS_ZERO['U16_ZERO_FILTER_VOI_RESULTS.json.gz']='fd7de1e3dc3195795d95b12aae120479a306fe63fa504728700ece50b110a5f4'
def sha(b):return sha256(b).hexdigest()

def filtered_choices(fs,table):
    eligible=tuple(i for i,f in enumerate(fs) if f['upper']>0)
    if not eligible:return None,None,False
    c=min(eligible,key=lambda i:(-fs[i]['guaranteed'],-fs[i]['reach'],-fs[i]['completion'],i))
    base=table.get(key(fs[c]))
    if base is None:return c,c,False
    ranks=[]
    for i in eligible:
        a=table.get(key(fs[i]))
        if a is not None and a['lower']>base['upper']:
            ranks.append((-(a['lower']-base['upper']),i))
    return (c,min(ranks)[1],True) if ranks else (c,c,False)

def zero_result(r,i,name):
    n=len(r['actions'])
    if name in ('abstain','oracle_free_abstain'):fee=0
    elif name=='filter_static':fee=r['cheap_fee']+r['rich_fee']+r['bound_fee']+1+n
    elif name in ('filter_learn','oracle_paid_abstain'):fee=r['cheap_fee']+r['rich_fee']+r['bound_fee']+r['model_fee']+n
    else:return result(r,i,name)
    a=r['actions'][i] if i is not None else None
    work=r['base_work']+fee+(a['external']+a['post_work'] if a else 0)
    assert work<=r['base_work']+GRANT
    return dict(quality=r['base_quality']+(a['gain'] if a else 0),gain=a['gain'] if a else 0,work=work,cap=r['base_work']+GRANT,action=i)

def oracle_choice(r):
    # Independent quality-first + all-in cost tie (same fixed fee each arm).
    vals=[(0,0,-1,None)]
    vals.extend((-a['gain'],a['external']+a['post_work'],i,i) for i,a in enumerate(r['actions']))
    return min(vals)[3]

def audit_rows(rows,table,shadow=None,policy_raw=None):
    assert len(rows)==768
    arms=defaultdict(list);count=Counter();sums=Counter();families=Counter();filters=Counter();false=[]
    signatures=defaultdict(list);max_fee=0
    for i,r in enumerate(rows):
        seed=771101+13*i
        assert r['seed']==seed and r['family']==random.Random(seed+259311).choice(FAMILIES)
        families[r['family']]+=1
        if not r['eligible']:
            assert set(r)=={'seed','family','eligible'};count['refused']+=1;continue
        count['eligible']+=1
        assert not r['bound_errors'] and type(r['base_quality']) is int and 0<=r['base_quality']<=3
        assert 0<=r['base_work']<=3*CAP
        fs=tuple(a['features'] for a in r['actions']);n=len(fs)
        assert n<=3 and r['model_fee']==6+3*n
        fees=sum(r[k] for k in ('cheap_fee','rich_fee','bound_fee','model_fee'))+n
        assert 0<=fees<=512;max_fee=max(max_fee,fees)
        sums['screen_work']+=r['base_work']+fees
        assert all(type(f) is dict and f['role'] in ('a','b','mode') and
                   0<=f['guaranteed']<=f['upper']<=f['reach']<=3 and
                   f['upper']==(min(f['reach'],f['guard_paths']) if f['guard'] else f['reach'])
                   for f in fs)
        c,p,old_sw=frozen_policy(fs,table)
        base,learner,sw=filtered_choices(fs,table)
        choices={m:choose(fs,m,seed) for m in STATIC}
        choices.update(learn=p,filter_static=base,filter_learn=learner,abstain=None)
        assert choices==r['choices_before_outcome'] and (r['original_switch'],r['filtered_switch'])==(old_sw,sw)
        if shadow:
            a,b=(shadow.suggest_filtered(fs,policy_raw,learn=flag) for flag in (False,True))
            assert (a.suggested_index,b.baseline_index,b.suggested_index,b.switched,b.status)==(base,base,learner,sw,r['filter_status'])
            assert a.inference_work==1+n and b.inference_work==r['model_fee']+n
            assert not any(getattr(z,k) for z in (a,b) for k in ('authoritative_current_view','hkb_write_permitted','execution_permitted','production_admitted'))
            count['filter_shadow_parity']+=2
        if sw:
            assert base!=learner and fs[base]['upper']<=1 and fs[learner]['upper']<=1
            count['true_learned_switches']+=1
        for a in r['actions']:
            assert set(a)=={'features','gain','quality','external','post_work','unaffected','affected','new_slots_affected'}
            assert a['affected']+a['unaffected']==3 and a['new_slots_affected']>=0
            assert a['quality']==r['base_quality']+a['gain']<=3
            f=a['features'];assert f['guaranteed']<=a['gain']<=f['upper']<=f['reach']
            assert a['external']==17 and a['post_work']<=3*CAP and a['external']+a['post_work']+fees<=GRANT
            sums['reveal_work']+=a['external']+a['post_work'];count['reveals']+=1
            sums['unaffected']+=a['unaffected'];sums['new_slots']+=a['new_slots_affected']
        for name,idx in choices.items():
            arms[name].append((seed,r['family'],zero_result(r,idx,name),sw if name=='filter_learn' else old_sw if name=='learn' else False))
        oi=oracle_choice(r)
        for name in ('oracle_free_abstain','oracle_paid_abstain'):
            arms[name].append((seed,r['family'],zero_result(r,oi,name),False))
        acts=r['actions']
        filters['all_candidates']+=n;filters['zero_upper_candidates']+=sum(a['features']['upper']==0 for a in acts)
        if acts and all(a['features']['upper']==0 for a in acts):
            filters['all_zero_menu']+=1;assert base is None and learner is None
            if any(a['gain'] for a in acts):filters['all_zero_false_bound']+=1
        if c is not None and fs[c]['upper']==0:
            filters['original_guarantee_selected_zero']+=1;assert acts[c]['gain']==0
        if base!=c:
            filters['static_structural_changes']+=1
            a,b,ab=(zero_result(r,j,k) for j,k in ((c,'guarantee'),(base,'filter_static'),(None,'abstain')))
            filters['structural_gain']+=b['quality']-a['quality']
            filters['structural_loss_owners']+=int(b['quality']<a['quality'])
            filters['structural_cost_delta']+=b['work']-a['work']
            if base is not None:
                filters['positive_upper_replacement']+=1
                if b['gain']==0:
                    filters['positive_upper_replacement_zero_actual_gain']+=1
                    filters['zero_replacement_cost_vs_original']+=b['work']-a['work']
                    filters['zero_replacement_cost_vs_abstain']+=b['work']-ab['work']
                    false.append(dict(seed=seed,family=r['family'],old_work=a['work'],new_work=b['work'],abstain_work=ab['work'],quality=b['quality']))
            else:filters['structural_abstain']+=1
        if learner is not None and fs[learner]['upper']>0 and acts[learner]['gain']==0:
            filters['filtered_learner_positive_upper_zero_gain']+=1
            filters['filtered_learner_zero_gain_extra_vs_abstain']+=zero_result(r,learner,'filter_learn')['work']-zero_result(r,None,'abstain')['work']
        if oi is None:filters['oracle_no_action']+=1
        sig=tuple(tuple(sorted(f.items())) for f in fs)
        signatures[sig].append(tuple(a['gain'] for a in acts))
    fl=arms['filter_learn'];fb=arms['filter_static'];o=arms['oracle_paid_abstain']
    ds={m:diff(z,fl) for m,z in arms.items() if m!='filter_learn'}
    gate=all(ds[m]['gain']>=3 and not ds[m]['group_loss'] and ds[m]['matched_work_increase']<=.05 for m in (*STATIC,'filter_static'))
    sr=signed(fb,fl);opp=[i for i in range(len(fb)) if o[i][2]['quality']>fb[i][2]['quality']]
    missed=sum(fl[i][2]['quality']<o[i][2]['quality'] for i in opp)
    risk=dict(groups=sr['groups'],switched_owners=sr['switched_owners'],switched_loss_owners=sr['switched_loss_owners'],
              loss_upper=sr['loss_upper'],oracle_opportunity_owners=len(opp),missed_opportunity_owners=missed,
              miss_upper=float(upper_cp(len(opp),missed,LEVEL)),paired_mean_gain_lower=sr['paired_mean_gain_lower'],per_tail_level=str(LEVEL))
    gate=bool(gate and risk['switched_owners']>=26 and risk['switched_loss_owners']==0 and risk['loss_upper']<=.20)
    # Finite hindsight signature ceiling, explicitly not trained or deployable.
    sig_oracle=0;disjoint=0;disjoint_owners=0
    for vs in signatures.values():
        if not vs[0]:continue
        sig_oracle+=max(0,max(sum(v[j] for v in vs) for j in range(len(vs[0]))))
        sets=[set(j for j,g in enumerate(v) if g==max(v))|({-1} if max(v)==0 else set()) for v in vs]
        if not set.intersection(*sets):disjoint+=1;disjoint_owners+=len(vs)
    return dict(counts=dict(count),sums=dict(sums),family_counts=dict(families),max_precharged_fee=max_fee,metrics={k:metrics(v) for k,v in arms.items()},
        filter_learner_vs_all=ds,risk=risk,switch_wins=sr['switched_win_owners'],switch_ties=sr['switched_tie_owners'],
        strict_diagnostic_gate=gate,filters=dict(filters),false_utility_examples=false,
        original_learn_vs_filter_learn=diff(arms['learn'],fl),old_guarantee_vs_filter_static=diff(arms['guarantee'],fb),
        by_family={f:{m:metrics([x for x in z if x[1]==f]) for m,z in arms.items()} for f in FAMILIES},
        retrospective_signature_ceiling=dict(exact_ordered_feature_classes=len(signatures),incompatible_optimum_classes=disjoint,
        incompatible_optimum_owners=disjoint_owners,best_same_signature_hindsight=sig_oracle,
        individual_hindsight=metrics(o)['gain'],filtered_learner=metrics(fl)['gain']))

def audit(root,reference,manifest):
    raw={n:(root/n).read_bytes() for n in PINS_ZERO};assert all(sha(raw[n])==h for n,h in PINS_ZERO.items())
    old=json.loads(gzip.decompress(read_pinned(root,'U16_TIGHT_REACH_VOI_RESULTS.json.gz')))
    prev=json.loads(gzip.decompress(read_pinned(root,'U16_SWITCH_COHORT_RESULTS.json.gz')))
    prior_broad=(root/'U16_SHIFTED_BROAD_VOI_RESULTS.json.gz').read_bytes();assert sha(prior_broad)==PINS_768['U16_SHIFTED_BROAD_VOI_RESULTS.json.gz'];pb=json.loads(gzip.decompress(prior_broad))
    policy_raw=read_pinned(root,'U16_FROZEN_SWITCH_POLICY.json');p=json.loads(policy_raw)
    d=json.loads(gzip.decompress(raw['U16_ZERO_FILTER_VOI_RESULTS.json.gz']))
    assert d['author_pin']==old['author_pin']==prev['author_pin']==pb['author_pin']==PIN and d['source_files']==62
    assert d['source_sha256']==PINS_ZERO['benchmark_u16_zero_filter_voi.py'] and d['protocol_sha256']==PINS_ZERO['U16_ZERO_FILTER_VOI_PROTOCOL.md']
    assert d['filter_source_sha256']==PINS_ZERO['frozen_voi_zero_filter_shadow.py']
    assert d['policy_sha256']==sha(policy_raw) and d['champion']==p['champion']==old['champion']=='guarantee'
    assert old['cal_pass'] is False and pb['summary']['diagnostic_gate_pass'] is False and d['previous_gates_preserved'] is True and d['production_admitted'] is False
    tab,m=rebuild_table(old['parts']['fit']);assert tab==p['learned_table']==old['learned_table'] and m==10
    table={tuple(k):v for k,v in tab}
    previous_seeds={r['seed'] for rs in old['parts'].values() for r in rs}|{r['seed'] for r in prev['cohort']+prev['broad']+pb['rows']}
    assert not previous_seeds.intersection(r['seed'] for r in d['rows'])
    A=json.loads(manifest.read_bytes());assert A['commit']==PIN and len(A['files'])==62
    for row in A['files']:
        b=(reference/row['p']).read_bytes();assert sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==row['sha']
    for n in ('benchmark_u16_tight_reach_voi.py','benchmark_u16_switch_cohort.py','frozen_voi_shadow.py'):read_pinned(root,n)
    for tag in ('VOI','MULTI_REMOVAL_VOI','ONE_STEP_VOI'):
        z=json.loads(gzip.decompress((root/f'U16_{tag}_RESULTS.json.gz').read_bytes()))
        assert z['source_sha256']==sha((root/f'benchmark_u16_{tag.lower()}.py').read_bytes())
    # Actual source order: all features preaction then fixed choices, then reveal.
    run=next(n for n in ast.parse(raw['benchmark_u16_zero_filter_voi.py']).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    src=ast.unparse(run);assert src.index('suggest_filtered(')<src.index('choices_before_outcome=cs')<src.index('resolve(r, ctx')
    assert all(not(isinstance(n,ast.Attribute) and n.attr=='hidden') for n in ast.walk(run))
    # Pure advisory modules imported only from exact checked pinned file.
    for name in ('frozen_voi_shadow','frozen_voi_zero_filter_shadow'):
        spec=importlib.util.spec_from_file_location(name,root/(name+'.py'));mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    z=audit_rows(d['rows'],table,sys.modules['frozen_voi_zero_filter_shadow'],policy_raw);s=d['summary']
    for k in ('metrics','filter_learner_vs_all','risk','strict_diagnostic_gate','filters','false_utility_examples','original_learn_vs_filter_learn','old_guarantee_vs_filter_static','by_family','family_counts'):
        assert z[k]==s[k],k
    assert z['strict_diagnostic_gate'] is True and z['counts']['filter_shadow_parity']==1536
    assert z['counts']['reveals']==d['research_work']['revisions']==2304
    assert 3*(z['counts']['eligible']+z['counts']['reveals'])==d['research_work']['queries']==9216
    assert z['sums']['screen_work']+z['sums']['reveal_work']==d['research_work']['work']==5730433
    assert z['sums']['unaffected']==4608 and z['sums']['new_slots']==2685
    assert z['max_precharged_fee']==255
    return dict(pins=PINS_ZERO,fit_table_exact=True,author_reference_blobs=62,previous_gate_history_preserved=True,
        results=z,source_order_check=True,row_proof_independently_replayed=False,production_admitted=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','reference','manifest','output'):p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(audit(a.root,a.reference,a.manifest),sort_keys=True,indent=2)+'\n')
