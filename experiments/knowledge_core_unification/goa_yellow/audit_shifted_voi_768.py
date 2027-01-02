"""Independent frozen 768-owner shifted metadata audit, no new model/worlds."""
import argparse,ast,gzip,json,sys,importlib.util,random
from collections import Counter,defaultdict
from hashlib import sha256,sha1
from fractions import Fraction as F
from pathlib import Path
try:
    from .audit_frozen_voi_positive import (read_pinned,rebuild_table,frozen_policy,choose,result,key,lower_cp,upper_cp,STATIC,FAMILIES,LEVEL,CAP,GRANT,PIN)
except ImportError:
    from audit_frozen_voi_positive import (read_pinned,rebuild_table,frozen_policy,choose,result,key,lower_cp,upper_cp,STATIC,FAMILIES,LEVEL,CAP,GRANT,PIN)
if not __debug__:raise RuntimeError('audit requires assertions enabled')
PINS_768={
 'U16_SHIFTED_BROAD_VOI_RESULTS.json.gz':'a454b91046dba1a1690defe5fac6146d23d14efa5a4fc50fe080840750403ebd',
 'U16_SHIFTED_BROAD_VOI_PROTOCOL.md':'a8862c4a6c1f31f43c01e84bed84d7c045910f773427d779ef1ac415d1929093',
 'benchmark_u16_shifted_broad_voi.py':'cd14972c5ef9f9daef5bb95979ada450af164ef3d0cd9fc18c9f29c22cc4d997',
 'U16_ZERO_FILTER_VOI_PROTOCOL.md':'50509c573a39a3f4da77875a2171a16471c6f8381061a05d6b310afbe611d1a8',
 'benchmark_u16_zero_filter_voi.py':'39737338d79d6fae956a2f00589b16a558dc77ba2549740f9d4d3c518da307d5',
 'frozen_voi_zero_filter_shadow.py':'67786672405c5a7979165f1f1d234dbf62f2f87731945870bc65d8606db9063f',
}
def sha(b):return sha256(b).hexdigest()
def metrics(x):return dict(n=len(x),quality=sum(z[2]['quality'] for z in x),gain=sum(z[2]['gain'] for z in x),work=sum(z[2]['work'] for z in x),switches=sum(z[3] for z in x))
def diff(a,b):
    assert [(x[0],x[1]) for x in a]==[(x[0],x[1]) for x in b]
    d=[y[2]['quality']-x[2]['quality'] for x,y in zip(a,b)]
    old=sum(x[2]['work'] for x,z in zip(a,d) if z==0);new=sum(x[2]['work'] for x,z in zip(b,d) if z==0)
    losses={}
    for fam in FAMILIES:
        x=sum(z[2]['quality'] for z in a if z[1]==fam);y=sum(z[2]['quality'] for z in b if z[1]==fam)
        if y<x:losses[fam]=[x,y]
    return dict(gain=sum(d),loss_owners=sum(z<0 for z in d),matched_old=old,matched_new=new,
                matched_work_increase=(new-old)/old if old else 0,group_loss=losses)
def signed(a,b):
    d=[y[2]['quality']-x[2]['quality'] for x,y in zip(a,b)]
    sw=[i for i,y in enumerate(b) if y[3]];loss=sum(d[i]<0 for i in sw);win=sum(d[i]>0 for i in sw)
    lower=sum((lower_cp(len(d),sum(x>=j for x in d),LEVEL)-upper_cp(len(d),sum(x<=-j for x in d),LEVEL) for j in (1,2,3)),F(0))
    return dict(groups=len(d),switched_owners=len(sw),switched_loss_owners=loss,switched_win_owners=win,switched_tie_owners=len(sw)-loss-win,
                loss_upper=float(upper_cp(len(sw),loss,LEVEL)),paired_mean_gain_lower=float(lower),risk_level=str(LEVEL))
def audit_rows(rows,table,shadow=None,policy_raw=None):
    assert len(rows)==768
    arms=defaultdict(list);subset=defaultdict(list);count=Counter();sums=Counter();families=Counter();statically_lost=[]
    for i,r in enumerate(rows):
        seed=751101+13*i
        assert r['seed']==seed and r['family']==random.Random(seed+259311).choice(FAMILIES) and r['oracle_subset']==(i%4==0)
        families[r['family']]+=1;count['oracle_subset_planned']+=int(r['oracle_subset'])
        if not r['eligible']:
            assert set(r)=={'seed','family','eligible','oracle_subset'}
            count['refused']+=1;continue
        count['eligible']+=1;count['oracle_subset_eligible']+=int(r['oracle_subset'])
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
        choices={m:choose(fs,m,seed) for m in STATIC};choices['learn']=p
        assert choices==r['selected_before_outcome']
        if shadow:
            z=shadow.suggest(fs,policy_raw)
            assert (z.baseline_index,z.suggested_index,z.switched,z.inference_work,z.status)==(c,p,switch,r['model_fee'],r['shadow_status'])
            assert not any((z.authoritative_current_view,z.hkb_write_permitted,z.execution_permitted,z.production_admitted))
            count['shadow_parity']+=1
        if switch:
            count['switches']+=1;assert c!=p and fs[c]['upper']<=1 and fs[p]['upper']<=1
        else:count['non_switch']+=1
        expected=set(range(len(fs))) if r['oracle_subset'] else set(choices.values());expected.discard(None)
        for j,a in enumerate(r['actions']):
            if j not in expected:
                assert set(a)=={'features'};continue
            assert set(a)=={'features','gain','quality','external','post_work','unaffected','affected','new_slots_affected'}
            assert a['affected']+a['unaffected']==3 and a['new_slots_affected']>=0
            assert a['quality']==r['base_quality']+a['gain']<=3
            f=a['features'];assert f['guaranteed']<=a['gain']<=f['upper']<=f['reach']
            assert a['external']==17 and a['post_work']<=3*CAP and a['external']+a['post_work']+fees<=GRANT
            sums['reveal_work']+=a['external']+a['post_work'];count['reveals']+=1
            sums['unaffected']+=a['unaffected'];sums['new_slots']+=a['new_slots_affected']
        assert result(r,c,'guarantee')==r['champion_result'] and result(r,p,'learn')==r['policy_result']
        for name,idx in choices.items():
            row=(seed,r['family'],result(r,idx,name),switch if name=='learn' else False)
            arms[name].append(row)
            if r['oracle_subset']:subset[name].append(row)
        if r['oracle_subset']:
            for name in ('oracle_free','oracle_paid'):
                idx=choose(fs,name,seed,r['actions']);subset[name].append((seed,r['family'],result(r,idx,name),False))
        if result(r,p,'learn')['quality']<result(r,choices['completion'],'completion')['quality']:
            statically_lost.append(dict(seed=seed,planned_index=i,family=r['family'],switched=switch,
                oracle_subset=r['oracle_subset'],choices=choices,guard_bucket=list(key(fs[c])),
                guard_bucket_supported=key(fs[c]) in table,selected_action=r['actions'][c],
                completion_action=r['actions'][choices['completion']],
                third_action_unresolved=all('gain' not in a for j,a in enumerate(r['actions']) if j not in {c,choices['completion']}),
                policy_result=r['policy_result'],completion_result=result(r,choices['completion'],'completion')))
    ds={m:diff(z,arms['learn']) for m,z in arms.items() if m!='learn'}
    r=signed(arms['guarantee'],arms['learn'])
    gated=bool(all(d['gain']>=3 and not d['group_loss'] and d['matched_work_increase']<=.05 for d in ds.values())
        and r['switched_owners']>=26 and r['switched_loss_owners']==0 and r['loss_upper']<=.20)
    a,b,o=(subset[n] for n in ('guarantee','learn','oracle_paid'))
    sr=signed(a,b)
    opp=[i for i in range(len(a)) if o[i][2]['quality']>a[i][2]['quality']]
    missed=sum(b[i][2]['quality']<o[i][2]['quality'] for i in opp)
    return dict(counts=dict(count),sums=dict(sums),family_counts=dict(families),metrics={k:metrics(v) for k,v in arms.items()},
        learn_vs_static=ds,risk=r,diagnostic_gate_pass=gated,completion_losses=statically_lost,
        oracle_subset_metrics={k:metrics(v) for k,v in subset.items()},oracle_subset_risk=dict(groups=sr['groups'],switched_owners=sr['switched_owners'],
            switched_loss_owners=sr['switched_loss_owners'],loss_upper=sr['loss_upper'],oracle_opportunity_owners=len(opp),missed_opportunity_owners=missed,
            miss_upper=float(upper_cp(len(opp),missed,LEVEL)),paired_mean_gain_lower=sr['paired_mean_gain_lower'],per_tail_level=str(LEVEL)),
        family_risk_descriptive={fam:signed([x for x in arms['guarantee'] if x[1]==fam],[x for x in arms['learn'] if x[1]==fam]) for fam in FAMILIES})

def audit(root,reference,manifest):
    raw={n:(root/n).read_bytes() for n in PINS_768}
    assert all(sha(raw[n])==h for n,h in PINS_768.items())
    old=json.loads(gzip.decompress(read_pinned(root,'U16_TIGHT_REACH_VOI_RESULTS.json.gz')))
    prev=json.loads(gzip.decompress(read_pinned(root,'U16_SWITCH_COHORT_RESULTS.json.gz')))
    policy_raw=read_pinned(root,'U16_FROZEN_SWITCH_POLICY.json');p=json.loads(policy_raw)
    d=json.loads(gzip.decompress(raw['U16_SHIFTED_BROAD_VOI_RESULTS.json.gz']))
    assert d['author_pin']==old['author_pin']==prev['author_pin']==PIN and d['source_files']==62
    assert d['source_sha256']==PINS_768['benchmark_u16_shifted_broad_voi.py'] and d['protocol_sha256']==PINS_768['U16_SHIFTED_BROAD_VOI_PROTOCOL.md']
    assert d['shadow_source_sha256']==sha(read_pinned(root,'frozen_voi_shadow.py'))
    assert d['policy_sha256']==sha(policy_raw) and d['champion']==p['champion']==old['champion']=='guarantee'
    assert old['cal_pass'] is False and prev['previous_cal_veto_preserved'] is True and d['previous_cal_veto_preserved'] is True and d['production_admitted'] is False
    tab,m=rebuild_table(old['parts']['fit']);assert tab==p['learned_table']==old['learned_table'] and m==10
    table={tuple(k):v for k,v in tab}
    previous_seeds={r['seed'] for rs in old['parts'].values() for r in rs}|{r['seed'] for r in prev['cohort']+prev['broad']}
    assert not previous_seeds.intersection(r['seed'] for r in d['rows'])
    A=json.loads(manifest.read_bytes());assert A['commit']==PIN and len(A['files'])==62
    for row in A['files']:
        b=(reference/row['p']).read_bytes();assert sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==row['sha']
    # Previous exact dependency bytes independently screened; no benchmark import.
    for n in ('benchmark_u16_tight_reach_voi.py','benchmark_u16_switch_cohort.py'):read_pinned(root,n)
    for tag in ('VOI','MULTI_REMOVAL_VOI','ONE_STEP_VOI'):
        z=json.loads(gzip.decompress((root/f'U16_{tag}_RESULTS.json.gz').read_bytes()))
        assert z['source_sha256']==sha((root/f'benchmark_u16_{tag.lower()}.py').read_bytes())
    # Static source order checks: actual selected choices frozen before resolve.
    run=next(n for n in ast.parse(raw['benchmark_u16_shifted_broad_voi.py']).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    src=ast.unparse(run);assert src.index('T.policy(')<src.index("r['selected_before_outcome'] = selected")<src.index('resolve(r, ctx')
    run2=next(n for n in ast.parse(raw['benchmark_u16_zero_filter_voi.py']).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    src2=ast.unparse(run2);assert src2.index('suggest_filtered(')<src2.index('choices_before_outcome=cs')<src2.index('resolve(r, ctx')
    assert all(not(isinstance(n,ast.Attribute) and n.attr=='hidden') for n in ast.walk(run2))
    spec=importlib.util.spec_from_file_location('audited_shadow_768',root/'frozen_voi_shadow.py');shadow=importlib.util.module_from_spec(spec);sys.modules[spec.name]=shadow;spec.loader.exec_module(shadow)
    z=audit_rows(d['rows'],table,shadow,policy_raw);s=d['summary']
    assert z['metrics']==s['metrics'] and z['learn_vs_static']==s['learn_vs_static'] and z['risk']==s['risk']
    assert z['diagnostic_gate_pass']==s['diagnostic_gate_pass'] is False
    assert z['oracle_subset_metrics']==s['oracle_subset']['metric'] and z['oracle_subset_risk']==s['oracle_subset']['risk_only_subset']
    assert z['family_counts']==s['family_counts'] and z['family_risk_descriptive']==s['family_risk_descriptive']
    assert z['counts']['shadow_parity']==s['shadow_parity']==768
    assert z['counts']['reveals']==d['research_work']['revisions']==1855
    assert 3*(z['counts']['eligible']+z['counts']['reveals'])==d['research_work']['queries']==7869
    assert z['sums']['screen_work']+z['sums']['reveal_work']==d['research_work']['work']==4908579
    assert z['sums']['unaffected']==3710 and z['sums']['new_slots']==2177
    assert len(z['completion_losses'])==1 and z['completion_losses'][0]['seed']==759031
    return dict(pins=PINS_768,fit_table_exact=True,author_reference_blobs=62,results=z,zero_filter_source_order_check=True,row_proof_independently_replayed=False,production_admitted=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','reference','manifest','output'):p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(audit(a.root,a.reference,a.manifest),sort_keys=True,indent=2)+'\n')
