"""Fresh diagnostic quality-first hard-zero admission + frozen prior table."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from collections import Counter
import benchmark_u16_tight_reach_voi as T
from benchmark_u16_switch_cohort import freeze,prepare,resolve
from benchmark_u16_voi import load_reference,bind_hkb_read,PIN
from benchmark_u16_multi_removal_voi import FAMILIES
from frozen_voi_shadow import load_frozen
from frozen_voi_zero_filter_shadow import suggest_filtered
N=768;BASE=771101

def choose_oracle(r):
    # All actual outcomes collected, no-action allowed.
    ids=[None,*range(len(r['actions']))]
    def key(i):
        if i is None:return (0,0,-1)
        a=r['actions'][i];return (-a['gain'],a['external']+a['post_work'],i)
    return min(ids,key=key)

def run_action(r,i,name):
    n=len(r['actions'])
    if name=='abstain':fee=0
    elif name=='filter_static':fee=r['cheap_fee']+r['rich_fee']+r['bound_fee']+1+n
    elif name in ('filter_learn','oracle_paid_abstain'):fee=r['cheap_fee']+r['rich_fee']+r['bound_fee']+r['model_fee']+n
    elif name=='oracle_free_abstain':fee=0
    else:return T.run_action(r,i,name)
    a=r['actions'][i] if i is not None else None
    work=r['base_work']+fee+(a['external']+a['post_work'] if a else 0)
    assert work<=r['base_work']+T.GRANT
    return dict(quality=r['base_quality']+(a['gain'] if a else 0),gain=a['gain'] if a else 0,work=work,cap=r['base_work']+T.GRANT,action=i)

def scores(rows,name):
    z=[]
    for r in rows:
        if not r['eligible']:continue
        i=choose_oracle(r) if name.startswith('oracle_') else r['choices_before_outcome'][name]
        t=run_action(r,i,name);t['switched']=r['filtered_switch'] if name=='filter_learn' else r['original_switch'] if name=='learn' else False
        z.append((r['seed'],r['family'],t))
    return z

def summarize(rows,champ):
    names=(*T.STATIC,'learn','filter_static','filter_learn','abstain','oracle_free_abstain','oracle_paid_abstain')
    arms={m:scores(rows,m) for m in names};fl=arms['filter_learn'];fb=arms['filter_static']
    delta={m:T.diff(z,fl) for m,z in arms.items() if m!='filter_learn'}
    risk=T.risk(fb,fl,arms['oracle_paid_abstain'])
    errors=sum(len(r.get('bound_errors',[])) for r in rows)
    # Strict prior all-static gate applies to original and new filtered static,
    # no-action separately reports actual quality/utility tradeoff.
    static=(*T.STATIC,'filter_static')
    gate=bool(errors==0 and all(delta[m]['gain']>=3 and not delta[m]['group_loss'] and delta[m]['matched_work_increase']<=.05 for m in static)
        and risk['switched_owners']>=26 and risk['switched_loss_owners']==0 and risk['loss_upper']<=.20)
    filters=Counter();false=[]
    for r in rows:
        if not r['eligible']:continue
        acts=r['actions'];c=r['choices_before_outcome'];old=c[champ];new=c['filter_static'];fl0=c['filter_learn']
        filters['all_candidates']+=len(acts);filters['zero_upper_candidates']+=sum(a['features']['upper']==0 for a in acts)
        if acts and all(a['features']['upper']==0 for a in acts):
            filters['all_zero_menu']+=1
            assert new is None and fl0 is None
            if any(a['gain'] for a in acts):filters['all_zero_false_bound']+=1
        if old is not None and acts[old]['features']['upper']==0:
            filters['original_guarantee_selected_zero']+=1
            assert acts[old]['gain']==0 or r['bound_errors']
        if new!=old:
            filters['static_structural_changes']+=1
            a=run_action(r,old,champ);b=run_action(r,new,'filter_static');ab=run_action(r,None,'abstain')
            filters['structural_gain']+=b['quality']-a['quality']
            filters['structural_loss_owners']+=int(b['quality']<a['quality'])
            filters['structural_cost_delta']+=b['work']-a['work']
            if new is not None:
                filters['positive_upper_replacement']+=1
                if b['gain']==0:
                    filters['positive_upper_replacement_zero_actual_gain']+=1
                    filters['zero_replacement_cost_vs_original']+=b['work']-a['work']
                    filters['zero_replacement_cost_vs_abstain']+=b['work']-ab['work']
                    false.append(dict(seed=r['seed'],family=r['family'],old_work=a['work'],new_work=b['work'],abstain_work=ab['work'],quality=b['quality']))
            else:filters['structural_abstain']+=1
        if fl0 is not None and acts[fl0]['features']['upper']>0 and acts[fl0]['gain']==0:
            filters['filtered_learner_positive_upper_zero_gain']+=1
            filters['filtered_learner_zero_gain_extra_vs_abstain']+=run_action(r,fl0,'filter_learn')['work']-run_action(r,None,'abstain')['work']
        if choose_oracle(r) is None:filters['oracle_no_action']+=1
    return dict(planned=len(rows),eligible=sum(r['eligible'] for r in rows),refused=sum(not r['eligible'] for r in rows),family_counts=dict(Counter(r['family'] for r in rows)),bound_errors=errors,metrics={m:T.metric(z) for m,z in arms.items()},filter_learner_vs_all=delta,risk=risk,strict_diagnostic_gate=gate,filters=dict(filters),false_utility_examples=false,original_learn_vs_filter_learn=T.diff(arms['learn'],fl),old_guarantee_vs_filter_static=T.diff(arms[champ],fb),
       by_family={f:{m:T.metric([x for x in z if x[1]==f]) for m,z in arms.items()} for f in FAMILIES})
def run(ref,path):
    champ,tab=freeze(path);policy_bytes=load_frozen(path)
    core,_,bench,worlds,pins=load_reference(ref);b=bind_hkb_read(core.read)
    rows=[];stats=Counter()
    for i in range(N):
        seed=BASE+i*13;fam=random.Random(seed+259311).choice(FAMILIES)
        r,ctx=prepare(core,worlds,bench,b,seed,fam,True,stats)
        if not r['eligible']:rows.append(r);continue
        assert all(set(a)=={'features'} for a in r['actions'])
        f=tuple(a['features'] for a in r['actions'])
        old,old_sw=T.policy(r,champ,tab)
        fs=suggest_filtered(f,policy_bytes,learn=False);fl=suggest_filtered(f,policy_bytes,learn=True)
        assert not any((fs.authoritative_current_view,fl.authoritative_current_view,fs.execution_permitted,fl.execution_permitted,fs.hkb_write_permitted,fl.hkb_write_permitted))
        assert fs.suggested_index==fl.baseline_index and fs.inference_work==1+len(f) and fl.inference_work==r['model_fee']+len(f)
        if r['bound_errors']: # no decision admission on invalid exact proof
            fs_idx=fl_idx=None;sw=False
        else:fs_idx=fs.suggested_index;fl_idx=fl.suggested_index;sw=fl.switched
        cs={m:T.choose(r,m) for m in T.STATIC};cs.update(learn=old,filter_static=fs_idx,filter_learn=fl_idx,abstain=None)
        r.update(choices_before_outcome=cs,original_switch=old_sw,filtered_switch=sw,filter_status=fl.status)
        stats['work']+=len(f) # charged structural filter traversal; actual offline research
        resolve(r,ctx,b,range(len(r['actions'])),stats)
        rows.append(r)
    return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('U16_ZERO_FILTER_VOI_PROTOCOL.md').read_bytes()).hexdigest(),filter_source_sha256=sha256(Path(__file__).with_name('frozen_voi_zero_filter_shadow.py').read_bytes()).hexdigest(),policy_sha256=sha256(policy_bytes).hexdigest(),author_pin=PIN,source_files=pins,champion=champ,rows=rows,summary=summarize(rows,champ),research_work=dict(stats),production_admitted=False,previous_gates_preserved=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--policy',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    d=run(a.reference,a.policy);Path(a.output).write_text(json.dumps(d,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2))
