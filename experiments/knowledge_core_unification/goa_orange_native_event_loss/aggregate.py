"""Accumulate actual source stages without treating recurrent residue as event."""
from collections import Counter
from pathlib import Path
import gzip,json,sys
from statistics import median
import numpy as np
from .study import SOURCE,SEEDS,MODES,CAPS
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4


def describe(read,ticks=None):
    f=read['features'][0];ticks=set(f['ticks']if ticks is None else ticks);mesh=[r for r in read['mesh']if r['tick']in ticks];pyr=[r for r in read['soma']if r['tick']in ticks];branches=[r for r in read['branches']if r['tick']in ticks];
    assert len(mesh)==len(ticks)and all(r['comparator_valid']for r in pyr)
    source=sum(int(np.count_nonzero(r['spikes']))for r in mesh);proposals=sum(int(np.count_nonzero(np.asarray(r['proposal'])>=0))for r in mesh);final=sum(int(np.count_nonzero(np.asarray(r['final'])>=0))for r in mesh);recurrent=sum(int(np.count_nonzero(np.asarray(r['final'])==-2))for r in mesh)
    margins=[];ref_supra=0;ref_cells=0;down_cells=0;cells=0;theta=[];pre_v=[];fast=[];energy=[];ado=[];gaba=[];ampa=[]
    for r in pyr:
        m=np.asarray(r['margin']);e=np.asarray(r['eligible'],bool);down=np.asarray(r['post_down'],bool);refr=np.asarray(r['pre_refr']);margins.extend(m[e].tolist());ref_supra+=int(np.sum((m>0)&(refr>0)&~down));ref_cells+=int(np.sum(refr>0));down_cells+=int(down.sum());cells+=m.size
        theta.extend(np.asarray(r['theta_eff']).ravel());pre_v.extend(np.asarray(r['pre_reset']).ravel());fast.extend((np.asarray(r['pre_theta'])-np.asarray(r['pre_theta_base'])).ravel());energy.extend(np.asarray(r['pre_energy']).ravel());ado.extend(np.asarray(r['pre_ado']).ravel());gaba.append(r['inputs']['g_gaba']['mean']);ampa.append(r['inputs']['g_ampa']['mean'])
    eligible=len(margins);branch_active=sum(r['branch_act']['nonzero']for r in branches)
    if final:stage='final_zone_event'
    elif source==0:
        if not pyr:stage='no_active_pyramidal'
        elif branch_active==0:stage='soma_silent_and_branch_zero'
        elif ref_supra:stage='soma_silent_with_refractory_supra'
        elif down_cells:stage='soma_silent_with_down_latch'
        else:stage='soma_subthreshold'
    elif proposals==0:stage='source_spikes_without_mesh_proposal'
    else:stage='mesh_recurrent_overrides_all_zonal_proposals'
    pre=[r for r in read['mesh']if r['tick']<min(ticks)] if ticks else []
    return dict(prep_ticks=len(pre),prep_source_spikes=sum(int(np.count_nonzero(r['spikes']))for r in pre),prep_final_zonal_cells=sum(int(np.count_nonzero(np.asarray(r['final'])>=0))for r in pre),stage=stage,ticks=len(ticks),source_spikes=source,proposal_cells=proposals,final_zonal_cells=final,recurrent_cells=recurrent,branch_active_cells=branch_active,total_comparators=cells,eligible_cells=eligible,refractory_cells=ref_cells,down_cells=down_cells,refractory_suprathreshold_non_down=ref_supra,
                max_eligible_margin=max(margins)if margins else None,median_eligible_margin=float(median(margins))if margins else None,mean_effective_threshold=float(np.mean(theta))if theta else None,mean_pre_reset=float(np.mean(pre_v))if pre_v else None,mean_fast_theta=float(np.mean(fast))if fast else None,mean_energy=float(np.mean(energy))if energy else None,mean_ado=float(np.mean(ado))if ado else None,mean_gaba=float(np.mean(gaba))if gaba else None,mean_ampa=float(np.mean(ampa))if ampa else None,
                final_event=final>0)


def first_window(read):
    f=read['features'][0];r=f['recovery'].get('recovery_windows',[])
    if read['cap']==0:return tuple(f['ticks'])
    assert r and len(r)<=read['cap']+1
    count=int(r[0]['actual_ticks']);return tuple(f['ticks'][:count])


def prefix_equal(a,b):
    last=a['mesh'][-1]['tick'];keys=('mesh','soma','branches')
    return all(n4.seal(a[k])==n4.seal([r for r in b[k]if r['tick']<=last])for k in keys)


def read_pair(a,b):
    assert a['cap']==0 and b['cap']==2 and a['prompt']==b['prompt'] and a['query_sha']==b['query_sha'] and a['raw_sha']==b['raw_sha']
    x=describe(a);y=describe(b);fw=first_window(b);z=describe(b,fw)
    assert x['final_event']==a['scores'][0]['event']and y['final_event']==b['scores'][0]['event']
    prefixes=prefix_equal(a,b);extra=b['actual_ticks']-a['actual_ticks'];recovered=not x['final_event']and y['final_event'] and not z['final_event'] and prefixes and extra>0
    windows=b['features'][0]['recovery'].get('recovery_windows',[])
    # Native documented policy: stop on final event, not expected token.
    if windows:
        assert not any(w['final_zonal_event']for w in windows[:-1])
        assert sum(int(w['actual_ticks'])for w in windows)==len(b['features'][0]['ticks'])
    target=a['target']
    return dict(prompt=a['prompt'],target=target,stock=x,recovery=y,recovery_first_window=z,exact_prefix=prefixes,extra_ticks=extra,actual_windows=len(windows),recovered=recovered,stock_winner=a['scores'][0]['winner'],recovery_winner=b['scores'][0]['winner'],stock_target_first=a['scores'][0]['event']and a['scores'][0]['winner']==target,recovery_target_first=b['scores'][0]['event']and b['scores'][0]['winner']==target,recovery_prefix_query_exact=True,
                active_source_checks=a['validation']['active_source_exact']+b['validation']['active_source_exact'],mesh_ticks=a['actual_ticks']+b['actual_ticks'])


def loss_transition(prior,current):
    """Observed slot differences across successive owner states, not intervention."""
    def lookup(read):
        tt={t:i for i,t in enumerate(read['features'][0]['ticks'])};return {(tt[r['tick']],r['zone']):r for r in read['soma']if r['tick']in tt}
    a,b=lookup(prior),lookup(current);counts=Counter();dv=[];dt=[];dm=[]
    for key,r in a.items():
        sp=np.asarray(r['spikes'])!=0
        if not sp.any():continue
        q=b.get(key)
        if q is None:counts['prior_spike_missing_current_active_zone']+=int(sp.sum());continue
        ref=np.asarray(q['pre_refr'])>0;down=np.asarray(q['post_down'],bool);elig=np.asarray(q['eligible'],bool);now=np.asarray(q['spikes'])!=0
        counts['prior_spike_still_spike']+=int(np.sum(sp&now));counts['prior_spike_now_down']+=int(np.sum(sp&~now&down));counts['prior_spike_now_refractory_non_down']+=int(np.sum(sp&~now&ref&~down))
        z=sp&~now&elig;counts['prior_spike_now_eligible_silent']+=int(z.sum())
        dv.extend((np.asarray(q['pre_reset'])-np.asarray(r['pre_reset']))[z].tolist());dt.extend((np.asarray(q['theta_eff'])-np.asarray(r['theta_eff']))[z].tolist());dm.extend((np.asarray(q['margin'])-np.asarray(r['margin']))[z].tolist())
    return dict(counts=dict(counts),prior_source_spikes=sum(int(np.count_nonzero(r['spikes']))for r in a.values()),mean_delta_pre_reset=float(np.mean(dv))if dv else None,mean_delta_threshold=float(np.mean(dt))if dt else None,mean_delta_margin=float(np.mean(dm))if dm else None,compared_eligible_lost=len(dm))


def summarize_group(r):
    stages={};first_loss={};earliest_recovery={};transitions=[];previous={};previous_read={}
    for j in range(11):
        stage=r['stages'][str(j)];pairs=[]
        for k in ('ace','bde'):
            vals=[x for x in stage['rows']if x['prompt']==k];q=read_pair(*vals);pairs.append(q)
            if not q['stock']['final_event']and k not in first_loss:first_loss[k]=dict(lesson=j,stage=q['stock']['stage'],prior_event=previous.get(k),stock=q['stock'],transition=loss_transition(previous_read[k],vals[0])if k in previous_read and previous.get(k)else None)
            if q['recovered']and k not in earliest_recovery:earliest_recovery[k]=j
            if k in previous and previous[k]!=q['stock']['final_event']:transitions.append(dict(prompt=k,lesson=j,from_event=previous[k],to_event=q['stock']['final_event'],stage=q['stock']['stage']))
            previous[k]=q['stock']['final_event'];previous_read[k]=vals[0]
        stages[str(j)]=dict(physiology=stage['physiology'],pairs=pairs)
    train=[dict(wave=x['row']['wave'],ticks=x['row']['ticks'],eventful=sum(f['event']for f in x['features']),positions=len(x['features']),validation=x['validation'])for x in r['training']]
    return dict(seed=r['seed'],mode=r['mode'],initial_weight=r['initial_weight'],first_loss=first_loss,earliest_recovery=earliest_recovery,transitions=transitions,stages=stages,training=train,physical_ticks=r['physical_ticks'])


def summary(rows):
    assert {(r['seed'],r['mode'])for r in rows}=={(s,m)for s in SEEDS for m in MODES}
    gg=[summarize_group(r)for r in rows];assert len({r['initial_weight']for r in gg})==len(SEEDS)and all(len({r['initial_weight']for r in gg if r['seed']==s})==1 for s in SEEDS)
    totals={}
    for mode in MODES:
        g=[r for r in gg if r['mode']==mode];ps=[p for r in g for st in r['stages'].values()for p in st['pairs']];lost=[p for p in ps if not p['stock']['final_event']];stages={}
        for j in range(11):
            pp=[p for r in g for p in r['stages'][str(j)]['pairs']];stages[str(j)]=dict(n=len(pp),stock_event=sum(x['stock']['final_event']for x in pp),recovery_event=sum(x['recovery']['final_event']for x in pp),recovered=sum(x['recovered']for x in pp),loss_stages=dict(Counter(x['stock']['stage']for x in pp if not x['stock']['final_event'])),extra_ticks=sum(x['extra_ticks']for x in pp))
        totals[mode]=dict(pairs=len(ps),stock_event=sum(p['stock']['final_event']for p in ps),recovery_event=sum(p['recovery']['final_event']for p in ps),stock_eventless=len(lost),stock_eventless_stages=dict(Counter(p['stock']['stage']for p in lost)),legitimate_recovery=sum(p['recovered']for p in ps),prefix_exact=sum(p['exact_prefix']for p in ps),extra_ticks=sum(p['extra_ticks']for p in ps),stock_target_first=sum(p['stock_target_first']for p in ps),recovery_target_first=sum(p['recovery_target_first']for p in ps),recovered_target_first=sum(p['recovered']and p['recovery_target_first']for p in ps),actual_source_checks=sum(p['active_source_checks']for p in ps),stages=stages,train_ticks=sum(x['ticks']for r in g for x in r['training']),train_positions=sum(x['positions']for r in g for x in r['training']),train_eventful=sum(x['eventful']for r in g for x in r['training']))
    return dict(source=SOURCE,seeds=SEEDS,modes=MODES,recovery_caps=CAPS,physical_ticks=sum(r['physical_ticks']for r in gg),owner_count=len(gg),goa_exposure=False,no_semantic_qualification=True,totals=totals,groups=gg)


if __name__=='__main__':
    rows=[]
    for p in sys.argv[1:]:
        v=json.loads(Path(p).read_text());assert v['source']==SOURCE;rows.extend(v['rows'])
    s=summary(rows);p=Path(__file__).parent
    (p/'SUMMARY.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n')
    # Per-owner gzip permits independent verification and limits artifact size.
    for r in rows:(p/f"RESULT_{r['seed']}_{r['mode']}.json.gz").write_bytes(gzip.compress(json.dumps(r,allow_nan=False,separators=(',',':')).encode(),mtime=0))
