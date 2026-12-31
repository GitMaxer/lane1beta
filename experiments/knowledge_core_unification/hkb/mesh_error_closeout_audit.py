"""Independent arithmetic/schema audit of HKB-09 compact terminal aggregates.

The donor supplies no raw native traces. This checks exact archive identities,
reported denominators and algebraic summary relations, not raw-frame replay or
new physical measurements. No policy/threshold is selected in this audit.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .contract import require

SEEDS=(12901,12917,12929)


def _near(a,b):
    require(type(a) in (float,int) and type(b) in (float,int)
            and np.isfinite(a) and np.isfinite(b) and np.isclose(a,b,rtol=1e-10,atol=1e-12),
            "aggregate arithmetic mismatch")


def _sign(x,n):
    require(all(type(x[k]) is int and x[k]>=0 for k in ('correct','wrong','neutral','total'))
            and sum(x[k] for k in ('correct','wrong','neutral')) == x['total'] == n,
            'direction denominator')
    return x


def _gate(g,n):
    stat=g['status'];d=g['direction_diagnostics'];both=g['both']
    require(type(both) is int and 0<=both<=n and sum(stat.values())==2*n
            and g['individual']==sum(v for k,v in stat.items() if k.endswith('.inferred'))
            and stat.get('sustain.inferred',0)==both and stat.get('withdraw.inferred',0)==both+d['withdraw_only'],
            'forecast admission denominator')
    require(d['held_phrases']==n and not d['coverage_established'] and not d['held_templates_exchangeable'],
            'coverage is explicitly unestablished')
    whole=_sign(d['whole_panel_sign'],n);issued=_sign(d['issued_pair_sign'],both)
    require(0<=d['held_radius_misses']<=n and 0<=d['held_group_radius_misses']<=d['held_groups']
            and d['held_group_radius_misses']<=d['held_radius_misses']
            and 0<=d['issued_pair_radius_misses']<=min(both,d['held_radius_misses']), 'radius counts')
    if both:
        require(g['pair_scores'] is not None and g['pair_scores']['correct']==issued['correct']
                and g['pair_scores']['wrong']==issued['wrong'] and g['pair_scores']['refused']==issued['neutral'],
                'pair score consistency')
    else:require(g['pair_scores'] is None,'empty pair denominator')
    return dict(pairs=both,whole=whole,issued=issued,withdraw_only=d['withdraw_only'],
                radius_misses=d['held_radius_misses'],group_misses=d['held_group_radius_misses'],
                radius_miss_issued=d['issued_pair_radius_misses'])


def audit(folder):
    raw={k:(folder/(k+'.json')).read_bytes() for k in ('error','transfer','amplitude')}
    source={k:json.loads(v) for k,v in raw.items()}
    doc=source['error'];trans=source['transfer'];amp=source['amplitude']
    require(doc['development'] is False and doc['conditional_sign'] is False
            and tuple(doc['seeds'])==SEEDS==tuple(r['seed'] for r in trans)
            and tuple(r['capture']['seed'] for r in doc['records'])==SEEDS,
            'fixed terminal donor cohort')
    rows=[]
    for r,t in zip(doc['records'],trans,strict=True):
        p=r['primary'];n=sum(p['count'].values());seed=r['capture']['seed'];spent=n-p['count']['stop']
        require(n==16 and p['extra_reads']==spent and r['capture']['ticks']==640
                and r['capture']['rollback_exact'] is True and t['mesh_sha']==r['capture']['mesh_sha'],
                'fixed physical source summary')
        _near(p['mean_blocks'],8+8*spent/n)
        _near(p['reduction'],1-p['error']/p['matched'])
        _near(p['form_preserving_reduction'],1-p['error']/p['group_matched'])
        slots=p['form_slot_action_counts'];require(len(slots)==2 and all(sum(s.values())==8 for s in slots),'form slots')
        for k in p['count']:require(sum(s.get(k,0) for s in slots)==p['count'][k],'form counts')
        changes=sum(8-max(s.values()) for s in slots)
        require(changes==p['posthoc_minimum_changes_to_form_only'] and (changes==0)==p['form_only_assignment_degenerate']
                and p['group_permutations']==40320 and 1<=p['group_at_least_as_good']<=40320
                and p['pass']==(p['reduction']>=0.05 and spent<=8),'allocation summary')
        if changes==0:require(p['group_at_least_as_good']==40320,'degenerate within-form null')
        base=_gate(r['gate'],n);guards={k:_gate(r[k],n) for k in ('guard','wave19')}
        require(r['gate']['direction_diagnostics']['held_groups']==8,'held group denominator')
        for k,g in guards.items():
            rr=r[k]
            require(g['pairs']<=base['pairs'] and rr['additional_refusals']==base['pairs']-g['pairs']
                    and rr['outside_retained']==g['radius_miss_issued']
                    and rr['inside_retained']+rr['outside_retained']==g['pairs']
                    and g['whole']==base['whole'], 'guard subset and radius')
        require(guards['wave19']['pairs']<=guards['guard']['pairs'],'conservative wider radius')
        s=t['scores'];gain=1-s['segment']['effect_error']/min(s[k]['effect_error'] for k in ('unchanged','mean','nearest'))
        _near(t['relative_gain'],gain);_near(s['unchanged']['roll'],p['error'])
        require(t['pass']==(gain>=.05) and t['folds']==8 and t['unique_queries']==16 and t['restored']==112
                and s['segment']['correct']==s['unchanged']['correct']+t['corrected']-t['lost_correct'],
                'dependent transfer fold denominator')
        rows.append(dict(seed=seed,main_ticks=r['capture']['ticks'],allocation_gate=p['pass'],
            same_depth_gain=p['reduction'],form_preserving_gain=p['form_preserving_reduction'],
            form_only_changes=changes,group_null_at_least_as_good=p['group_at_least_as_good'],
            continued=spent,improved_extensions=p['improved_actual_extensions'],base=base,guards=guards,
            transfer_gain=gain,transfer_gate=t['pass'],transfer_restored=t['restored'],
            transfer_corrected=t['corrected'],transfer_lost_correct=t['lost_correct']))
    require(doc['passed_owners']==sum(r['allocation_gate'] for r in rows),'allocation gate count')
    require(amp['seed']==12901 and amp['original_mesh_sha']==doc['records'][0]['capture']['mesh_sha']
            and amp['new_ticks']==256 and amp['matched_owner_and_cues'] is True and amp['rollback_exact'] is True,
            'amplitude source match')
    amplitude=[]
    for k in ('0.75','1.0','1.25'):
        t=amp['trials'][k];n=sum(t['actions'].values());spent=n-t['actions']['stop']
        require(n==8 and sum(t[j] for j in ('changes_helped','changes_hurt','changes_tied'))==t['changed_action'],
                'amplitude action denominator')
        _near(t['mean_blocks'],8+8*spent/n)
        amplitude.append(dict(scale=float(k),changed=t['changed_action'],helped=t['changes_helped'],hurt=t['changes_hurt'],
            selected_roll=t['pre_gate']['roll'],frozen_action_roll=t['frozen_action_error']))
    return dict(scope='compact donor aggregates arithmetic and consistency audit, no raw frame replay or new native ticks',
        archive_sha256={k:sha256(v).hexdigest() for k,v in raw.items()},rows=rows,amplitude=amplitude,
        donor_reported_ticks=sum(r['main_ticks'] for r in rows)+amp['new_ticks'],
        native_replayed_by_audit=False,calibration_coverage_established=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,default=Path(__file__).parent/'mesh_evidence')
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.folder),indent=2,sort_keys=True,allow_nan=False)+'\n')


if __name__=='__main__':main()
