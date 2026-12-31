"""Independent audit of actual shortened/replayed prefix; full arm is a comparator only."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from ..y395.audit import evaluate as full_audit
from ..y397 import verify as sealed
from ..y410.latch import fit,decide
from ..y381.receipt import unpack
SEEDS=(25601,25603,25607);MODES=('cal_keyed','cal_sham','cal_wrong','cal_zero')

def check_prefix(r,full,plan,stale,amplitudes):
    n=len(r['rows']);assert 1<=n<=8 and r['rows']==full['rows'][:n]
    for k in ('source','context','mode','snapshot','resolved','drive_source','drive','cue','ids','cue_input','input','configured_mass'):assert r[k]==full[k]
    assert r['kind']==('stale' if stale else 'early')
    key=r['resolved']['key'][5];has_drive=r['drive_source']==key and r['drive'] is not None
    calculated=None;last=None
    for t in range(1,n+1):
        available=r['rows'][:t-1 if stale else t]
        if available:
            last=decide(available,plan)
            if last['winner']==key and has_drive:
                calculated=dict(actual_tick=t,observed_tick=last['tick'],candidate=last['winner'],previous_active_tick=last['previous_active_tick'],stale=stale)
                break
    assert calculated==r['stop'] and last==r['decision']
    if calculated is None:assert n==8
    else:
        assert n==calculated['actual_tick'] and calculated['observed_tick']==n-int(stale)
        for tick in (calculated['observed_tick'],calculated['previous_active_tick']):
            row=r['rows'][tick-1];assert row['current_events']>0 and sum(len(r['drive'][i])*amplitudes[i] for i in row['active'])>0

    first=next((i for i,z in enumerate(r['rows']) if z['current_events']>0),None);assert r['first']==first and first==full['first']
    mass=0. if r['drive'] is None else sum(sum(len(r['drive'][i])*amplitudes[i] for i in z['active']) for z in r['rows']);assert abs(mass-r['delivered_mass'])<1e-8
    spikes=sum(int(unpack(z['lanes']['spikes']).sum()) for z in r['rows']);full_spikes=sum(int(unpack(z['lanes']['spikes']).sum()) for z in full['rows'])
    return dict(source=r['source'],mode=r['mode'],executed_ticks=n,executed_spikes=spikes,full_spikes=full_spikes,stop=calculated is not None,decision=calculated,blind_winner=None if last is None else last['winner'],blind_route_agrees=last is not None and last['winner']==key,delivered_source_agrees=has_drive,full_prefix_exact=True)

def evaluate(doc,sha):
    c=doc['capture'];m=c['manifest'];ar=c['arms']['factor'];seed=m['seed'];assert seed in SEEDS and m['protocol']=='Y411-live-latch-v1' and c['rollback_exact'] and c['no_native_training']
    # Reuse the unchanged Y395 full-window qualification on the actual full
    # subexperiment only. Its tick scope is 1296, regardless of extra arms.
    full_c=dict(c,physical_ticks=1296);subdoc=dict(doc,capture=full_c)
    result=full_audit(subdoc)
    _,ticks,ctxs,prefix=sealed.STAGES['y395'];sealed.STAGES['y395']=(SEEDS,ticks,ctxs,prefix)
    strict=sealed.verify(subdoc,'y395',sha,replay_local=True)
    s=ar['probe_subjects'];table={(r['source'],r['mode']):r for r in ar['read']};protos={r['source']:r['rows'] for r in ar['prototypes'] if r['mode']=='cal_keyed'};assert set(protos)==set(s)
    plan=fit(protos);out={};actual=1296
    for name in ('early','stale'):
        rows=ar[name];assert len(rows)==len(s)*len(MODES);seen=set();summary={}
        for r in rows:
            k=(r['source'],r['mode']);assert k not in seen and k[0] in s and k[1] in MODES;seen.add(k)
            x=check_prefix(r,table[k],plan,name=='stale',m['amplitudes']);summary.setdefault(k[1],[]).append(x);actual+=x['executed_ticks']
        out[name]={mode:dict(attempts=len(v),stops=sum(x['stop'] for x in v),blind_route_agrees=sum(x['blind_route_agrees'] for x in v),blind_wrong=sum(x['blind_winner'] is not None and not x['blind_route_agrees'] for x in v),actual_ticks=sum(x['executed_ticks'] for x in v),actual_spikes=sum(x['executed_spikes'] for x in v),full_spikes=sum(x['full_spikes'] for x in v),rows=v) for mode,v in summary.items()}
    assert actual==c['physical_ticks']
    return dict(seed=seed,physical_ticks=actual,full_subexperiment=result,full_strict_local=strict,live=out,full_prefix_exact=True,all_early_states_restored=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();rows=[]
 for x in a.paths:
    raw=x.read_bytes();rows.append(evaluate(json.loads(raw),hashlib.sha256(raw).hexdigest()))
 a.out.write_text(json.dumps(rows,sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
