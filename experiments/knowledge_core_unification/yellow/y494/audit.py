"""Independent read-only Y494 replay against actual qualified HKB field.
No native owner construction, no fresh ticks, no code/branch writes.
"""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
from types import SimpleNamespace
from collections import Counter
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,audit,compare_strict,digest,unpack,event_pair,exact_sum,unpair
from experiments.knowledge_core_unification.yellow.y483.adapter import pre_features
from experiments.knowledge_core_unification.yellow.y493.live import load_live,audit_live,BASE_SHA,CHOICES_SHA
from experiments.knowledge_core_unification.yellow.y485.online import audit_trailing
from .run import SEEDS,CONTROLS

def req(c,why):
 if not c:raise ValueError(why)
def eq(a,b):return digest(a)==digest(b)
def source_memory(seed):return Memory.acquire(world(seed+20000,12).body,('sense',),width=256,seed=seed)

def run(path,base_path,seal_path):
 raw=Path(path).read_bytes();doc=json.loads(raw);seed=doc['seed'];req(doc['status']=='complete' and seed in SEEDS and len(doc['attempts'])==4,'complete expected native owner only');req(sha256(Path(base_path).read_bytes()).hexdigest()==doc['base_sha']==BASE_SHA and sha256(Path(seal_path).read_bytes()).hexdigest()==doc['seal_sha']==CHOICES_SHA,'sealed exact policy sources');codecs=tuple(SimpleNamespace(**c) for c in doc['codecs'])
 for c in codecs:
  req(c.map_sha==digest([c.positions,c.actual_branches,c.electrodes,c.gains,c.width,c.physical_k,c.k,c.tree_sha]),'sparse map metadata SHA');req(len(c.actual_branches)==c.k and len(set(c.actual_branches))==c.k and all(0<=j<c.physical_k for j in c.actual_branches),'real positive branch indices')
 m=source_memory(seed);warm=doc['warmup'];req(len(warm)==8,'warmup count');warmticks=[f['tick'] for f in warm];req(warmticks==list(range(warmticks[0],warmticks[0]+8)),'warmup clock');warmhist=[list(event_pair(f,f['tick'])) for f in warm];out=[];totalroute=totaltail=0
 for i,a in enumerate(doc['attempts']):
  req(a['source']==i and set(a['policies'])==set(CONTROLS),'all four sources/all policies');qp=QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient'));packet=qp.validate(m);h=packet.h().reshape(2,128);req(packet.h_sha==a['field_sha'] and packet.source_pin==a['source_pin'],'fresh independent exact HKB packet field/source pin');oo=dict(source=i,field_sha=packet.h_sha,source_pin=packet.source_pin,policies={});out.append(oo)
  for control,trial in a['policies'].items():
   req(set(trial['arms'])=={'correct','sham'},'actual correct/sham control arms')
   def fresh():return load_live(base_path,seal_path,score_mode='voltage',control=control,owner=seed,start_tick=warmticks[-1])
   pol=fresh();p=make_plan(h,codecs,packet_pin=packet.source_pin,policy_pin=pol.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5);req(eq(asdict(p),trial['plan']),'independent plan reconstruction')
   armout={};replayed={};baseline=None
   for mode,r in trial['arms'].items():
    req(r['mode']==mode and r['start']==[warmticks[-1],warmticks[-1]],'same owner baseline clocks');baseline=r['baseline'] if baseline is None else baseline;req(r['baseline']==baseline,'same baseline hash all three arms');hist=warmhist.copy();v=np.zeros((2,128),dtype='f8');seen=np.zeros((2,128),bool);rawcalls=readbacks=events=qualified=delivered=local_predicted=local_qualified=bootstrap_predicted=0;max_branch_error=0.;false_predicted=0;pre_predicted=0;dose_strata=[dict(zero=Counter(),nonzero=Counter(),missing=Counter()) for _ in range(2)];tick_strata=dict(zero=Counter(),nonzero=Counter(),missing=Counter())
    for row in r['records']:
     rec=row['receipt'];tick=rec['decision']['tick'];pre=row['pre'];req(pre['clock']==[tick-1,tick-1] and pre['history']==hist[-8:],'actual pre clock/history continuity');ev=event_pair(rec['frame'],tick);req(list(ev)==rec['events'],'actual current spike+Mesh label');hist.append(list(ev));events+=sum(ev)
     deliveries=rec['deliveries'];outcomes=['missing' if d is None else ('nonzero' if np.any(unpack(d['realized'])>0) else 'zero') for d in deliveries];tk='nonzero' if 'nonzero' in outcomes else ('missing' if 'missing' in outcomes else 'zero');tc=tick_strata[tk];tc['ticks']+=1;tc['events']+=sum(ev);tc['accepted']+=sum(z['accepted'] for z in rec['decision']['pred']);tc['proposed']+=sum(b is not None for b in rec['decision']['batches']);tc['qualified']+=sum(rec['qualified']);tc['updates']+=len(row['g_update']['updates']);tc['envelope_changes']+=sum(u['envelope_changed'] for u in row['g_update']['updates'])
     for z,category in enumerate(outcomes):
      g=dose_strata[z][category];u=row['g_update']['updates'][z];g['zone_ticks']+=1;g['events']+=int(ev[z]);g['accepted']+=int(rec['decision']['pred'][z]['accepted']);g['proposed']+=int(rec['decision']['batches'][z] is not None);g['qualified']+=int(rec['qualified'][z]);g['updates']+=1;g['envelope_changes']+=int(u['envelope_changed']);g['learn_positive']+=int(u['update']['learn_label']);g['safe_updates']+=int(rec['decision']['pred'][z]['status'] not in ('chemical_refusal','out_of_fit_domain'))
     for z,b in enumerate(rec['decision']['batches']):
      rawrow=row['branch_rows'][z];d=rec['deliveries'][z];req((rawrow is None)==(d is None),'missing actual native base explicit')
      if rawrow is not None:
       req(rawrow['tick']==[tick,tick] and np.array_equal(unpack(rawrow['raw_input']),unpack(d['base'])),'raw current base exact and same tick');pr=unpack(rawrow['prior_v']);po=unpack(rawrow['branch_v']);req(pr.shape==po.shape and pr.shape[-1]==codecs[z].physical_k and math.isfinite(rawrow['dt']) and rawrow['dt']>0,'raw actual prior/post physical tensors');rawcalls+=1
       u=unpack(d['configured']);actual=unpack(d['realized']);req(np.array_equal((unpack(d['base']).reshape(u.shape)+u)-unpack(d['base']).reshape(u.shape),actual) and np.array_equal(u,actual),'actual configured realized exact');delivered+=int(np.any(actual>0))
      if b is not None:
       pre_predicted+=1;false_predicted+=int(not ev[z]);local_predicted+=int(rec['decision']['pred'][z]['learning_phase']=='local');bootstrap_predicted+=int(rec['decision']['pred'][z]['learning_phase']=='bootstrap');local_qualified+=int(rec['qualified'][z] and rec['decision']['pred'][z]['learning_phase']=='local')
      rb=rec['readback'][z]
      if rb is not None:
       req(d is not None,'readback has actual base');actual=unpack(d['realized']);expected=actual[list(codecs[z].electrodes)].astype('f8')*np.asarray(codecs[z].gains);obs=np.asarray(rb);req(obs.shape==expected.shape and np.isfinite(obs).all(),'readback shape/finite');max_branch_error=max(max_branch_error,float(np.max(abs(obs-expected))));readbacks+=1
      if rec['qualified'][z]:
       qualified+=1
       if mode!='stock_shadow':
        req(b is not None and rb is not None and ev[z],'qualified same-tick observation only');ba=p.batches[z][b]
        for pos,j in zip(ba.positions,ba.branches,strict=True):req(not seen[z,pos],'unique admitted field support');v[z,pos]=rb[j]/p.scale;seen[z,pos]=True
    # Canonical JSON replay invokes independent exact current own-base allocator.
    replay=audit_live(p,fresh(),r['start'][0],mode,r['records'],pre_adapter=pre_features,adjust=allocate);replayed[mode]=replay;req(replay['status']==r['status'] and replay['route_ticks']==r['route_ticks'] and list(replay['cursor'])==r['cursor'] and list(replay['spent'])==r['spent'] and replay['chain']==r['chain'],'terminal replay exact')
    tail=r['tail'];req(audit_trailing(replay,tail)['physical_ticks']==r['physical_ticks'],'verified zero-dose actual tail');req(replay['g_receipt_sha']==r['g_receipt_sha'] and eq(replay['g_final_state'],r['g_final_state']) and replay['g_envelope_changes']==r['g_envelope_changes'] and replay['g_updates']==r['g_updates'] and r['h_unchanged'],'actual g and h receipt')
    req(r['final_clocks']==[r['start'][0]+r['physical_ticks']]*2,'native final clocks');totalroute+=r['route_ticks'];totaltail+=r['tail_ticks'];field=None
    if mode!='stock_shadow':
     er=float(np.max(abs(v-h)));positive=h>0;ok=bool(replay['status']=='support_complete' and np.array_equal(seen,positive) and er<=1e-4);f=r['field'];req(f['status']==('qualified_support_assisted' if ok else 'refused') and f['observed_positive']==int(seen.sum()) and f['required_positive']==int(positive.sum()) and f['declared_structural_zeros']==int((~positive).sum()) and er==f['max_error'],'independent field receipt exact');req((f['values'] is None and not ok) or (ok and np.array_equal(v,np.asarray(f['values']))),'qualified field payload exact');field=dict(qualified=ok,max_error=er,observed=int(seen.sum()),required=int(positive.sum()),field_sha=sha256(v.tobytes()).hexdigest())
    else:req('field' not in r,'stock shadow no factual field')
    armout[mode]=dict(status=r['status'],route_ticks=r['route_ticks'],tail_ticks=r['tail_ticks'],physical_ticks=r['physical_ticks'],raw_dendrite_calls=rawcalls,readbacks=readbacks,max_branch_residual=max_branch_error,actual_events=events,predicted_batches=pre_predicted,prediction_without_event=false_predicted,delivered_batches=delivered,qualified_batches=qualified,spent=r['spent'],field=field,chain=r['chain'],g_updates=r['g_updates'],g_envelope_changes=r['g_envelope_changes'],local_predicted=local_predicted,local_qualified=local_qualified,bootstrap_predicted=bootstrap_predicted,end_sha=r['end_sha'],end_rng=r['end_rng'],zone_dose_strata=[{k:dict(v) for k,v in z.items()} for z in dose_strata],tick_dose_strata={k:dict(v) for k,v in tick_strata.items()})
   strict=compare_strict(replayed['correct'],replayed['sham']);strict['physical_window_match']=trial['arms']['correct']['physical_ticks']==trial['arms']['sham']['physical_ticks'];req(eq(strict,trial['strict']),'strict corrected vs sham all-attempt replay exact');oo['policies'][control]=dict(plan_sha=p.identity,arms=armout,strict=strict)
  # Compare adaptive vs frozen policy outcomes as all-attempt, not
  # matched physiological causal activation if schedule diverges.
  comparisons={}
  for mode in ('correct','sham'):
   ar=a['policies']['adaptive']['arms'][mode];fr=a['policies']['frozen']['arms'][mode];sh=a['policies']['shuffle']['arms'][mode]
   def compare(r,s):
    p=[(x,y) for a,b in zip(r['records'],s['records']) for x,y in zip(a['receipt']['decision']['pred'],b['receipt']['decision']['pred'])]
    return dict(shared_ticks=min(r['route_ticks'],s['route_ticks']),same_horizon=r['route_ticks']==s['route_ticks'],same_physical_window=r['physical_ticks']==s['physical_ticks'],accept_diff=sum(x['accepted']!=y['accepted'] for x,y in p),threshold_diff=sum(x['threshold']!=y['threshold'] for x,y in p),same_batch_schedule=[a['receipt']['decision']['batches'] for a in r['records']]==[a['receipt']['decision']['batches'] for a in s['records']],same_field_status=r['field']['status']==s['field']['status'])
   comparisons[mode]=dict(adaptive_vs_frozen=compare(ar,fr),adaptive_vs_shuffle=compare(ar,sh))
  oo['cross_policy']=comparisons
 req(doc['physical_ticks']==totalroute+totaltail+8+(20 if doc['trained'] else 0),'physical total with warmup and prior teaching')
 return dict(seed=seed,archive_sha=sha256(raw).hexdigest(),status='complete',scope='independent offline raw current receipt, packet reconstruction, canonical replay; no new native ticks',route_ticks=totalroute,tail_ticks=totaltail,physical_ticks=doc['physical_ticks'],tail_boundary='independent actual trailing frame clocks/events and zero physical addition verified',attempts=out)

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--seal',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.archive,a.base,a.seal);a.out.write_text(json.dumps(d,indent=2,allow_nan=False));print(d['seed'],d['physical_ticks'],flush=True)
if __name__=='__main__':main()
