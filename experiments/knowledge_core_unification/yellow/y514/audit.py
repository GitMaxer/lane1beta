"""Independent actual Y514 action-dependent reliability g and branch receipt audit, no native owner/ticks."""
import argparse,json,math,itertools
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
from types import SimpleNamespace
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,audit as route_audit,unpack,digest,event_pair,compare_strict as branch_compare
from experiments.knowledge_core_unification.yellow.y501.tonic import verify,after_local,admit_current,compare_strict as tonic_compare,units,BASE,Q

def req(c,why):
 if not c:raise ValueError(why)
def eq(a,b):return digest(a)==digest(b)
class CarrierPolicy:
 identity=sha256(b'Y503 fixed always-attempt current pre-safe positive branch batches; event after only; no source or passive forecast').hexdigest()
 def predict(self,row):
  safe=row['pre']['safe'];return dict(status='fixed_carrier' if safe else 'chemical_refusal',score=1. if safe else 0.,accepted=safe)

def tree_pin(t):
 h=sha256()
 for k in ('w_syn','mask','cascade'):
  a=unpack(t[k]);h.update(str((a.shape,a.dtype.str)).encode());h.update(a.tobytes())
 h.update(str((t['d'],t['k'],t['enable_deep_7level'])).encode());return h.hexdigest()
def inverse(t,row):
 # Independent implementation from archived actual physical tree coefficients.
 before=unpack(row['prior_v'])[0].astype('f8');after=unpack(row['branch_v'])[0].astype('f8');base=unpack(row['raw_input'])[0].astype('f8');dt=float(row['dt']);a=-np.expm1(-dt/10.);n=(after-(1-a)*before+70*a)/(60*a)
 if not np.isfinite(n).all() or np.max(np.ptp(n,axis=0))>1e-4:raise ValueError('native branch assumption')
 n=n.mean(0)
 if t['enable_deep_7level'] and t['k']>=5:
  c=unpack(t['cascade']).astype('f8');l=np.linalg.solve(c,n)
  if np.max(abs(l))>=.999:raise ValueError('saturated cascade')
  n=np.arctanh(l)
 w=unpack(t['w_syn']).astype('f8');m=unpack(t['mask']);return n-(w*(np.arange(t['k'])[:,None]==m))@base

def strict_compare(a,b):
 ba=branch_compare({'rows':[x['receipt'] for x in a['records']]},{'rows':[x['receipt'] for x in b['records']]});ba['physical_window_match']=a['physical_ticks']==b['physical_ticks'];local={}
 for name,r in [('a',a),('b',b)]:
  d={}
  for row in r['records']:
   t=row['receipt']['decision']['tick']
   for z,l in enumerate(row['local_rows']):
    if l is None or l.get('plan') is None or l.get('after') is None:continue
    v=row['receipt']['deliveries'][z];d[(t,z)]=dict(plan=l['plan'],local=l['after'],branch_base_sha=v['base']['sha'],branch_dose=v['mass'])
  local[name]=d
 common=sorted(set(local['a'])&set(local['b']));t=tonic_compare([local['a'][i] for i in common],[local['b'][i] for i in common]);t['missing_peer_calls']=len(set(local['a'])^set(local['b']));t['all_local_calls_matched']=t['strict'] and not t['missing_peer_calls'];return dict(branch=ba,tonic=t,strict=bool(ba['strict'] and ba['physical_window_match'] and t['all_local_calls_matched']))

from experiments.knowledge_core_unification.yellow.y512.policy import Gate,adapt,HISTORY_SHA,PASSIVE_SHA
from experiments.knowledge_core_unification.yellow.y485.online import begin,propose,deliver,transition
from experiments.knowledge_core_unification.yellow.y509.budget import certify,verify as proof_verify
from experiments.knowledge_core_unification.yellow.y513.reliability import init as init_g
from experiments.knowledge_core_unification.yellow.y514.gate import propose as gpropose,observe as gobserve

def run(path,history,passive):
 raw=Path(path).read_bytes();doc=json.loads(raw);seed=doc['seed'];req(doc['status']=='complete' and seed in (28151,28153,28157) and len(doc['attempts'])==4,'complete actual attempt owner');pols={'history':Gate('history',history,passive)};req(doc['policy_pins']=={k:v.identity for k,v in pols.items()} and doc['seal_pins']==[HISTORY_SHA,PASSIVE_SHA],'fixed immutable policy pins');cs=tuple(SimpleNamespace(**c) for c in doc['codecs']);trees=doc['trees']
 for c,t in zip(cs,trees):
  req(tree_pin(t)==t['tree_sha']==c.tree_sha,'actual tree weight/map pin');req(digest([c.positions,c.actual_branches,c.electrodes,c.gains,c.width,c.physical_k,c.k,c.tree_sha])==c.map_sha,'actual sparse map SHA');w=unpack(t['w_syn']);m=unpack(t['mask']);req(all(int(m[e])==b and float(w[b,e])==g for b,e,g in zip(c.actual_branches,c.electrodes,c.gains)),'existing native positive electrode gains')
 w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);out=[];totalroute=totaltail=0;warm=doc['warmup'];req(len(warm)==8,'actual warmup');start=warm[-1]['tick'];req([f['tick'] for f in warm]==list(range(start-7,start+1)),'warmup clocks');wh=[list(event_pair(f,f['tick'])) for f in warm]
 for i,a in enumerate(doc['attempts']):
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f'held-{i}','patient'));p=q.validate(m);h=p.h().reshape(2,128);req(p.h_sha==a['field_sha'] and p.source_pin==a['source_pin'],'fresh actual HKB source field pin');bps={k:make_plan(h,cs,packet_pin=p.source_pin,policy_pin=v.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5) for k,v in pols.items()};req(eq({k:asdict(v) for k,v in bps.items()},a['plans']),'both fixed plan reconstruction');arms={};baseline=None;req(set(a['arms'])=={'frozen_stock','frozen','adaptive','lag'},'all four fixed arms')
  for mode,r in a['arms'].items():
   key='history';pol=pols[key];bp=bps[key];req(r['mode']==mode and r['h_unchanged'] and r['start']==[start,start],'actual arm source invariant');baseline=r['baseline'] if baseline is None else baseline;req(r['baseline']==baseline,'same rollback baseline')
   spent=0;counts=dict(branch_calls=0,local_calls=0,local_plan=0,local_predictor_refusal=0,active_planned=0,sham_planned=0,stock_existing=0,local_mask_mismatch=0,actual_tonic_nonzero=0,actual_local_spikes=0,current_event=0,branch_readbacks=0,admitted=0);readback_error=0.;v=np.zeros((2,128),float);seen=np.zeros((2,128),bool);hist=wh.copy();state=begin(bp,start);earliest=None;proposals=event_proposals=0;gstate=init_g('frozen' if mode=='frozen_stock' else mode,start);gupdates=0;g_declines=0;g_weights_changes=0;last_weights=None
   for irow,row in enumerate(r['records']):
    rec=row['receipt'];tick=rec['decision']['tick'];req(tick==r['start'][0]+irow+1 and row['pre']['clock']==[tick-1,tick-1] and row['pre']['history']==hist[-8:] and row['pre']['slot']==irow%8,'current pre carrier clock and causal actual history');ev=event_pair(rec['frame'],tick);req(list(ev)==rec['events'],'actual current own spike+Mesh');hist.append(list(ev));local_spend_calls=[];proposals+=sum(j is not None for j in rec['decision']['batches']);event_proposals+=sum(j is not None and ev[z] for z,j in enumerate(rec['decision']['batches']))
    for z,b in enumerate(rec['decision']['batches']):
     rawrow=row['branch_rows'][z];d=rec['deliveries'][z];l=row['local_rows'][z];measured=row['measured_branch'][z];admission=row['local_admission'][z]
     if rawrow is not None:
      req(d is not None and rawrow['tick']==[tick,tick] and np.array_equal(unpack(rawrow['raw_input']),unpack(d['base'])),'actual current base and branch clock');counts['branch_calls']+=1
     if l is not None:
      counts['local_calls']+=1;req(d is not None and np.any(unpack(d['realized'])>0) and l['tick']==[tick,tick],'actual local call only after delivered own branch')
      if l['plan'] is None:counts['local_predictor_refusal']+=1
      else:
       tp=l['plan'];after=l['after'];verify(tp);req(tp['chem']==l['actual_chem'] and tp['tick']==tick and tp['zone']==z ,'current local exact chemistry/clock pin');req(np.all(unpack(l['inputs']['args'][3])==BASE),'actual stock tonic before local proposal')
       u=unpack(l['actual_tonic_arg']).reshape(-1).astype('f4');s=unpack(l['native_s']).reshape(-1)>0;g=unpack(l['native_v_s_pre_reset']).reshape(-1).astype('f4')-unpack(l['native_theta_eff']).reshape(-1).astype('f4');local=after_local(tp,u,s,g);req(eq(local,after),'actual local output and dose replay');local_spend_calls.append((tp['spent_before_units'],local['actual_extra_units']));counts['local_plan']+=1;counts['active_planned']+=tp['status']=='active_planned';counts['sham_planned']+=tp['status']=='sham_planned';counts['stock_existing']+=tp['reason']=='stock_existing_spikes';counts['local_mask_mismatch']+=not after['mask_exact'];counts['actual_tonic_nonzero']+=after['actual_extra_units']>0;counts['actual_local_spikes']+=after['actual_count']
     if d is not None and np.any(unpack(d['realized'])>0):
      try:inv=inverse(trees[z],rawrow)[list(cs[z].actual_branches)];req(measured is not None,'missing measured branch inverse');error=float(np.max(abs(inv-np.asarray(measured))));req(error<=1e-12,'independent branch inverse mismatch');readback_error=max(readback_error,error);counts['branch_readbacks']+=1
      except ValueError as ex:
       req('readback_refusal' in rawrow and measured is None,'unaccounted branch inverse failure');inv=None
      counts['current_event']+=ev[z]
      if l is not None and l['plan'] is not None:
       expected=(unpack(d['realized'])[list(cs[z].electrodes)].astype('f8')*np.asarray(cs[z].gains)).tolist();qual=admit_current(l['plan'],l['after'],rec['frame'],branch_observed=measured,branch_expected=expected,branch_tol=bp.branch_tol);req(eq(qual,admission),'actual branch+local admission replay');req(eq(rec['readback'][z],measured if qual['status']=='current_event_branch_qualified' else None),'actual readback gate');counts['admitted']+=qual['status']=='current_event_branch_qualified'
     if rec['qualified'][z] and mode!='no_drive':
      req(b is not None and rec['readback'][z] is not None,'actual qualified branch observation only');ba=bp.batches[z][b]
      for pos,j in zip(ba.positions,ba.branches,strict=True):req(not seen[z,pos],'unique admitted field support');v[z,pos]=rec['readback'][z][j]/bp.scale;seen[z,pos]=True
    # Current column execution order may differ from zone index. Infer only
    # from independently recorded before-spend and actual extra units; zero
    # later calls may share a prefix. Never reassign local labels or chemistry.
    feasible=[]
    for order in itertools.permutations(local_spend_calls):
     vspent=spent;ok=True
     for prior,n in order:
      if prior!=vspent:ok=False;break
      vspent+=n
     if ok:feasible.append(vspent)
    req(feasible and set(feasible)=={row['tonic_spent_units']},'actual cumulative tonic spend and some exact current call order');spent=row['tonic_spent_units']
    decision=gpropose(bp,state,pol,row['pre'],gstate,tick=state.next_tick);req(eq(decision,rec['decision']),'sealed past-history current decision replay');ds=[None if d is None else deliver(decision['targets'][z],unpack(d['base']),adjust=allocate) for z,d in enumerate(rec['deliveries'])];req(eq(ds,rec['deliveries']),'own current base dose replay');state,rp=transition(bp,state,decision,ds,rec['frame'],rec['readback']);req(eq(rp,rec),'actual current physical receipt replay');gstate,grec=gobserve(gstate,decision,rec);req(eq(grec,row['g_update']),'exact paid current g-learning receipt');gupdates+=sum(v['learned_label'] is not None for v in grec['events']);g_declines+=sum(e and not a for e,a in zip(decision['g']['eligible'],decision['g']['allow']));gw=decision['g']['weights'];g_weights_changes+=int(last_weights is not None and gw!=last_weights);last_weights=gw
    if mode!='no_drive' and state.status=='running':
     proof=certify([[b.mass for b in z] for z in bp.batches],state.cursor,state.spent,bp.budget)
     if proof['status']=='terminal_budget_refusal' and earliest is None:earliest=(irow+1,proof)
   replay=dict(status=state.status,route_ticks=state.index,chain=state.chain,next_tick=state.next_tick);req(eq(asdict(gstate),r['g_final']) and gupdates==r['g_updates'],'exact final adaptive g controller and update count')
   if r['terminal'] is not None:req(earliest is not None and earliest[0]==state.index and proof_verify(r['terminal']) and eq(earliest[1],r['terminal']) and r['status']=='terminal_budget_refusal','exact terminal current prefix certificate')
   else:req(earliest is None,'no skipped certified terminal')
   req(replay['status']==r['route_status'] and replay['route_ticks']==r['route_ticks'] and replay['chain']==r['chain'] and spent==r['tonic_spent_units'],'terminal route and tonic spend replay');req(r['physical_ticks']==r['route_ticks']+r['tail_ticks'] and len(r['tail'])==r['tail_ticks']<=7 and [f['tick'] for f in r['tail']]==list(range(replay['next_tick'],replay['next_tick']+r['tail_ticks'])),'actual tail clock count');field=None
   if mode!='no_drive':
    er=float(np.max(abs(v-h)));ok=bool(r['status']=='support_complete' and np.array_equal(seen,h>0) and er<=1e-4);f=r['field'];req(f['status']==('qualified_support_assisted' if ok else 'refused') and f['max_error']==er and f['observed_positive']==int(seen.sum()) and f['required_positive']==int((h>0).sum()) and ((not ok and f['values'] is None) or (ok and np.array_equal(v,np.asarray(f['values'])))),'independent actual field exact');field=dict(qualified=ok,max_error=er,observed=int(seen.sum()),required=int((h>0).sum()))
   totalroute+=r['route_ticks'];totaltail+=r['tail_ticks'];arms[mode]=dict(status=r['status'],route_ticks=r['route_ticks'],tail_ticks=r['tail_ticks'],tonic_spent_units=spent,branch_inverse_error=readback_error,counts=counts,field=field,proposals=proposals,actual_event_proposals=event_proposals,physical_ticks=r['physical_ticks'],terminal_sha=r['terminal']['sha'] if r['terminal'] is not None else None,g_updates=gupdates,g_declines=g_declines,g_weights_changes=g_weights_changes)
  sf=strict_compare(a['arms']['adaptive'],a['arms']['frozen']);sl=strict_compare(a['arms']['adaptive'],a['arms']['lag']);req(eq(sf,a['adaptive_frozen']) and eq(sl,a['adaptive_lag']),'independent all-attempt strict g/tonic/branch comparisons');out.append(dict(source=i,field_sha=p.h_sha,arms=arms,adaptive_frozen=sf,adaptive_lag=sl))

 req(doc['physical_ticks']==totalroute+totaltail+8+(20 if doc['trained'] else 0),'all physical ticks account once')
 return dict(seed=seed,archive_sha=sha256(raw).hexdigest(),physical_ticks=doc['physical_ticks'],route_ticks=totalroute,tail_ticks=totaltail,attempts=out)
def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--history',type=Path,required=True);p.add_argument('--passive',type=Path,required=True);a=p.parse_args();d=run(a.archive,a.history,a.passive);a.out.write_text(json.dumps(d,indent=2));print(d['seed'],[(x['source'],[(m,r['status'],r['field']['qualified'] if r['field'] else None,r['tonic_spent_units']) for m,r in x['arms'].items()],x['adaptive_frozen']['strict']) for x in d['attempts']])
if __name__=='__main__':main()
