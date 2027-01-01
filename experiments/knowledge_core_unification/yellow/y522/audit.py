"""Independent actual Y503 raw receipt audit: no native owner/ticks."""
import argparse,json,math
from fractions import Fraction
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
from types import SimpleNamespace
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from experiments.knowledge_core_unification.yellow.y485.online import make_plan,begin,propose,deliver,transition,unpack,digest,event_pair,compare_strict as branch_compare
from experiments.knowledge_core_unification.yellow.y501.tonic import verify,after_local,admit_current,compare_strict as tonic_compare,units,BASE,Q

def req(c,why):
 if not c:raise ValueError(why)
def eq(a,b):return digest(a)==digest(b)
class CarrierPolicy:
 identity=sha256(b'Y522 transactional action-conditioned current pre-safe batches; fixed subset order and exact selected shadow parity').hexdigest()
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


def run(path):
 raw=Path(path).read_bytes();doc=json.loads(raw);seed=doc['seed'];req(doc['status']=='complete' and seed in (28221,28223,28227) and len(doc['attempts'])==2,'complete actual attempt owner');pol=CarrierPolicy();req(doc['policy_pins']['fixed']==pol.identity,'fixed source-neutral branch policy');cs=tuple(SimpleNamespace(**c) for c in doc['codecs']);trees=doc['trees']
 for c,t in zip(cs,trees):
  req(tree_pin(t)==t['tree_sha']==c.tree_sha,'actual tree weight/map pin');req(digest([c.positions,c.actual_branches,c.electrodes,c.gains,c.width,c.physical_k,c.k,c.tree_sha])==c.map_sha,'actual sparse map SHA');w=unpack(t['w_syn']);m=unpack(t['mask']);req(all(int(m[e])==b and float(w[b,e])==g for b,e,g in zip(c.actual_branches,c.electrodes,c.gains)),'existing native positive electrode gains')
 from experiments.knowledge_core_unification.yellow.y459.capture import fixture
 w,m,sources,_,_=fixture(seed);out=[];totalroute=totalpreview=0
 for a in doc['attempts']:
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',a['source_name'],'patient'));p=q.validate(m);h=p.h().reshape(2,128);req(p.h_sha==a['field_sha'] and p.source_pin==a['source_pin'],'fresh actual HKB source field pin');bp=make_plan(h,cs,packet_pin=p.source_pin,policy_pin=pol.identity,dose=.9,budget_multiple=2.,max_ticks=64,branch_tol=2e-5);req(eq(asdict(bp),a['plans']['fixed']),'fixed plan reconstruction');arms={}
  for mode,r in a['arms'].items():
   req(r['mode']==mode and r['h_unchanged'] and r['baseline']==a['arms']['always_stock']['baseline'] and r['start']==doc['D_clock'],'actual source, rollback baseline');state=begin(bp,r['start'][0]);spent=0;preview=selected=0;readback_error=0.;v=np.zeros((2,128),float);seen=np.zeros((2,128),bool);local_calls=nonzero=0
   for idx,row in enumerate(r['records']):
    tick=state.next_tick;req(all(v['chem']['tick']==tick-1 for v in row['pre']),'current pre carrier clock');mode0='sham' if mode=='preview_reverse' else 'correct'
    for z,pre in enumerate(row['pre']):
     ch=pre['chem'];req(pre['zone']==z and pre['safe']==(ch['phase']=='awake' and min(ch['atp'])>=.25 and max(*ch['ado'],ch['global_ado'])<=.75),'independent current chemical gate')
    req(len(row['pre_sha'])==len(row['pre_rng'])==64 and ((mode=='always_stock' and row['snapshot_sha'] is None) or (mode!='always_stock' and len(row['snapshot_sha'])==64)),'current transaction pins')
    eligible=tuple(z for z in range(2) if row['pre'][z]['safe'] and state.cursor[z]<len(bp.batches[z]))
    def choice(ss):
     return propose(bp,state,pol,[dict(v,safe=v['safe'] and z in ss) for z,v in enumerate(row['pre'])],tick=tick,mode=mode0)
    def audit_raw(raw,decision):
     nonlocal readback_error,local_calls,nonzero
     rec=raw['receipt'];req(eq(decision,rec['decision']),'before-current subset proposal');ev=event_pair(rec['frame'],tick);req(list(ev)==rec['events'],'actual current own spike+Mesh');cost=spent;charges=[]
     for z,b in enumerate(decision['batches']):
      d=rec['deliveries'][z];l=raw['local_rows'][z];br=raw['branch_rows'][z];measured=raw['measured_branch'][z]
      if d is not None:
       req(br is not None and br['tick']==[tick,tick] and np.array_equal(unpack(br['raw_input']),unpack(d['base'])),'actual current base and branch clock')
       req(eq(deliver(decision['targets'][z],unpack(d['base']),adjust=allocate),d),'current exact base dose replay')
      if l is not None and l['plan'] is not None:
       tp=l['plan'];verify(tp);req(tp['chem']==l['actual_chem'] and tp['tick']==tick and tp['zone']==z,'current local exact chemistry/clock/budget pin');req(np.all(unpack(l['inputs']['args'][3])==BASE),'actual stock tonic before local proposal')
       u=unpack(l['actual_tonic_arg']).reshape(-1).astype('f4');s=unpack(l['native_s']).reshape(-1)>0;g=unpack(l['native_v_s_pre_reset']).reshape(-1).astype('f4')-unpack(l['native_theta_eff']).reshape(-1).astype('f4');loc=after_local(tp,u,s,g);req(eq(loc,l['after']),'actual local output and dose replay');charges.append((tp['spent_before_units'],loc['actual_extra_units']));local_calls+=1;nonzero+=loc['actual_extra_units']>0
      if d is not None and np.any(unpack(d['realized'])>0):
       try:
        inv=inverse(trees[z],br)[list(cs[z].actual_branches)];req(measured is not None,'missing measured branch inverse');error=float(np.max(abs(inv-np.asarray(measured))));req(error<=1e-12,'independent branch inverse mismatch');readback_error=max(readback_error,error)
       except ValueError:
        req('readback_refusal' in br and measured is None,'unaccounted branch inverse failure')
       if l is not None and l['plan'] is not None:
        expected=(unpack(d['realized'])[list(cs[z].electrodes)].astype('f8')*np.asarray(cs[z].gains)).tolist();qual=admit_current(l['plan'],l['after'],rec['frame'],branch_observed=measured,branch_expected=expected,branch_tol=bp.branch_tol);req(eq(qual,raw['local_admission'][z]),'actual branch+local admission replay');req(eq(rec['readback'][z],measured if qual['status']=='current_event_branch_qualified' else None),'actual readback gate')
     for before,units0 in sorted(charges):
      req(before==cost,'native local cumulative budget call order');cost+=units0
     ns,replay=transition(bp,state,decision,rec['deliveries'],rec['frame'],rec['readback']);req(eq(replay,rec) and cost==raw['tonic_spent_units'],'terminal receipt and actual cumulative tonic replay')
     return ns,cost
    expected=[ss for ss in ((0,1),(0,),(1,)) if set(ss)<=set(eligible) and tuple(z for z,b in enumerate(choice(ss)['batches']) if b is not None)==ss] if mode!='always_stock' else []
    req([list(ss) for ss in expected]==[c['subset'] for c in row['candidates']],'complete deterministic candidate enumeration');good=[]
    for c in row['candidates']:
     req(c['restored']==dict(sha=row['pre_sha'],rng=row['pre_rng'],clock=[tick-1,tick-1],weight=doc['frozen_weight_sha'],same_life=True),'full current owner/RNG/clock rollback pin');rawc=c['raw'];ns,cost=audit_raw(rawc,choice(c['subset']));qualified=all(rawc['receipt']['qualified'][z] for z in c['subset']) and not rawc['fatal'];req(c['sha']==digest(rawc) and c['status']==('qualified' if qualified else 'refused') and c['cost_tonic']==cost-spent,'speculative exact current qualification')
     mass=sum((Fraction(*u['mass']) for u in rawc['receipt']['deliveries'] if u is not None),Fraction());req(mass==Fraction(*c['cost_branch']),'speculative exact mass')
     if qualified:good.append(c)
     preview+=1
    chosen=min(good,key=lambda c:(-len(c['subset']),Fraction(*c['cost_branch']),c['cost_tonic'],c['subset'])) if good else None
    req(row['selected']==(chosen['subset'] if chosen else None),'minimum cost maximally qualified current selection')
    actual={k:row[k] for k in ('receipt','branch_rows','local_rows','measured_branch','local_admission','tonic_spent_units','fatal')}
    if chosen:
     req(digest(actual)==chosen['sha'],'selected preview/actual parity');selected+=1
    ss=eligible if mode=='always_stock' else chosen['subset'] if chosen else ()
    state,spent=audit_raw(actual,choice(ss));req(not actual['fatal'],'actual tonic safety')
    for z,b in enumerate(actual['receipt']['decision']['batches']):
     if actual['receipt']['qualified'][z]:
      ba=bp.batches[z][b]
      for pos,j in zip(ba.positions,ba.branches,strict=True):req(not seen[z,pos],'unique admitted field support');v[z,pos]=actual['receipt']['readback'][z][j]/bp.scale;seen[z,pos]=True
   er=float(np.max(abs(v-h)));ok=bool(state.status=='support_complete' and np.array_equal(seen,h>0) and er<=1e-4);f=r['field'];req(f['status']==('qualified_support_assisted' if ok else 'refused') and f['max_error']==er and f['observed_positive']==int(seen.sum()) and f['required_positive']==int((h>0).sum()) and ((ok and np.array_equal(v,np.asarray(f['values']))) or (not ok and f['values'] is None)),'independent actual field exact')
   req(state.status==r['status'] and state.index==r['physical_ticks'] and state.chain==r['chain'] and spent==r['tonic_spent_units'] and preview==r['preview_ticks'],'route terminal counts')
   totalroute+=state.index;totalpreview+=preview;arms[mode]=dict(status=state.status,committed=state.index,preview=preview,selected_parity=selected,tonic_units=spent,branch_inverse_error=readback_error,local_calls_including_preview=local_calls,nonzero_tonic_calls_including_preview=nonzero,field=ok,field_error=er)
  strict=strict_compare(a['arms']['preview_active'],a['arms']['preview_reverse']);req(eq(strict,a['strict_reverse']),'independent all-attempt strict comparison');out.append(dict(source=a['source'],field_sha=p.h_sha,arms=arms,strict=strict['strict']))
 req(doc['carrier_committed']==totalroute and doc['preview_ticks']==totalpreview and doc['physical_ticks']==totalroute+sum(x['ticks'] for x in doc['training'])+sum(x['report']['physical_ticks'] for x in doc['fit'].values()),'committed and speculative physical counts separate')
 return dict(seed=seed,archive_sha=sha256(raw).hexdigest(),committed_ticks=doc['physical_ticks'],carrier_committed=totalroute,preview_ticks=totalpreview,attempts=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.archive);a.out.write_text(json.dumps(d,indent=2));print(json.dumps(d))
