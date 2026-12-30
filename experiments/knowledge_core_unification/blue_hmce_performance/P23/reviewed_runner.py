#!/usr/bin/env python3
"""Additive actual G11/4057 source-geometry mechanism experiment, no runtime edits.
Five same-owner arms, exposed source/seed (localization, not independent evidence).
"""
from __future__ import annotations
import argparse,contextlib,hashlib,json,sys
from pathlib import Path
from source_chart_v20 import Chart,MODES,source_chart_keys,require
ARMS=('source_cue','common_cue_sham',*MODES)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def imports(donor):
 donor=donor.resolve();sys.path.insert(0,str(donor))
 import run_hidden as rh
 import source_hidden as sh
 import panel_hidden as ph
 require(all(Path(m.__file__).resolve().parent==donor for m in (rh,rh.g11,sh,ph)),'exact donor module provenance')
 manifest=json.loads(Path(__file__).with_name('V20_DONOR_PINS.json').read_text())
 require(all(sha(donor/n)==v for n,v in manifest.items()),'immutable exposed4057 donor pins')
 rh.verify_donor();require(ph.SEED==4057,'fixed exposed mechanism panel')
 return rh,sh,ph

@contextlib.contextmanager
def scoped(rh,sh,ph):
 g=rh.g11;orig_scope=g.source_scope;orig_cleanup=g.qualified_cleanup;orig_arms=rh.ARMS
 charts={};active=None
 # Source roster admits only literal TRAIN reference/role, independent of teacher map.
 def get_chart(mode,sources):
  roster=source_chart_keys(sources,sh.source_key)
  if mode not in charts:charts[mode]=Chart(roster,mode)
  require(charts[mode].known==roster,'immutable per-arm roster');return charts[mode]
 @contextlib.contextmanager
 def source_scope(core,gate,sources,mode,emit,training):
  nonlocal active
  require(active is None,'single actual native source scope')
  if mode not in MODES:
   with orig_scope(core,gate,sources,mode,emit,training):yield
   return
  c=get_chart(mode,sources);before=c.digest();before_count=c.summary()['observed'];seen=set();active=(gate,c,bool(training),seen);require(type(training)is bool,'exact donor TRAIN flag')
  try:
   with orig_scope(core,gate,sources,mode,emit,training):yield
   if not training:require(c.digest()==before,'actual read-only panel chart unchanged')
   else:require(len(seen)==len(gate.train_sources)==c.summary()['observed']-before_count,'exact one TRAIN observation per actual preparation')
  finally:active=None
 def cleanup(gate,q,mode,emit,*args,**kw):
  if mode not in MODES:return orig_cleanup(gate,q,mode,emit,*args,**kw)
  require(active is not None and active[0]is gate and active[1].mode==mode,'current native scope exact')
  c,training,seen=active[1:];require(gate.active is not None,'actual current source before chart cleanup');gate.check();s,k,_=gate.active
  require(k==sh.source_key(s)and k is not None and (not training or s.split=='train'),'actual exact source-only TRAIN/read witness')
  # The same actual preparation can invoke native cleanup twice. Count
  # only its first actual q and never change chart during its later cleanup.
  i=len(gate.train_sources) if training else None
  if training:require(i>0 and gate.train_sources[-1]is gate.active,'same actual current preparation ordinal')
  learn=training and i not in seen
  x,meta=c.transport(q,k,training=learn)
  if learn:
   require(meta['observation'] is not None,'nonzero witnessed first TRAIN q');seen.add(i)
  meta.update(training_scope=training,preparation_ordinal=i,chart_observation=learn)
  emit(dict(stage='source_transport',source=s.source_id,mode=mode,input=g.rn.cap.tensor(q),delivered=g.rn.cap.tensor(x),**meta))
  return x
 g.source_scope=source_scope;g.qualified_cleanup=cleanup;rh.ARMS=ARMS
 try:yield charts
 finally:g.source_scope=orig_scope;g.qualified_cleanup=orig_cleanup;rh.ARMS=orig_arms

def evaluate_terminal(row,charts):
 arms=row['arms'];require(tuple(arms)==ARMS and len(charts)==3,'five complete actual arms')
 def held(a):return sum(arms[a]['summary'][s]['post_exact']for s in ('pair_only','grammar_only','both'))
 def acquired(a):return sum(arms[a]['summary'][s]['both_acquired']for s in ('pair_only','grammar_only','both'))
 mode='factorized_adaptive';comp=['source_cue','common_cue_sham','factorized_fixed','factorized_deranged'];dose={a:arms[a]['total_W_path']for a in ARMS}
 match=all(max(dose[mode],dose[a])>0 and abs(dose[mode]-dose[a])<=.05*max(dose[mode],dose[a]) for a in comp)
 sm=arms[mode]['summary'];qualified=bool(row['same_owner'] and match and all(sm[s]['both_acquired']>=1 for s in ('pair_only','grammar_only','both')) and all(held(mode)>held(a) and acquired(mode)>acquired(a) for a in comp))
 return dict(row,prospective='V20_exposed4057_factorized_mechanism_only',chart_summaries={a:c.summary()for a,c in charts.items()},held_exact={a:held(a)for a in ARMS},held_acquired_pairs={a:acquired(a)for a in ARMS},adaptive_dose_matched_each=match,adaptive_strict_gain=qualified,independent_replication=False,release_permitted=False)

def run(a,emit):
 rh,sh,ph=imports(a.donor);require(a.seed==4057,'fixed exposed4057')
 with scoped(rh,sh,ph)as charts:
  def extended(row):
   if row.get('stage')=='start':row=dict(row,protocol='V20_exposed4057_factorized_mechanism',independent_replication=False,source_anchor='identity plus observed role bridge, no target')
   if row.get('stage')=='arm_terminal'and row.get('arm')in MODES:
    c=charts[row['arm']];row=dict(row,chart_summary=c.summary());require(c.summary()['complete_identities']==4 and c.summary()['observed']==72 and all(n==9 for pair in c.summary()['counts']for n in pair),'72 exact balanced actual identity/role preparations')
   if row.get('stage')=='terminal'and row.get('status')=='COMPLETE':row=evaluate_terminal(row,charts)
   emit(row)
  rh.run(a,extended)

def main():
 p=argparse.ArgumentParser();p.add_argument('--donor',required=True,type=Path);p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--seed',type=int,choices=[4057],required=True);p.add_argument('--out',type=Path);p.add_argument('--verify-only',action='store_true');a=p.parse_args()
 rh,sh,ph=imports(a.donor)
 if a.verify_only:
  S,_,_=ph.inventory();print(json.dumps(dict(owner_allocated=False,arms=ARMS,known=source_chart_keys(S,sh.source_key),seed=4057),sort_keys=True));return
 require(a.out is not None,'fresh explicit raw path');require(rh.g11.rn.ar.available()>=5033165,'unchanged donor pre-owner MemAvailable floor')
 written=0
 with a.out.open('x')as f:
  def emit(r):
   nonlocal written
   line=json.dumps(r,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n';written+=len(line.encode());require(written<=768*1024**2,'unchanged donor bounded log');f.write(line);f.flush()
  try:run(a,emit)
  except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),release_permitted=False));raise
if __name__=='__main__':main()
