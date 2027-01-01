"""Verify aggregate public evidence without private per-cell arrays."""
import argparse,json,lzma
from pathlib import Path

def load(p):return json.loads(lzma.open(p,'rt').read() if p.suffix=='.xz' else p.read_text())
def verify(native,component,sync):
 assert len({j['seed'] for j in native})==len(native)==4
 assert len(sync['paths'])==43 and all(p['equal'] and p['blue']==p['shared'] for p in sync['paths'])
 out={'native':{},'component':{},'sync_equal':len(sync['paths'])}
 for panel in ('original','mirrored'):
  rows=[j for j in native if j.get('panel','original')==panel];assert len(rows)==2
  cs=[c for j in rows for c in j['cases']];arms=[a for c in cs for a in c['arms'].values()]
  assert all(c['exact_noop'] for c in cs) and all(j['registered_vocab']==50257 and j['page_count']==2 for j in rows)
  assert all(a['rollback'] for a in arms)
  assert all(c['comparisons']['late_partial vs observe']['phys']['prefix4_exact'] for c in cs)
  assert all(a['phys'].get('max_conditional_error',0)<=1e-5 for a in arms)
  assert all(j['physical_ticks']==j['training_ticks']+sum(a['physical_ticks'] for c in j['cases'] for a in c['arms'].values()) for j in rows)
  windows=[w for a in arms for w in a['windows']];assert all(w['direct']==w['basal_exact'] and not w['fallback'] for w in windows)
  mode={}
  for k in cs[0]['comparisons']:
   data=[c['comparisons'][k] for c in cs];mode[k]={'spike_identity_cells':sum(d['phys']['spike_cells'] for d in data),'raw_supra_identity_cells':sum(d['phys']['raw_supra_cells'] for d in data),'first_spike_matched_prefix':sum(d['phys']['first_spike_prefix_mass_exact'] for d in data),'mass_matched_slots':sum(d['phys']['equal_mass_slots'] for d in data),'common_slots':sum(d['phys']['common'] for d in data),'hkb_abs_matched_cases':sum(d['hkb']['pair_abs_1e6'] for d in data),'mesh_l2_sum':sum(d['mesh']['mesh_l2_sum'] for d in data),'same_argmax_count':sum(d['score']['same_argmax'] for d in data)}
  leases={}
  for k in rows[0]['lease_contrast']:
   d=[j['lease_contrast'][k] for j in rows];leases[k]={'spike_identity_cells':sum(x['phys']['spike_cells'] for x in d),'raw_supra_identity_cells':sum(x['phys']['raw_supra_cells'] for x in d),'hkb_slot_equal':sum(x['hkb']['slot_sets_equal'] for x in d),'hkb_dose_equal':sum(x['hkb']['pair_abs_1e6'] for x in d),'mesh_l2_sum':sum(x['mesh']['mesh_l2_sum'] for x in d),'same_argmax_count':sum(x['score']['same_argmax'] for x in d)}
  out['native'][panel]={'seeds':[j['seed'] for j in rows],'physical_ticks':sum(j['physical_ticks'] for j in rows),'training_ticks':sum(j['training_ticks'] for j in rows),'windows':len(windows),'direct_exact':sum(w['direct'] for w in windows),'fallback':sum(w['fallback'] for w in windows),'deferred':sum(w['planner_deferred'] for w in windows),'empty':sum(a['output_metrics']['empty'] for a in arms),'content_exact':sum(a['output_metrics']['content_exact'] for a in arms),'eventful':sum(sum(a['mesh_events']) for a in arms),'plateaus':sum(a['phys'].get('plateau',0) for a in arms),'comparisons':mode,'lease_contrast':leases}
 for j in component:
  k='phase' if j['phase_envelope'] else 'window';assert len(j['records'])==8
  assert not (set(j['fit'])&set(j['cal']) or set(j['fit'])&set(j['held']) or set(j['cal'])&set(j['held']))
  data={}
  for tone in (1.5,4.):
   rows=[r for r in j['records'] if r['tone']==tone];assert len(rows)==4
   for r in rows:
    good=[s['fraction'] for s in r['fit_cal'] if s['fit']['passed'] and s['cal']['passed']];assert r['selected']==max(good,default=0.)
   results={}
   for arm in ('adaptive','fixed'):
    for mode in ('stock','partial','proportional','permuted'):
     a=[p[arm][mode] for r in rows for p in r['held'].values()];results[arm+'_'+mode]={'mesh_pairs':sum(v['contrast']['mesh']['distinct'] for v in a),'pairs':sum(v['contrast']['mesh']['pairs'] for v in a),'post_spikes':sum(v['post_spikes'] for v in a)}
   data[str(tone)]={'selected':[r['selected'] for r in rows],'held':results}
  out['component'][k]={'sample_ticks':sum(r['ticks'] for r in j['records']),'tones':data}
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();d=a.folder
 def find(s):return load(d/(s+'.json.xz')) if (d/(s+'.json.xz')).exists() else load(d/(s+'.json'))
 a.output.write_text(json.dumps(verify([find(str(s)) for s in (15803,15809,15831,15837)],[find(s) for s in ('calibrated_v2','phase')],load(d/'UPSTREAM_SYNC.json')),indent=2,allow_nan=False))
