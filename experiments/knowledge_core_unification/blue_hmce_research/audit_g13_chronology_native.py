#!/usr/bin/env python3
"""Independent actual G13 source/physical availability audit, no owner."""
import argparse,collections,hashlib,json,base64
from pathlib import Path
import numpy as np
from source_protocol_common import canonical,sha,require
from run_g13_chronology_native import SEED,PACKET,signature,route_observation,coverage
from chronology_transition import observation_from_receipts,paired_physical_audit

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();by=collections.defaultdict(list)
 with a.raw.open('rb')as f:
  for line in f:h.update(line);r=json.loads(line);by[r['stage']].append(r)
 s=by['start'][0];t=by['terminal'][-1];require(s['seed']==SEED and s['teacher_targets']==0 and s['tick']==0 and t['train_ticks']==0 and t['owner']==s['owner']and t['W']==s['W']and t['sidecar']==s['sidecar'],'read-only fresh owner terminal')
 packet=json.loads(PACKET.read_text());rows={r['source_id']:r for r in packet['rows']};require(len(s['cases'])==48 and all(x['raw']==rows[x['key']]['raw']and x['raw_sha']==rows[x['key']]['raw_sha']and x['prompt_ids']==rows[x['key']]['bpe']['ids']for x in s['cases']),'actual exact full source inventory')
 panels=collections.defaultdict(dict);scopes=collections.defaultdict(dict);scores=0;ticks=0;summary=collections.defaultdict(collections.Counter)
 for r in by['panel']:
  k=r['key'];arm=r['arm'];require(k in rows and k not in panels[arm] and r['expected'] is None and r['exact'] is None and r['owner_after']==s['owner']and r['W_after']==s['W']and r['sidecar_after']==s['sidecar'],'actual read-only panel exact source/owner')
  require(signature(r)==r['parity_sha'],'actual parity signature exact');phys=[x for x in r['events']if x['stage']=='physical'];require([x['tick']for x in phys]==list(range(1,r['actual']['physical_ticks']+1)),'actual native physical tick capture');ticks+=len(phys)
  for q in r['ranks']:
   b=base64.b64decode(q['score_f32_b64'],validate=True);require(sha(b)==q['score_f32_sha256']and q['full_vocabulary_count']==50257 and np.frombuffer(b,dtype='<f4').size==50257,'actual full vocabulary score receipt');scores+=1
  if r['actual_modified_cue_consumed']:
   q=[x for x in r['chronology']if x['stage']=='chronology_decoder'and x['modified']];dc=[x for x in r['events']if x['stage']=='decoder_component'and x['pos']==0];require(len(q)==1 and dc and dc[0]['q']['sha256']==q[0]['actual']['sha256'],'actual latent cue consumed')
  panels[arm][k]=r;scopes[arm][k]=r['chronology'];summary[arm]['n']+=1;summary[arm]['first_eventful']+=int(bool(r['ranks']and r['ranks'][0]['eventful']));summary[arm]['immediate_eos']+=int(r['actual']['immediate_eos']);summary[arm]['learned_eos']+=int(r['actual']['learned_eos']);summary[arm]['actual_modified_cue_consumed']+=int(r['actual_modified_cue_consumed'])
 require(len(panels['stock_bare'])==2 and len(panels['stock'])==48 and all(panels['stock'][k]['parity_sha']==v['parity_sha']for k,v in panels['stock_bare'].items()),'stock wrapper exact normalized caller parity')
 route=[];strict=[]
 for k,r in rows.items():
  p0=panels['stock'][k];sc=scopes['stock'][k];o=route_observation(r,sc,p0,s['owner'],s['W']);q=observation_from_receipts(r,sc,p0,s['owner'],s['W']);
  if o:route.append(o)
  if q:strict.append(q)
 pair=paired_physical_audit(packet['certificate'],route,panels['stock'],scopes['stock'],panels.get('reverse_physical_prep'),scopes.get('reverse_physical_prep'));cov=coverage(pair);gate=by['chronology_gate'][0];require(cov==gate['coverage']and len(route)==gate['route_qualified'] and len(strict)==gate['typed_qualified'],'independent source/physical chronology gate exact')
 qualified=all(v['pairs']>=4 and v['groups']>=2 for z in cov.values()for v in z.values());require(qualified==(t['status']!='ABSTAIN_PHYSICAL_CHRONOLOGY'),'terminal gate consistency')
 if not qualified:require(set(panels)=={'stock','stock_bare'}and not by['detached_transition'],'no interventions/learning after physical abstention')
 a.out.write_text(canonical(dict(raw_sha256=h.hexdigest(),terminal=t['status'],native_train_ticks=0,native_eval_ticks=ticks,full_score_arrays=scores,route_qualified=len(route),strict_typed_qualified=len(strict),coverage=cov,pairs=pair,arms={k:dict(v)for k,v in summary.items()},semantic_claim=False))+'\n')
if __name__=='__main__':main()
