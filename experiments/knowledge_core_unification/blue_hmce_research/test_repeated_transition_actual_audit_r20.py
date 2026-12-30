#!/usr/bin/env python3
"""Archived actual G13h source/physical fixtures for R20 generalized independent audit."""
import argparse,copy,json
from pathlib import Path
import torch
from source_protocol_common import canonical,sha,require
from event_only_admission import qualify_event
from audit_repeated_transition_r20 import memory24
from repeated_transition_evidence_r20 import natural_cell
from chronology_motor_factorial import paired_inventory
D=Path(__file__).parent

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',required=True,type=Path);a=p.parse_args();torch.set_num_threads(1);packet=json.loads((D/'R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text());sources={r['source_id']:r for x in paired_inventory(packet)for r in x};start=common=None;obs={};writes=[];natural=[];h=__import__('hashlib').sha256()
 with a.archive.open('rb') as f:
  for l in f:
   h.update(l);r=json.loads(l)
   if r['stage']=='start':start=r;ev={q['source']:q for q in r['event_sources']}
   elif r['stage']=='event_observation':
    z=r['receipt'];o=qualify_event(ev[r['source']],z['actual_ids'],z['actual_canonical'],z['actual_events'],z['start_tick'],z['end_tick'],z['owner_before'],z['owner_after'],z['W_before'],z['W_after']);require(o is not None and o.receipt_sha==r['receipt_sha'],'actual source observer fixture');obs[r['source']]=o
   elif r['stage']=='event_admission_write':writes.append(r)
   elif r['stage']=='common_observed_owner':common=r
   elif r['stage']=='panel' and r['assignment']['native_source_order']and r['assignment']['native_diagonal']:
    q=dict(r,arm='native'if r['bare']else'parity');natural.append(q)
 require(h.hexdigest()=='82c050345d278c03586a7fd8cb43b1b2f151f31c9493df1ee7dc9721e638368c' and len(obs)==len(writes)==12 and len(natural)==14,'exact frozen original actual G13h archive, not R20 live');ledger=memory24(start,common,writes,obs,expected=12);row={w['row']:w['actual_pole_after']for w in writes};require(len(ledger.rows)==12 and all(natural_cell(r,sources[r['key']],ledger,row)['feature']['event']for r in natural),'all 14 actual observed native source/motor/physical receipt joins');bad=copy.deepcopy(writes);bad[0]['row']=1
 try:memory24(start,common,bad,obs,expected=12)
 except(RuntimeError,ValueError):pass
 else:raise RuntimeError('forged native row accepted')
 bad=copy.deepcopy(common);bad['source_fingerprint']['memory']['w_ca3_attractors']['dtype']='torch.int32'
 try:memory24(start,bad,writes,obs,expected=12)
 except(RuntimeError,ValueError):pass
 else:raise RuntimeError('same bytes wrong dtype accepted')
 print('PASS: independent generalized R20 audit replay on exact archived G13h 12 observed source writes and 14 native natural 64D physical/read panels; forged row and dtype rejected. No R20 owner or outcome.')
if __name__=='__main__':main()
