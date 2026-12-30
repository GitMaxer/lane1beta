#!/usr/bin/env python3
"""Receipt-only check: no prior single-event archive is valid R10 chronology training."""
import argparse,collections,hashlib,json
from pathlib import Path
from source_protocol_common import canonical,sha,require
from chronological_source_protocol import parse

def main():
 p=argparse.ArgumentParser();p.add_argument('--r10',default=str(Path(__file__).with_name('R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json')));p.add_argument('--archives',nargs='+',required=True);p.add_argument('--out',required=True);a=p.parse_args();rows=json.load(open(a.r10))['rows'];wanted={r['raw_sha']for r in rows};out=[]
 for name in a.archives:
  path=Path(name);h=hashlib.sha256();c=collections.Counter();cases=[];stage_counts=collections.Counter();matched=[];eventful=0
  with path.open('rb')as f:
   for line in f:
    h.update(line);r=json.loads(line);c[r['stage']]+=1
    if r['stage']=='start':
     for s in r['cases']:
      raw=s.get('raw',s.get('prompt'));require(type(raw)is str and sha(raw.encode())==s['raw_sha'],'actual source raw identity');cases.append(s['raw_sha'])
      try:parse(raw.encode());matched.append(s['raw_sha'])
      except (RuntimeError,ValueError):pass
    if r['stage']=='panel':
     for e in r['events']:stage_counts[e.get('stage')]+=1
     eventful+=int(any(d.get('eventful')for d in r['actual'].get('raw_decisions',[])))
  out.append(dict(archive=path.name,raw_sha256=h.hexdigest(),actual_distinct_source_count=len(set(cases)),actual_panel_count=c['panel'],eventful_panel_count=eventful,actual_source_octets_join_r10=len(set(cases)&wanted),actual_two_event_literal_grammar_matches=len(matched),stage_counts=dict(stage_counts),qualified_chronological_pairs=0,reason='No R10 actual source bytes or authentic two-event literal grammar; no actual same-owner selected-and-prepared two-pole source receipt. Cannot train/qualify bridge.'))
 Path(a.out).write_text(canonical(dict(scope='archived actual native availability audit, not owner experiment',r10_source_count=len(rows),archives=out,bridge_gate='ABSTAIN_NO_ACTUAL_OBSERVED_TRANSITIONS'))+'\n')
if __name__=='__main__':main()
