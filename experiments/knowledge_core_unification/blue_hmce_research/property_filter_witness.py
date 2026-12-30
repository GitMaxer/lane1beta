#!/usr/bin/env python3
"""Replay exact G2 selected-source-token property erasure, no target IDs."""
import argparse,hashlib,json
from pathlib import Path
KEYS=('crossed-918338fd99273f16f5b2b933bcb56e20','crossed-baddfce5fb27976a21b4a37e9506c57e')
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 rows={}
 with a.archive.open('rb')as f:
  s=json.loads(next(f));sources={x['key']:{k:x[k]for k in ('key','prompt','raw_sha','source_split','category')}for x in s['cases']if x['key']in KEYS}
  for n,line in enumerate(f,2):
   if b'"stage":"panel"'not in line:continue
   r=json.loads(line)
   if r.get('arm')!='stock'or r.get('tag')not in ('pre','post')or r.get('key')not in KEYS:continue
   events=r['events'];raw=next(e for e in events if e['stage']=='raw_query');filt=next(e for e in events if e['stage']=='primary_filter');stim=next(e for e in events if e['stage']=='stimulus_vector'and e.get('caller',[None])[0]=='compute_clause_attractor_poles');ca3=next(e for e in events if e['stage']=='ca3_cleanup')
   key=r['tag']+'/'+r['key'];rows[key]=dict(source=sources[r['key']],tag=r['tag'],owner=r['owner_after'],archive_line=n,archive_line_sha=sha(line),raw_query=raw['vector'],source_filter_input_ids=filt['input'],source_filter_selected_ids=filt['selected'],clause_stimulus=stim['vector'],clause_stimulus_ids=stim['ids'],actual_first_ca3_q=ca3['q'])
 assert len(rows)==4
 for tag in ('pre','post'):
  x,y=(rows[tag+'/'+k]for k in KEYS)
  assert x['source_filter_selected_ids']==y['source_filter_selected_ids']==x['clause_stimulus_ids']==y['clause_stimulus_ids']
  assert x['raw_query']['sha256']!=y['raw_query']['sha256'] and x['clause_stimulus']['sha256']==y['clause_stimulus']['sha256']==x['actual_first_ca3_q']['sha256']==y['actual_first_ca3_q']['sha256']
 a.out.write_text(json.dumps(dict(scope='actual stock source token filter erasure, no answer IDs',rows=rows),sort_keys=True,indent=2)+'\n')
if __name__=='__main__':main()
