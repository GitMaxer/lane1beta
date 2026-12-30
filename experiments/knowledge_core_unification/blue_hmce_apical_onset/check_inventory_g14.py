import argparse,json,collections
from pathlib import Path
import crossed_panel as cross
from salience_fixture_v9 import Fixture
from run_g14_context_native import source_design,SEED
from onset_source import source_key

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();f=Fixture(a.repo,a.assets,seed=SEED,law='informative');rows=[];targets=[]
 for s,spec,pair,group,part,query in source_design():
  ids,pieces=f.tokenize(s.raw);teacher=cross.required_response(s.raw);target,_=f.tokenize(teacher.encode());assert teacher.encode()not in s.raw and len(target)==1
  if s.split=='train':targets.append(tuple(target))
  rows.append(dict(source=s.source_id,raw=s.prompt,raw_sha=s.digest,source_key=repr(source_key(s)),split=s.split,pair=pair,group=group,partition=part,query=query,expected_offline_bpe=list(ids),teacher_absent=True,teacher_bpe_count=1))
 assert len(rows)==24 and len({tuple(r['expected_offline_bpe'])for r in rows})==24 and len(set(targets))==12
 assert all(sum(x['source_key']==r['source_key']and x['pair']==r['pair']for x in rows if x['split']!=r['split'])==1 for r in rows)
 assert all(len({r['group']for r in rows if r['partition']==p})==2 for p in ('fit','cal','held'))
 a.out.write_text(json.dumps(dict(scope='prospective source-only exact pinned offline BPE; teacher excluded, actual owner must verify',rows=rows),sort_keys=True,separators=(',',':'))+'\n');print(len(rows),collections.Counter((r['split'],r['partition'])for r in rows))
if __name__=='__main__':main()
