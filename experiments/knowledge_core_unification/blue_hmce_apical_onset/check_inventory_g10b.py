"""Offline source-only preflight for fresh G10b; no owner or geometry teacher input."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
import crossed_panel as cross
from salience_fixture_v9 import Fixture
from run_g10b_native import source_design
from onset_source import source_key
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();f=Fixture(a.repo,a.assets,seed=3567,law='informative');rows=[]
 for s,spec,pair,group in source_design():
  ids,pieces=f.tokenize(s.raw);teacher=cross.required_response(spec.raw);target,_=f.tokenize(teacher.encode());assert teacher.encode()not in s.raw and len(target)==1
  rows.append(dict(source=s.source_id,raw=s.prompt,raw_sha=s.digest,source_key=repr(source_key(s)),split=s.split,pair=pair,group=group,expected_offline_bpe=list(ids),teacher_absent=True,teacher_bpe_count=1))
 assert len({tuple(r['expected_offline_bpe'])for r in rows})==16
 assert all(sum(x['source_key']==r['source_key']and x['pair']==r['pair']for x in rows if x['split']!=r['split'])==1 for r in rows)
 a.out.write_text(json.dumps(dict(scope='prospective source-only exact pinned offline BPE; teacher metadata absent raw and single BPE independently checked; actual native owner must verify',rows=rows),sort_keys=True,separators=(',',':'))+'\n');print(len(rows),Counter(r['split']for r in rows))
if __name__=='__main__':main()
