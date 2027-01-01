"""Recreate an unapproved exact-input diagnostic tree; never generate source admission.
This tool refuses unpinned bytes and never edits the current or historical checkout.
"""
from pathlib import Path
import argparse, hashlib, json
ROOT=Path(__file__).resolve().parent

def sha(raw):return hashlib.sha256(raw).hexdigest()
def bsha(raw):return hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
def relative(p):
 p=Path(p); assert not p.is_absolute() and '..' not in p.parts,p;return p

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path);p.add_argument('--dest',required=True,type=Path);p.add_argument('--writer-diagnostic',action='store_true');a=p.parse_args()
 m=json.loads((ROOT/'SOURCE_REVIEW.json').read_text());source=a.source.resolve();dest=a.dest.resolve();assert not dest.exists() and source not in dest.parents,'dest must be a new separate tree'
 raw={}
 for rel,h in m['original_current_file_sha256'].items():
  path=source/relative(rel);assert not path.is_symlink() and path.is_file(),rel;b=path.read_bytes();assert sha(b)==h and bsha(b)==m['original_current_git_blobs'][rel],rel;raw[rel]=b
 # Whole current Python package inventory, not selective pinning.
 expected={rel for rel in raw if rel.startswith('ziwago/') and rel.endswith('.py')};actual={p.relative_to(source).as_posix() for p in (source/'ziwago').rglob('*.py')};assert expected==actual,('runtime inventory mismatch',expected-actual,actual-expected)
 result=dict(raw)
 for r in m['candidate_generation_rules']:
  path=r['path'];data=raw[r.get('source',path)];t=r['type']
  if t in ('replace_exact','copy_replace_exact'):
   old,new=r['old'].encode(),r['new'].encode();assert data.count(old)==r['count'];data=data.replace(old,new)
  elif t=='append':data+=r['suffix'].encode()
  else:assert t=='copy_as'
  result[path]=data
 pins=dict(m['candidate_file_sha256'])
 if a.writer_diagnostic:
  diag=m['secondary_writer_diagnostic'];path=diag['file'];old,new=diag['old'].encode(),diag['new'].encode();assert result[path].count(old)==1;result[path]=result[path].replace(old,new);pins[path]=diag['output_sha256']
 assert set(result)==set(pins),(set(result)-set(pins),set(pins)-set(result))
 for rel,b in result.items():assert sha(b)==pins[rel],rel
 dest.mkdir(parents=True)
 for rel,b in result.items():p=dest/relative(rel);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
 print('Created exact unapproved local diagnostic copy',dest,'files',len(result),'runtime',m['current_runtime'],'writer_diagnostic',a.writer_diagnostic)
 print('Original historical and current gate/records unchanged; this is NOT source admission.')
if __name__=='__main__':main()
