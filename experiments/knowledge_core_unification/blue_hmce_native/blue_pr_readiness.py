#!/usr/bin/env python3
"""Read only Git tree metadata against exact known base/head/runtime commits.
No merges/rebases, no working tree change, no network use.
"""
import argparse,json,subprocess
from pathlib import Path
def tree(repo,rev):
 out={}
 for r in subprocess.check_output(['git','-C',str(repo),'ls-tree','-r','-z',rev]).split(b'\0'):
  if r:
   m,p=r.split(b'\t',1);mode,typ,sha=m.split(b' ');out[p.decode()]=(mode.decode(),sha.decode())
 return out
def compare(repo,merge_base,shared,head,runtime,matrix):
 b,s,h=map(lambda x:tree(repo,x),(merge_base,shared,head));union=set(b)|set(s)|set(h);ch={p for p in union if h.get(p)!=b.get(p)};cs={p for p in union if s.get(p)!=b.get(p)};over=ch&cs;same={p for p in over if h.get(p)==s.get(p)};diff=over-same
 r=tree(repo,runtime);prefix='experiments/knowledge_core_unification/';core=lambda p:p.startswith(('ziwago/','tests/'))or p=='pyproject.toml';support=lambda p:any(p.startswith(prefix+x)for x in ('next_native/','native_pilot/','pole_writer/','pole_witness/','pole_reader/'))
 pins=[prefix+p for p in json.loads(matrix.read_text())['source_and_evidence_sha256']];assert all(p in h for p in pins)
 return dict(scope='read-only Git metadata comparison, no merge/conflict-resolution or native-release claim',refs=dict(merge_base=merge_base,shared=shared,head=head,pinned_runtime_checkout=runtime),changed=dict(blue=len(ch),shared=len(cs),overlap=len(over),identical_overlap=len(same),different_overlap=len(diff),blue_only=len(ch-cs),shared_only=len(cs-ch)),blue_runtime_changes=sorted(p for p in ch if core(p)),runtime_core_changes_since_pin=sorted(p for p in set(r)|set(s)if core(p)and r.get(p)!=s.get(p)),runtime_helper_changes_since_pin=sorted(p for p in set(r)|set(s)if support(p)and r.get(p)!=s.get(p)),different_overlap=[dict(path=p,base=b.get(p),shared=s.get(p),blue=h.get(p))for p in sorted(diff)],facade_pin_tree_status=dict(pins=len(pins),same_shared=sum(s.get(p)==h[p]for p in pins),missing_shared=sum(p not in s for p in pins),different_shared=[p for p in pins if p in s and s[p]!=h[p]],differing_overlap_intersection=sorted(set(pins)&diff)),native_release_permitted=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--base',required=True);p.add_argument('--shared',required=True);p.add_argument('--head',required=True);p.add_argument('--runtime',required=True);p.add_argument('--matrix',required=True,type=Path);a=p.parse_args();print(json.dumps(compare(a.repo,a.base,a.shared,a.head,a.runtime,a.matrix),sort_keys=True,indent=2))
