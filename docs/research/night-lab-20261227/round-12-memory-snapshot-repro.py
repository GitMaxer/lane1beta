"""Run from repository root; public synthetic in-memory portable memory fixtures.
No checkpoints written, no GPU or private data.
"""
import os,sys,json,copy
sys.path.insert(0,os.getcwd());sys.path.insert(0,os.path.join(os.getcwd(),'tests'))
import torch
from test_nightlab_12_memory_snapshot import _dht,_memory,_wire,_sha
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
torch.set_num_threads(1)
def raw(t):return t.detach().contiguous().view(torch.uint8).numpy().tobytes().hex()
def graph(d):
 return dict(adj=copy.deepcopy(d.ppr_adj),incoming={k:sorted(v) for k,v in getattr(d,'_ppr_incoming',{}).items()},
      live=list(d.episodes_vsa),orphan=[(k,v) for k,row in d.ppr_adj.items() for v in row if v not in d.episodes_vsa])
rows=[]
for seed in [7,11,15]:
 for reuse in [False,True]:
  s=_memory(seed,0);r=_memory(seed+1,10);snap=_wire(export_runtime_tree(s));anchor=_sha(s)
  owner=load_runtime_tree(r,snap,_reuse_current_tensors=reuse);assert owner is r
  h=r.episodic
  rows.append(dict(seed=seed,reuse=reuse,anchor=anchor,restored=_sha(r),snapshot_hash=data_sha256(snap),
    exact=(_sha(r)==anchor==data_sha256(snap)),
    roles=copy.deepcopy(h.vsa_dht.role_codes),initial_graph=graph(h.vsa_dht),
    samples=[dict(ec=raw(e[0]),dg=raw(e[1]),ca3=raw(e[2]),query=raw(e[5]['query']),
                  trace=raw(e[5]['cortical_traces'][0]),chronology=e[6]) for e in h.episodes]))
  h.episodes[0][5]['query'][0]=2.
  h.episodes[0][5]['cortical_traces'][0][0]=3.
  h.vsa_dht.link_episodes(0,2,1.0)
  rows[-1]['source_owned']=(_sha(s)==anchor==data_sha256(snap))
  rows[-1]['mutated_receiver_sha']=_sha(r)
  h.vsa_dht.store_composite_episode([(5,)*16]*4)
  rows[-1]['after_eviction_graph']=graph(h.vsa_dht)
  rows[-1]['after_eviction_sha']=_sha(r)
adverse={}
for mode in ['legacy_absent','present_stale']:
 s=_dht();r=_dht(10);snap=export_runtime_tree(s);anchor=_sha(s)
 if mode=='legacy_absent':snap['attributes'].pop('_ppr_incoming')
 else:snap['attributes']['_ppr_incoming']=export_runtime_tree(r)['attributes']['_ppr_incoming']
 portable=_wire(snap);old=r
 r=load_runtime_tree(r,portable);assert r is old
 initial=graph(r);restored_sha=_sha(r);r.store_composite_episode([(2,)*16]*4)
 adverse[mode]=dict(portable_sha=data_sha256(portable),restored_sha=restored_sha,initial=initial,
                    after_eviction=graph(r),source_unchanged=_sha(s)==anchor)
print(json.dumps(dict(ordinary=rows,adversarial=adverse),sort_keys=True,indent=2))
