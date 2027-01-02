import copy
import pytest
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from direct import build_graph,count_prefixes,admit_seed,path,replay_native,replay_revalidated,thash

def bank():
 h=Hippocampus(HippocampusCfg(n_ec=64,n_dg=96,n_ca3=64),seed=25);w={}
 for j in (0,2,1):
  ec=torch.zeros(64);ec[j]=1
  dg=torch.zeros(96);dg[j]=1
  ca3=torch.zeros(64);ca3[j]=1
  ctx=ec*.5;q=ec.clone()
  ch=dict(source_sha256='a'*64,trajectory_id='A',step=j,tick=j+1,previous_tick=j if j else None)
  assert h.store_episode(ec,dg,ca3,.5,.1,context=ctx,chronology=ch,language_payload={'query':q,'target_ids':[10+j],'key':str(j),'query_context':ctx})
  i=h.episodes[-1][5]['dht_episode_id']
  w[i]=dict(chronology=ch,prefix=tuple((10+p,) for p in range(j+1)),hashes=[thash(v) for v in (ec,dg,ca3,ctx,q)],codes=h.vsa_dht.episode_slot_codes[i])
 return h,w

def test_out_of_order_chain_and_native_execution():
 h,w=bank();g=build_graph(h,w);assert g['next']=={0:2,2:1}
 assert path(g,0,'forward')==[0,2,1] and path(g,1,'reverse')==[1,2,0]
 adj=copy.deepcopy(h.vsa_dht.ppr_adj);out=replay_revalidated(h,[0,2,1],'forward',w)
 assert out['gamma_steps']==15 and out['fillers']==out['correct'] and h.vsa_dht.ppr_adj==adj

def test_boundary_does_not_wrap_or_recenter():
 h,w=bank();g=build_graph(h,w)
 assert path(g,1,'forward')==[1] and path(g,0,'reverse')==[0]
 assert path(g,None,'forward')==[]
 with pytest.raises(ValueError):path(g,0,'anything')

def test_source_count_never_supplies_missing_candidate():
 h,w=bank();g=build_graph(h,w);m=count_prefixes(w)
 assert admit_seed([1,0,2],[{'ids':[10]}],w,g,m)==0
 assert admit_seed([1,2],[{'ids':[10]}],w,g,m) is None
 assert admit_seed([0],[{'ids':[99]}],w,g,m) is None

def test_duplicate_prefix_not_admitted():
 h,w=bank();g=build_graph(h,w);w[1]['prefix']=w[0]['prefix']
 assert admit_seed([0],[{'ids':[10]}],w,g,count_prefixes(w)) is None

def test_duplicate_resident_owner_blocks_touching_edges():
 h,w=bank();h.episodes.append(copy.deepcopy(h.episodes[2]))
 g=build_graph(h,w);assert 2 not in g['owners'] and g['next']=={}

def test_missing_middle_no_bridge_and_revalidation_no_gamma_mutation():
 h,w=bank();g=build_graph(h,w);ids=path(g,0,'forward');h.episodes.pop(2)
 assert 2 in h.vsa_dht.episodes_vsa
 assert path(build_graph(h,w),0,'forward')==[0]
 start=h.vsa_dht.gamma_tick_counter
 with pytest.raises(ValueError):replay_revalidated(h,ids,'forward',w)
 assert h.vsa_dht.gamma_tick_counter==start

def test_evicted_later_dht_id_preflight_no_partial_replay():
 h,w=bank();ids=path(build_graph(h,w),0,'forward');h.vsa_dht._evict_episode(1)
 start=h.vsa_dht.gamma_tick_counter
 with pytest.raises(ValueError):replay_native(h.vsa_dht,ids,'forward',w)
 assert h.vsa_dht.gamma_tick_counter==start

def test_full_hash_blocks_query_tamper_even_if_code_unchanged():
 h,w=bank();h.episodes[2][5]['query'][0]+=.001
 assert 2 not in build_graph(h,w)['owners']

def test_mutated_bound_rejected_before_native_replay():
 h,w=bank();d=h.vsa_dht;ids=path(build_graph(h,w),0,'forward')
 bound,sal=d.episodes_vsa[1];b=list(bound);b[0]=tuple((x+1)%d.block_len for x in b[0]);d.episodes_vsa[1]=(tuple(b),sal)
 assert 1 not in build_graph(h,w)['owners']
 with pytest.raises(ValueError):replay_native(d,ids,'forward',w)
 assert d.gamma_tick_counter==0

def test_native_conflict_quarantines_even_otherwise_valid_pair():
 h,w=bank();h.episodes[1][6]['previous_tick']=1
 g=build_graph(h,w)
 assert g['owners']=={} and g['conflicts']

def test_malformed_tensor_fails_closed():
 h,w=bank();ep=h.episodes[2];h.episodes[2]=(None,*ep[1:])
 assert 2 not in build_graph(h,w)['owners']

def test_forged_receipt_does_not_rewrite_capture():
 h,w=bank();h.episodes[0][6]['trajectory_id']='other'
 g=build_graph(h,w);assert 0 not in g['owners']
 assert path(g,2,'reverse')==[2]
