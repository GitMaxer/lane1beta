import argparse,copy,json,subprocess
from pathlib import Path
import torch
import probe
from direct import build_graph,path,thash
from strict import strict_graph,dispatch
from byte_window import digest
def side(c,run,rows,witness):
 original=base(c,run,rows,witness);h=c.life.hippo.episodic;d=h.vsa_dht
 graph=strict_graph(h,run,rows,witness);assert graph==original['graph']
 # Exact native PPR replay with explicit actual owner seed, no retrieval claim.
 ppr=[]
 for eid in sorted(graph['owners']):
  for direction in ('forward','reverse'):
   expected=path(graph,eid,direction,limit=3)
   out=d.route_contextual_replay(cue_modality='temporal_sequence' if direction=='forward' else 'retro',seed_episode_ids=[eid],replay_inactivation_threshold=0.)
   stock=out['replayed_episode_sequence'];candidate=dispatch(h,run,rows,witness,expected,direction,limit=3)
   ppr.append(dict(eid=eid,direction=direction,expected=expected,stock=stock,fidelity=out['replay_unbind_fidelity'],candidate=candidate))
 # Actual native strict SWR on full resident bank; copy state to avoid production mutation.
 full=[]
 for dr in ('forward','reverse'):
  for policy in ('legacy','provenance_only'):
   sub=copy.deepcopy(h);b=thash(sub.w_ca3_seq);report={}
   idx=sub.swr_replay(learn=True,direction=dr,transition_policy=policy,transition_report=report)
   ids=[sub.episodes[i][5].get('dht_episode_id') for i in idx]
   truth=graph['next'] if dr=='forward' else graph['prev']
   verified=sum(a is not None and b is not None and truth.get(a)==b for a,b in zip(ids,ids[1:]))
   full.append(dict(direction=dr,policy=policy,ids=ids,report=report,writer_verified=verified,changed=thash(sub.w_ca3_seq)!=b))
 # Isolate a real live owner with an outgoing edge if possible.
 controls=[];targets=list(graph['next']) or list(graph['owners'])
 if targets:
  eid=targets[0];ep=h.episodes[graph['owners'][eid]];pl=ep[5]
  planned=path(graph,eid,'forward',limit=4)
  def check(name,w):
   weak=build_graph(h,w);strict=strict_graph(h,run,rows,w)
   assert eid in weak['owners'] and eid not in strict['owners']
   assert all(eid not in (a,b) for a,b in strict['next'].items())
   before=d.gamma_tick_counter
   try:dispatch(h,run,rows,w,planned,'forward');raise AssertionError('stale dispatch accepted')
   except ValueError:pass
   assert d.gamma_tick_counter==before
   controls.append(dict(kind=name,eid=eid,weak_owners=len(weak['owners']),strict_owners=len(strict['owners']),rejected_edges=len(weak['next'])-len(strict['next'])))
  for k,bad in [('learning_receipt',dict(pl['learning_receipt'],pair_id='tampered')),('key',pl['key']+'-tampered'),('target_ids',list(pl['target_ids'][:-1])+[int(pl['target_ids'][-1])+1])]:
   old=pl[k]
   try:pl[k]=bad;check(k,witness)
   finally:pl[k]=old
  w=copy.deepcopy(witness);w[eid]['occurrence']['row_cursor']+=1;check('source_occurrence',w)
  assert strict_graph(h,run,rows,witness)==graph
 original.update(ppr=ppr,full_swr=full,tamper=controls)
 return original
base=probe.native_side
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==probe.PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in probe.ASSETS}==probe.ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);paths,meta=probe.fixtures(a);runs=[];probe.native_side=side
 for seed in (99,100):
  for kind in ('grouped','interleaved','shuffled'):
   for scenario in ('full','both'):runs.append(probe.train(a,seed,kind,scenario,True,paths,meta))
 from ziwago.organism.trainer_handoff import runtime_source_sha256
 with a.out.open('x') as f:json.dump(dict(source=probe.PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=probe.ASSETS,chunk=a.chunk,runs=runs,physical_ticks=sum(r['physical_ticks'] for r in runs)),f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',len(runs),sum(r['physical_ticks'] for r in runs))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--fixture-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--chunk',type=int,default=2);run(p.parse_args())
