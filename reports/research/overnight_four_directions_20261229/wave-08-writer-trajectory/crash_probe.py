"""Simulate a missing post-writer commit record on actual native trainer owner."""
import argparse,copy,json,subprocess
from pathlib import Path
import torch
import probe
from direct import build_graph,path,thash
from strict import strict_graph,dispatch
from bind_hashes import writer_graph,validated_witness
from byte_window import digest
base=probe.native_side
def side(c,run,rows,witness):
 out=base(c,run,rows,witness);h=c.life.hippo.episodic
 graph=writer_graph(h,run,rows,witness);assert graph==out['graph']
 # Cut journal immediately before last observed accepted owner, as if terminal
 # native storage succeeded yet durable post-call verification did not finish.
 idx=max(i for i,r in enumerate(rows) if r['stores'][0].get('eid') in graph['owners'])
 eid=rows[idx]['stores'][0]['eid'];prefix=rows[:idx]
 assert eid in build_graph(h,witness)['owners']
 weak=build_graph(h,witness);candidate=writer_graph(h,run,prefix,witness)
 excluded=set(weak['owners'])-set(candidate['owners']);assert eid in excluded
 assert all(all(x not in excluded for x in (a,b)) for a,b in candidate['next'].items())
 before=h.vsa_dht.gamma_tick_counter
 try:
  dispatch(h,run,prefix,validated_witness(prefix,witness),path(graph,eid,'reverse',4),'reverse',4)
  raise AssertionError('uncommitted owner replayed')
 except ValueError:pass
 assert h.vsa_dht.gamma_tick_counter==before
 # All rows restored: exact graph. A row-based cut is a simulation, not disk-crash test.
 assert writer_graph(h,run,rows,witness)==graph
 out['crash_control']=dict(cut_index=idx,eid=eid,excluded=sorted(excluded),edges_before=len(graph['next']),edges_after=len(candidate['next']),gamma_unchanged=True,restored=True)
 return out
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==probe.PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in probe.ASSETS}==probe.ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);paths,meta=probe.fixtures(a);runs=[];probe.native_side=side
 for seed in (101,102):
  for scenario in ('full','both'):runs.append(probe.train(a,seed,'interleaved',scenario,True,paths,meta))
 from ziwago.organism.trainer_handoff import runtime_source_sha256
 with a.out.open('x') as f:json.dump(dict(source=probe.PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=probe.ASSETS,chunk=a.chunk,runs=runs,physical_ticks=sum(r['physical_ticks'] for r in runs)),f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',len(runs),sum(r['physical_ticks'] for r in runs))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--fixture-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--chunk',type=int,default=2);run(p.parse_args())
