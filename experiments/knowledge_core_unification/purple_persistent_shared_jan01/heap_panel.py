"""Fresh process actual persistent/legacy sole M and same-owner tape controls."""
import json,sys,gc,tracemalloc
from pathlib import Path
from time import perf_counter
from .benchmark import Arm
from .tape_panel import setup as tape_setup
from ..purple_integer_issued_query_jan01.world import operations,panel,read_panel
from ..purple_compact_sole_jan01.heap_probe import proc,retained
from ..purple_hkb_fast_tape_jan01.tape import Tape
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..hkb.body import KnowledgeBody
def source(mode):
    gc.collect();tracemalloc.start();base=proc();a=Arm(mode,24701,48,'correlated',24)
    def snap():
        gc.collect();v=proc();return v|dict(allocation=a.allocation())
    cold=snap();tracemalloc.reset_peak();qs=panel(a.f,a.p,24701,4);reads=read_panel(a.f,a.p,24701,8);out=[]
    for q in qs:
        z=a.body.propose_batch(q);assert all(x.status not in ('interference','stale_or_pending')for x in z.frames);out.append(z.stats)
    r,stats=a.body.read_packets(reads);warm=snap();tracemalloc.reset_peak();u=a.update(operations(a.f,a.p,a.r)[0][1]);a.body.propose_batch(qs[0]);refresh=snap();tracemalloc.stop()
    return dict(mode=mode,seed=24701,base=base,cold=cold,warm=warm,refresh=refresh,query=out,read=stats,update=u)
def tape(mode):
    gc.collect();tracemalloc.start();base=proc();w,a=tape_setup(24703,mode,12,8);gc.collect();live=proc()|dict(owner_m=retained(a.gate),same_owner=retained(a.gate,a.tape),full=retained(a))
    # Counterfactual duplicate-owner control constructed separately only
    # after measuring actual same-owner state; never part of source update.
    clone=KnowledgeBody.loads(a.owner.dumps());PersistentAtlas.attach(clone,share_metadata=True);t=Tape(clone)
    assert t.global_proof()==a.tape.tape.global_proof()
    duplicate=proc()|dict(combined=retained(a.gate,clone,t),derived=retained(clone,t))
    del clone,t;gc.collect();after=proc();tracemalloc.stop()
    return dict(mode=mode,seed=24703,base=base,live=live,duplicate_control=duplicate,after=after,chains=len(a.tape.tape.chains),events=len(a.tape.tape.events))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode.startswith('tape_'):x=tape(mode.split('_')[1])
    else:x=source(mode)
    Path(__file__).with_name('heap_'+mode+'.json').write_text(json.dumps(x,indent=2)+'\n');print(mode,x.get('warm',x.get('live')),flush=True)
