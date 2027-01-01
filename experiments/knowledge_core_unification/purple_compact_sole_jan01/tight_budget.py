"""Same initial complete cap chosen from actual sole carriers, no future labels."""
from pathlib import Path
import json
from ..hkb.bound_world import report,read_packet
from ..hkb.superposition import Memory
from ..purple_hkb_public_interface_jan01.interface import BodyInterface
from ..purple_hkb_delta_issuance_jan01.issuance import Write
from ..purple_compact_issued_jan01.benchmark import make
from ..purple_compact_issued_jan01.adapter import Coordinator,common_wire
from .carrier import CodecPolicy
from .gate import CompactGate

def policy(seed,n,mode):
    return CodecPolicy(('sense',),seed,'flat'if mode=='flat'else'compact','direct'if mode=='flat'else'sticky',n*4096+65536)
def run(seed,n,regime):
    calibrated={}
    for mode in ('compact','flat'):
        b,_,_,_=make(seed,n,regime);g=CompactGate(b,policy(seed,n,mode),2**30);calibrated[mode]=g.allocation()['combined']
    cap=max(calibrated.values()) # only initial source data
    b,_,_,_=make(seed,n,regime);m=Memory.acquire(b,('sense',),seed=seed);interface=BodyInterface(m,b)
    raw=common_wire(interface.gate,m,interface.gate.issued.root)
    derived={}
    try:co=Coordinator(interface,seed,n*4096+65536,cap,('sticky',));derived=dict(status='admitted',combined=co.views['sticky'].allocation()['combined'])
    except ValueError as exc:derived=dict(status='refused',reason=str(exc),raw_authority_wire=raw['total'])
    result={}
    for mode in ('compact','flat'):
        b,states,places,_=make(seed,n,regime);g=CompactGate(b,policy(seed,n,mode),cap)
        assert g.issued.current()and g.allocation()['combined']<=cap
        initial=g.allocation();old=g.issued
        w='datum-0000';r=g.write((Write(report('obs-spare','red','spare',states[w],place=places[w]),None),))
        after=g.allocation()
        p=dict(status=r.status,reason=r.reason,epoch=r.source_epoch,after=after,old_stale=not old.current(),same_source_root=r.source_directory==old.source_seal)
        if g.pending:
            p['pending_geometry']=g.read(read_packet('spare',place=places[w])).geometry['status']
            retry=g.resume(budget=cap+4096);p['retry']=retry.status
        assert g.issued.current()and g.issued.generation==old.generation
        p['new_generation_same']=True;p['final']=g.allocation()
        result[mode]=dict(initial=initial,pending_or_admitted=p)
    return dict(seed=seed,n=n,regime=regime,initial_calibration=calibrated,cap=cap,raw_plus_compact=derived,sole=result)
if __name__=='__main__':
    data=[run(21871,48,'mixed'),run(21879,72,'skew')]
    Path(__file__).with_name('tight_budget_results.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))
