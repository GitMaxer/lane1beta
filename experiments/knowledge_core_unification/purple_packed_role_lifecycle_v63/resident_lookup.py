"""Secondary post-qualification check: resident dense lookup (no serial copies).

Unlike primary full lifecycle benchmark, both arms pre-materialize frame state.
Dense reference has only resident FP32 tensors, no per-read byte reconstruction.
Packed uses its full guarded RoleFrame.read; time is component lookup only.
This is not a native owner/SLL/whole-runtime benchmark.
"""
import argparse
import json
from pathlib import Path
import statistics
import time
import torch

from lifecycle import RoleFrame, ReadResult, ROLES, D, SHAPE, native, native_encode, require
from run import load, read_bytes

class ResidentDense:
    def __init__(self, encoder, owner, frame):
        self.owner=owner;self.epoch=1
        self.codes=tuple(torch.from_numpy(native_encode(encoder,tuple(frame[r])).astype('float32')).reshape(SHAPE) for r in ROLES)
        self.bundle=native.bundle_roles(dict(zip(ROLES,self.codes)))
    def read(self,owner,epoch,role):
        require(owner==self.owner and type(epoch) is int and epoch==self.epoch and role in ROLES,'scope')
        raw=native.unbind_role(self.bundle,role)
        scores=tuple(int(torch.dot(raw.reshape(D),2*x.reshape(D)-1)) for x in self.codes)
        winner=scores.index(max(scores))
        trace=native.k_wta_by_block(self.codes[winner])
        return ReadResult(raw,scores,winner,trace,native.token_code_to_projector_column(trace,516))

def run(enc,kernel,cases):
    prepared=[];pairs=0
    for name,seed,source0,source1,f0,f1 in cases:
        d=ResidentDense(enc[seed],name,f1)
        p=RoleFrame(enc[seed],kernel,'packed',name,source0,f0)
        p.edit(p.edit_ticket_fixture('RECIPIENT',source1,f1),source1,f1)
        for role in ROLES:
            require(read_bytes(d.read(name,1,role))==read_bytes(p.read(name,1,role)),'resident ref parity');pairs+=1
        prepared.append((name,d,p))
    values={'resident_dense':[],'packed':[]};checks={k:[] for k in values}
    for i in range(10):
        order=('resident_dense','packed') if i%2==0 else ('packed','resident_dense')
        for mode in order:
            start=time.perf_counter_ns();check=0
            for name,d,p in prepared:
                rec=d if mode=='resident_dense' else p
                for role in ROLES:check+=rec.read(name,1,role).winner
            t=(time.perf_counter_ns()-start)/1e9
            checks[mode].append(check)
            if i>=3:values[mode].append(t)
    require(len({x for v in checks.values() for x in v})==1,'resident timed parity')
    return {'scope':'secondary resident lookup only, not predeclared primary lifecycle timing; 60 prebuilt archived frames x4 roles; dense tensors avoid all deserialization/copies; same exact native operations and all scores; shared CPU activity may affect times',
        'exact_pairs':pairs,'torch_threads':torch.get_num_threads(),'warmups_per_arm':3,'repetitions_per_arm':7,'timed_checksum':checks['packed'][0],
        'seconds':{m:{'all':x,'min':min(x),'median':statistics.median(x),'max':max(x)} for m,x in values.items()}}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();enc,kernel,cases=load(a.archive,a.assets);a.out.write_text(json.dumps(run(enc,kernel,cases),indent=2,sort_keys=True)+'\n')
