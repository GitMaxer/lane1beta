"""Actual Torch role_vsa primitive parity; no physical organism or learned state."""
import argparse,collections,hashlib,importlib.util,json,gzip
from pathlib import Path
import numpy as np
import torch
from factor import *
from run import PIN,parse

ROLE_SHA='aeb74f2ed92a85225a600cb8bff7c874d5b8c861715481a435b5f32885a962ed'

def main(source,archive):
    require(hashlib.sha256(source.read_bytes()).hexdigest()==ROLE_SHA,'native source pin')
    require(hashlib.sha256(archive.read_bytes()).hexdigest()==PIN,'archive pin')
    spec=importlib.util.spec_from_file_location('lane_pinned_role_vsa',source)
    native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    require(tuple(native.ROLE_BLOCK_PERMUTATIONS)==ROLES,'role identity')
    torch.set_num_threads(1)
    actual=native.validate_contract()
    c=collections.Counter()
    def exact(a,b,label):
        # FP32 representation is exact signed integer; compare bytes after explicit FP32 cast.
        require(a.detach().cpu().contiguous().numpy().tobytes()==np.ascontiguousarray(b,dtype=np.float32).tobytes(),label)
        c[label]+=1
    for i,x in enumerate(json.load(gzip.open(archive))['results']):
        if x['kind']!='replacement':continue
        a,b=[parse(z['ids'],x['family']) for z in x['raw_guard']['rows']]
        old={r:code(a[r]) for r in ROLES};new={r:code(b[r]) for r in ROLES}
        to_torch=lambda d:{r:torch.from_numpy(v.astype(np.float32)) for r,v in d.items()}
        old_t,new_t=to_torch(old),to_torch(new)
        for r in ROLES:
            for d,dt in ((old,old_t),(new,new_t)):
                bipolar=2*dt[r]-1
                bound=native.bind_role(bipolar,r)
                exact(bound,slot(d[r],r),'actual_bind_byte_parity')
                exact(native.unbind_role(bound,r),2*d[r]-1,'actual_inverse_byte_parity')
        prev=native.bundle_roles(old_t);expected=native.bundle_roles(new_t)
        rec=Record(str(i),old)
        exact(prev,rec.aggregate,'pre_bundle_byte_parity')
        r='RECIPIENT'
        rec.edit(receipt(rec,r,new[r]),new[r])
        exact(expected,rec.aggregate,'edited_bundle_byte_parity')
        actual_delta=prev+native.bind_role(2*(new_t[r]-old_t[r]),r)
        exact(actual_delta,rec.aggregate,'native_delta_byte_parity')
        for k in ROLES:
            if k!=r:
                exact(old_t[k],rec.read_slot(k),'unchanged_slot_byte_parity')
                # Not asserting old composite unbound read parity: other roles contribute crosstalk.
        rec.edit(receipt(rec,r,old[r]),old[r])
        exact(prev,rec.aggregate,'roundtrip_bundle_byte_parity')
    return dict(scope='Actual role_vsa bind/unbind/bundle CPU Torch source execution, non-native synthetic role codes derived from archived BPE; no physical organism or semantic inference',torch_version=torch.__version__,role_source_sha256=ROLE_SHA,archive_sha256=PIN,operator_manifest=native.operator_manifest(),native_contract=actual,counts=dict(c))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('archive',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(main(a.source,a.archive),indent=2,sort_keys=True)+'\n')
