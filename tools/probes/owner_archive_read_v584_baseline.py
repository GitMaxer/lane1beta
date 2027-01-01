#!/usr/bin/env python3
"""Check disabled-memo raw decoder against exact V583 reference on same bytes."""
import argparse,importlib,importlib.util,json,random,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes.deep_research.owner_archive.prepared_owner_archive import PreparedOwnerArchive
from tools.probes.deep_research.owner_archive.durable_owner_history import sha,take_file
from tools.probes.deep_research.owner_archive.owner_restore_contract import tensor_layout_sha256
from ziwago.organism.trainer_handoff import data_sha256

def run(work,expected,refdir,out):
    p=refdir/'__init__.py';spec=importlib.util.spec_from_file_location('reference_v583',p,submodule_search_locations=[str(refdir)]);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);Old=importlib.import_module(spec.name+'.prepared_owner_archive').PreparedOwnerArchive
    raw=(work/'manifest.json').read_bytes();assert sha(raw)==expected;data=json.loads(raw);rows=[];rng=random.Random(5843)
    for ordinal,row in enumerate(data['records']):
        for mode,fmt in row['formats'].items():
            b=take_file(work/fmt['file']);old=Old(b,row['scope'],fmt['sha256']);new=PreparedOwnerArchive(b,row['scope'],fmt['sha256']);pairs=[];order=rng.sample(range(len(row['frame_sha256'])),24)
            for rep in range(2):
                for j,i in enumerate(order):
                    q=dict(frame=i,repeat=rep)
                    for k,r in ((('v583',old),('v584_disabled',new)) if (rep+j+ordinal)%2==0 else (('v584_disabled',new),('v583',old))):
                        t=time.perf_counter_ns();frame=r.frame(i);q[k+'_ns']=time.perf_counter_ns()-t
                        assert data_sha256(frame)==row['frame_sha256'][i] and tensor_layout_sha256(frame)==row['layout_sha256'][i]
                    pairs.append(q)
            rows.append(dict(index=row['index'],mode=mode,pairs=pairs))
    out.write_text(json.dumps(dict(reference='d5788f33d0aba3ab96fbce29d59c5fdd60e91515',manifest=expected,reference_module_sha256={p.name:sha(p.read_bytes()) for p in sorted(refdir.glob('*.py'))},rows=rows),indent=2)+'\n')
if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('--work',type=Path,required=True);q.add_argument('--expected',required=True);q.add_argument('--reference',type=Path,required=True);q.add_argument('--out',type=Path,required=True);a=q.parse_args();torch.set_num_threads(1);run(a.work,a.expected,a.reference,a.out)
