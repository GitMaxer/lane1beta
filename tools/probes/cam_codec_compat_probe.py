"""Cross-version exact native archive interoperability; no user checkpoint."""
import argparse,hashlib,importlib.util,json,tempfile
from pathlib import Path
import torch
from test_night02_mesh_recovery_exposure import native_fixture
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research import cam_checkpoint_stream as current
from ziwago.research.cam_typed_checkpoint import attest_typed_storages

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--old-codec',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    assert not a.out.exists()
    # Caller supplies known independently tested exact standalone LXII codec.
    old_bytes=a.old_codec.read_bytes();old_sha=hashlib.sha256(old_bytes).hexdigest()
    if old_sha!="412c5c0e212d178274647dbb05b92ed19e857a6ad15ab2f47f66b2bc06d52b8d":
        raise ValueError("Exact reviewed legacy codec source required; no arbitrary code loading")
    spec=importlib.util.spec_from_file_location('legacy_native_stream',a.old_codec);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    c=native_fixture();initial=c.export_runtime_state();origin=data_sha256(initial);start=int(c.chemistry.tick)
    with tempfile.TemporaryDirectory(prefix='cam_codec_compat_') as d:
        q=Path(d);b=q/'base.pt';t=q/'target.pt';torch.save(initial,b)
        for i in range(4):c.life.present(c,torch.ones(64)*(.05+i*.02),plastic_override=False,hippocampal_learning_override=False)
        target=c.export_runtime_state();finger=data_sha256(target);assert finger!=origin
        torch.save(target,t);sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
        opts=dict(chunk_size=65536,adjacent_refs=True)
        s0=old.create_stream_delta(b,t,q/'old.delta',**opts)
        s1=current.create_stream_delta(b,t,q/'new.delta',**opts)
        assert s0==s1 and (q/'old.delta').read_bytes()==(q/'new.delta').read_bytes()
        ba=attest_typed_storages(initial,b,trusted_sha256=sha(b),disposable=True)
        ta=attest_typed_storages(target,t,trusted_sha256=sha(t),disposable=True)
        s2=current.create_stream_delta(b,t,q/'typed.delta',reference_attestation=ba,target_attestation=ta,**opts)
        def decode(codec,file,out,stats):
            codec.reconstruct_stream_delta(b,file,out,trusted_base_sha256=stats['base_sha256'],trusted_target_sha256=stats['target_sha256'],trusted_delta_sha256=stats['archive_sha256'])
            assert sha(out)==sha(t)
        decode(current,q/'old.delta',q/'new-from-old.pt',s0)
        decode(old,q/'new.delta',q/'old-from-new.pt',s1)
        decode(current,q/'typed.delta',q/'typed-restored.pt',s2)
        try:decode(old,q/'typed.delta',q/'legacy-must-reject.pt',s2)
        except ValueError:legacy_reject=True
        else:raise AssertionError('Legacy codec silently accepted CAMSTRM2')
        assert not (q/'legacy-must-reject.pt').exists()
        restored=torch.load(q/'typed-restored.pt',map_location='cpu',weights_only=True)
        assert data_sha256(restored)==finger
        c.load_runtime_state(initial,remove_missing_attributes=True);assert data_sha256(c.export_runtime_state())==origin
        c.load_runtime_state(restored,remove_missing_attributes=True);assert data_sha256(c.export_runtime_state())==finger
        r=dict(status='EXACT_LEGACY_NATIVE_STREAM_INTEROP',source_sha256=runtime_source_sha256(),legacy_source_sha256=old_sha,
            actual_ticks=int(c.chemistry.tick)-start,base_bytes=b.stat().st_size,target_bytes=t.stat().st_size,generic_bytes=s0['archive_bytes'],
            typed_bytes=s2['archive_bytes'],generic_archive_sha256=s0['archive_sha256'],base_sha256=sha(b),target_sha256=sha(t),typed_archive_sha256=s2['archive_sha256'],
            identical_generic_archive=True,new_reads_old=True,old_reads_new_generic=True,legacy_rejects_typed_without_artifact=legacy_reject,exact_native_restore=True,G3_tested=False,release_permitted=False)
    with a.out.open('x') as out:json.dump(r,out,indent=2,allow_nan=False)
    print(json.dumps(r,indent=2))
if __name__=='__main__':main()
