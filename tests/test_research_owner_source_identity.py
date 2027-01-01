import hashlib,os
from pathlib import Path
import pytest,torch
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.trainer_handoff import runtime_source_sha256 as reference_runtime
from tools.probes.deep_research.owner_archive.owner_source_identity import runtime_source_sha256,native_runtime_source_sha256,archive_package_source_sha256,source_tree_sha256
from tools.probes.deep_research.owner_archive import owner_restore_contract as guard


def reference(root):
    return data_sha256({p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*.py'))})


def test_exact_package_source_fingerprint():
    from tools.probes.deep_research.owner_archive import owner_source_identity
    package=Path(owner_source_identity.__file__).resolve().parent
    assert native_runtime_source_sha256()==reference_runtime()
    assert archive_package_source_sha256()==reference(package)
    assert runtime_source_sha256()==data_sha256(("lane.owner-archive.detached-source.v2",reference_runtime(),reference(package)))


def test_full_bytes_paths_hidden_unicode_add_remove_same_size_mtime_and_symlink(tmp_path):
    for rel,raw in [('a.py',b'one'),('.hidden/д.py',b'old'),('nested/a.py',b'hi'),('ignored.txt',b'x')]:
        p=tmp_path/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    p=tmp_path/'a.py';old=p.stat();base=source_tree_sha256(tmp_path);assert base==reference(tmp_path)
    p.write_bytes(b'two');os.utime(p,ns=(old.st_atime_ns,old.st_mtime_ns));assert p.stat().st_size==old.st_size and p.stat().st_mtime_ns==old.st_mtime_ns
    changed=source_tree_sha256(tmp_path);assert changed==reference(tmp_path) and changed!=base
    p.write_bytes(b'one');assert source_tree_sha256(tmp_path)==base
    new=tmp_path/'added.py';new.write_bytes(b'');assert source_tree_sha256(tmp_path)==reference(tmp_path)!=base;new.unlink();assert source_tree_sha256(tmp_path)==base
    p.rename(tmp_path/'renamed.py');assert source_tree_sha256(tmp_path)==reference(tmp_path)!=base
    try:
        (tmp_path/'link.py').symlink_to(tmp_path/'renamed.py');(tmp_path/'aliasdir').symlink_to(tmp_path/'nested',target_is_directory=True)
    except (OSError,NotImplementedError):pytest.skip('symlinks unavailable')
    assert source_tree_sha256(tmp_path)==reference(tmp_path)
    (tmp_path/'link.py').unlink();(tmp_path/'link.py').symlink_to(tmp_path/'missing.py')
    with pytest.raises(OSError):source_tree_sha256(tmp_path)


def test_matching_directory_refused(tmp_path):
    (tmp_path/'bad.py').mkdir()
    with pytest.raises(ValueError):source_tree_sha256(tmp_path)


def test_layout_short_string_order_exact_bounded_no_tensor_cache():
    def baseline(tree):
        slots={};records=[]
        def visit(v,path):
            if isinstance(v,torch.Tensor):
                slot=slots.setdefault(id(v),len(slots));records.append((path,slot,str(v.dtype),tuple(v.shape),tuple(v.stride())))
            elif type(v) is dict:
                for k in sorted(v,key=data_sha256):visit(v[k],path+(("key",k),))
            elif type(v) in (list,tuple):
                for i,x in enumerate(v):visit(x,path+(("index",i),))
        visit(tree,());return data_sha256(records)
    x=torch.arange(16).reshape(4,4).T;y=x.clone();tree={'\u2603':x,'alias':x,'\u6d77':y,'x'*129:[y,{'nested':x}],2:torch.zeros(3)}
    guard._short_string_key_digest.cache_clear();assert guard.tensor_layout_sha256(tree)==baseline(tree)
    for i in range(500):guard.tensor_layout_sha256({f'k{i}':x})
    assert guard._short_string_key_digest.cache_info().currsize<=256
    tree['alias']=x.clone();assert guard.tensor_layout_sha256(tree)==baseline(tree)
    assert guard._layout_key_digest('x'*129)==data_sha256('x'*129)


def test_source_file_changed_after_bind_with_same_size_mtime_is_refused(monkeypatch,tmp_path):
    from ziwago.config import USSynapseCfg
    from ziwago.core.synapse import GenesisSynapse
    from ziwago.cortex.moe_cortex import export_runtime_tree
    from tools.probes.deep_research.owner_archive.resource_owner_checkpoint import capture,restore_into
    p=tmp_path/'native.py';p.write_bytes(b'old');stamp=p.stat()
    monkeypatch.setattr(guard,'runtime_source_sha256',lambda:source_tree_sha256(tmp_path))
    a=GenesisSynapse(8,16,USSynapseCfg(density=.3),seed=7)
    r=GenesisSynapse(8,16,USSynapseCfg(density=.3),seed=7)
    z=capture(a,'a'*64);head=data_sha256(export_runtime_tree(r));old_dict=vars(r);mask=r.mask
    b=guard.bind_owner_restore(r,expected_head_sha256=head,scope=z.scope,artifact_sha256=z.receipt_sha256,expected_runtime_source_sha256=source_tree_sha256(tmp_path),source_layout_sha256=guard.tensor_layout_sha256(export_runtime_tree(a)))
    p.write_bytes(b'new');os.utime(p,ns=(stamp.st_atime_ns,stamp.st_mtime_ns))
    with pytest.raises(ValueError,match='source version'):restore_into(r,z,z.scope,z.receipt_sha256,binding=b)
    assert vars(r) is old_dict and r.mask is mask and data_sha256(export_runtime_tree(r))==head and not b.consumed


def test_native_only_pin_does_not_authorize_detached_restore():
    from ziwago.config import USSynapseCfg
    from ziwago.core.synapse import GenesisSynapse
    from ziwago.cortex.moe_cortex import export_runtime_tree
    from tools.probes.deep_research.owner_archive.resource_owner_checkpoint import capture
    a=GenesisSynapse(8,16,USSynapseCfg(density=.3),seed=7)
    z=capture(a,'a'*64);head=data_sha256(export_runtime_tree(a));old=vars(a)
    with pytest.raises(ValueError,match='source version'):
        guard.bind_owner_restore(a,expected_head_sha256=head,scope=z.scope,artifact_sha256=z.receipt_sha256,expected_runtime_source_sha256=reference_runtime(),source_layout_sha256=guard.tensor_layout_sha256(export_runtime_tree(a)))
    assert vars(a) is old and data_sha256(export_runtime_tree(a))==head
