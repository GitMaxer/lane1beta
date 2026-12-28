"""Explicit CRITICALITY consumer version, old record refusal and import-time aggregate gate."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch

from tools.probes.zano_research import native_factorized_dynamics as legacy
from tools.probes import prepare_wave42_source_qualification as prior
from tools.probes import prepare_wave42_second_safety_source_qualification as prior_second
from tools.probes import prepare_wave42_release_source_qualification as prior_release
from tools.probes import prepare_wave42_p1_source_qualification as prior_p1
from tools.probes import prepare_wave42_p1acls_source_qualification as prior_acls
from tools.probes import prepare_wave42_stepguard_source_qualification as prior_stepguard
from tools.probes import prepare_wave42_criticality_source_qualification as preparation
from tools.probes.zano_research_criticality_b0481df import native_factorized_dynamics as qualified
from ziwago.cortex import moe_cortex

ROOT=Path(__file__).resolve().parents[1]


def fixture_checkout(tmp_path):
    for path in (ROOT/'ziwago').rglob('*.py'):
        dst=tmp_path/path.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dst)
    parent=tmp_path/'tools/probes';original=parent/'zano_research';original.mkdir(parents=True)
    shutil.copyfile(ROOT/'tools/probes/prepare_wave42_source_qualification.py',parent/'prepare_wave42_source_qualification.py')
    shutil.copyfile(ROOT/'tools/probes/prepare_wave42_second_safety_source_qualification.py',parent/'prepare_wave42_second_safety_source_qualification.py')
    shutil.copyfile(ROOT/'tools/probes/prepare_wave42_release_source_qualification.py',parent/'prepare_wave42_release_source_qualification.py')
    shutil.copyfile(ROOT/'tools/probes/prepare_wave42_p1_source_qualification.py',parent/'prepare_wave42_p1_source_qualification.py')
    shutil.copyfile(ROOT/'tools/probes/prepare_wave42_p1acls_source_qualification.py',parent/'prepare_wave42_p1acls_source_qualification.py')
    shutil.copyfile(ROOT/'tools/probes/prepare_wave42_stepguard_source_qualification.py',parent/'prepare_wave42_stepguard_source_qualification.py')
    for name,_,_ in prior.MODULES:
        shutil.copyfile(ROOT/'tools/probes/zano_research'/name,original/name)
    return parent,original,parent/preparation.QUALIFIED_PACKAGE


def import_fixture(root):
    env=os.environ.copy();env['PYTHONPATH']=str(root);env['PYTHONDONTWRITEBYTECODE']='1'
    return subprocess.run([sys.executable,'-c','import tools.probes.zano_research_criticality_b0481df'],cwd=root,env=env,capture_output=True,text=True,timeout=30)


def test_previous_record_refuses_new_and_new_exact_materialization(tmp_path):
    parent,original,target=fixture_checkout(tmp_path)
    with pytest.raises(ValueError,match='unreviewed qualified input bytes: moe_cortex.py'):
        prior.prepare(tmp_path,prior.RECORD_ID)
    assert not (parent/prior.QUALIFIED_PACKAGE).exists()
    with pytest.raises(ValueError,match='unreviewed qualified input bytes: moe_cortex.py'):
        prior_second.prepare(tmp_path,prior_second.RECORD_ID)
    assert not (parent/prior_second.QUALIFIED_PACKAGE).exists()
    with pytest.raises(ValueError,match='unreviewed qualified input bytes: moe_cortex.py'):
        prior_release.prepare(tmp_path,prior_release.RECORD_ID)
    assert not (parent/prior_release.QUALIFIED_PACKAGE).exists()
    with pytest.raises(ValueError,match='unreviewed P1 native runtime package/consumer bytes'):
        prior_p1.prepare(tmp_path,prior_p1.RECORD_ID)
    assert not (parent/prior_p1.QUALIFIED_PACKAGE).exists()
    with pytest.raises(ValueError,match='unreviewed P1ACLS native runtime package/consumer bytes'):
        prior_acls.prepare(tmp_path,prior_acls.RECORD_ID)
    assert not (parent/prior_acls.QUALIFIED_PACKAGE).exists()
    with pytest.raises(ValueError,match='unreviewed STEPGUARD native runtime package/consumer bytes'):
        prior_stepguard.prepare(tmp_path,prior_stepguard.RECORD_ID)
    assert not (parent/prior_stepguard.QUALIFIED_PACKAGE).exists()
    assert preparation.prepare(tmp_path,preparation.RECORD_ID)==target
    assert preparation.prepare(tmp_path,preparation.RECORD_ID)==target
    for name,old,new in prior.MODULES:
        assert hashlib.sha256((original/name).read_bytes()).hexdigest()==old
        expected=(preparation.INIT_OUTPUT_SHA256 if name=='__init__.py' else
                  preparation.QUALIFIED_FACTORIZED_SHA256 if name=='native_factorized_dynamics.py' else new)
        assert hashlib.sha256((target/name).read_bytes()).hexdigest()==expected
    res=import_fixture(tmp_path);assert res.returncode==0,res.stderr
    (target/'held_mesh_replay.py').write_bytes(b'changed')
    with pytest.raises(ValueError,match='unreviewed qualified input bytes'):
        preparation.prepare(tmp_path,preparation.RECORD_ID)
    assert (target/'held_mesh_replay.py').read_bytes()==b'changed'


@pytest.mark.parametrize('bad',['native','consumer','module','helper','record','stale','stale_second','second_helper','stale_release','release_helper','stale_p1','p1_helper','stale_acls','acls_helper','stale_stepguard','stepguard_helper'])
def test_new_materialization_refuses_unreviewed_or_stale_before_writes(tmp_path,bad):
    parent,original,target=fixture_checkout(tmp_path);record=preparation.RECORD_ID
    if bad=='native':
        p=tmp_path/'ziwago/cortex/moe_cortex.py';p.write_bytes(p.read_bytes()+b'\n')
    elif bad=='consumer':
        p=tmp_path/'ziwago/cortex/spiking_language.py';p.write_bytes(p.read_bytes()+b'\n')
    elif bad=='module':(original/'held_mesh_replay.py').write_bytes(b'changed')
    elif bad=='helper':
        p=parent/'prepare_wave42_source_qualification.py';p.write_bytes(p.read_bytes()+b'\n')
    elif bad in ('stale','stale_second','stale_release','stale_p1','stale_acls','stale_stepguard'):
        name={'stale':prior.QUALIFIED_PACKAGE,'stale_second':prior_second.QUALIFIED_PACKAGE,'stale_release':prior_release.QUALIFIED_PACKAGE,'stale_p1':prior_p1.QUALIFIED_PACKAGE,'stale_acls':prior_acls.QUALIFIED_PACKAGE,'stale_stepguard':prior_stepguard.QUALIFIED_PACKAGE}[bad]
        s=parent/name;s.mkdir();(s/'marker').write_bytes(b'unchanged')
    elif bad=='second_helper':
        p=parent/'prepare_wave42_second_safety_source_qualification.py';p.write_bytes(p.read_bytes()+b'\n')
    elif bad=='release_helper':
        p=parent/'prepare_wave42_release_source_qualification.py';p.write_bytes(p.read_bytes()+b'\n')
    elif bad=='p1_helper':
        p=parent/'prepare_wave42_p1_source_qualification.py';p.write_bytes(p.read_bytes()+b'\n')
    elif bad=='acls_helper':
        p=parent/'prepare_wave42_p1acls_source_qualification.py';p.write_bytes(p.read_bytes()+b'\n')
    elif bad=='stepguard_helper':
        p=parent/'prepare_wave42_stepguard_source_qualification.py';p.write_bytes(p.read_bytes()+b'\n')
    else:record='unknown-record'
    with pytest.raises(ValueError):preparation.prepare(tmp_path,record)
    assert not target.exists()
    if bad in ('stale','stale_second','stale_release','stale_p1','stale_acls','stale_stepguard'):assert (s/'marker').read_bytes()==b'unchanged'


@pytest.mark.parametrize('bad',['native','consumer','helper'])
def test_new_fresh_import_checks_exact_full_aggregate_and_helper_once(tmp_path,bad):
    parent,_,_=fixture_checkout(tmp_path)
    preparation.prepare(tmp_path,preparation.RECORD_ID)
    if bad=='native':p=tmp_path/'ziwago/cortex/moe_cortex.py'
    elif bad=='consumer':p=tmp_path/'ziwago/core/criticality.py'
    else:p=parent/'prepare_wave42_source_qualification.py'
    p.write_bytes(p.read_bytes()+b'\n')
    res=import_fixture(tmp_path)
    assert res.returncode!=0 and 'CRITICALITY Wave42 native runtime package/consumer bytes not qualified' in res.stderr


def test_current_import_and_legacy_moe_guard_distinct(tmp_path):
    previous=torch.get_num_threads();torch.set_num_threads(1)
    try:
        assert hashlib.sha256(Path(moe_cortex.__file__).read_bytes()).hexdigest()==preparation.QUALIFIED_SOURCE_SHA256
        assert prior.runtime_package_sha256(ROOT)==(preparation.QUALIFIED_RUNTIME_PACKAGE_SHA256,preparation.QUALIFIED_RUNTIME_FILE_COUNT)
        assert prior.QUALIFIED_RUNTIME_PACKAGE_SHA256!=preparation.QUALIFIED_RUNTIME_PACKAGE_SHA256
        assert prior_second.QUALIFIED_RUNTIME_PACKAGE_SHA256!=preparation.QUALIFIED_RUNTIME_PACKAGE_SHA256
        assert prior_release.QUALIFIED_RUNTIME_PACKAGE_SHA256!=preparation.QUALIFIED_RUNTIME_PACKAGE_SHA256
        assert prior_p1.QUALIFIED_RUNTIME_PACKAGE_SHA256!=preparation.QUALIFIED_RUNTIME_PACKAGE_SHA256
        assert prior_acls.QUALIFIED_RUNTIME_PACKAGE_SHA256!=preparation.QUALIFIED_RUNTIME_PACKAGE_SHA256
        assert prior_stepguard.QUALIFIED_RUNTIME_PACKAGE_SHA256!=preparation.QUALIFIED_RUNTIME_PACKAGE_SHA256
        assert qualified.NATIVE_SOURCE_SHA256==preparation.QUALIFIED_SOURCE_SHA256
        assert legacy.NATIVE_SOURCE_SHA256==prior.LEGACY_SOURCE_SHA256
        with pytest.raises(ValueError,match='source not qualified'):legacy._source_guard()
        qualified._source_guard()
        # Earlier per-call guards still pin their own MoE bytes; the new
        # generated import also binds this full native consumer aggregate.
    finally:torch.set_num_threads(previous)
