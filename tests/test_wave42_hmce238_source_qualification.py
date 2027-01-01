"""Independent exact-source HMCE238 record contracts; no historical consumer edits."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest
from tools.probes import prepare_wave42_criticality_source_qualification as historical
from tools.probes import prepare_wave42_hmce238_source_qualification as current

ROOT=Path(__file__).resolve().parents[1]
RECORD_ID='wave42-hmce238-bfe9bde'
RECORD=current.RECORDS[RECORD_ID]
SEALED=bool(re.fullmatch(r'[0-9a-f]{40}',RECORD['evidence_commit']) and
            re.fullmatch(r'[0-9a-f]{64}',RECORD['evidence_manifest_sha256']))


def _copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dst)


@pytest.fixture
def owner(tmp_path):
    for path in (ROOT/'ziwago').rglob('*.py'):
        _copy(path,tmp_path/path.relative_to(ROOT))
    for name in current.PRIOR_HELPERS:
        path=Path('tools/probes')/name
        _copy(ROOT/path,tmp_path/path)
    for name in current.ORIGINAL_FILES:
        path=Path('tools/probes/zano_research')/name
        _copy(ROOT/path,tmp_path/path)
    for name in current.HISTORICAL_TEST_FILES:
        path=Path('tests')/name
        _copy(ROOT/path,tmp_path/path)
    for name in current.TRAINING_INPUTS:
        _copy(ROOT/name,tmp_path/name)
    _copy(ROOT/RECORD['unapproved_active_writer_path'],tmp_path/RECORD['unapproved_active_writer_path'])
    rel=Path('tools/probes')/current.EVIDENCE_DIRECTORY
    shutil.copytree(ROOT/rel,tmp_path/rel)
    return tmp_path


def _target(owner):
    return owner/'tools/probes'/RECORD['namespace']


def _sha(raw):return hashlib.sha256(raw).hexdigest()


def _import(owner):
    env=os.environ.copy()
    env['PYTHONPATH']=str(owner)
    env['PYTHONDONTWRITEBYTECODE']='1'
    return subprocess.run([sys.executable,'-c','import tools.probes.'+RECORD['namespace']],
                          cwd=owner,env=env,capture_output=True,text=True,timeout=60)


def test_old_criticality_guard_still_refuses_exact_new_package(owner):
    with pytest.raises(ValueError,match='unreviewed CRITICALITY native runtime package/consumer bytes'):
        historical.prepare(owner,historical.RECORD_ID)
    assert not (owner/'tools/probes'/historical.QUALIFIED_PACKAGE).exists()
    current._validate_previous(owner)
    current._native_identity(owner,RECORD)
    assert not _target(owner).exists()


def test_rendered_outputs_exact_and_original_unchanged(owner):
    data=current._payload(owner,RECORD)
    assert {name:_sha(data[name]) for name in RECORD['output_files']}==RECORD['output_files']
    for name,digest in RECORD['test_output_files'].items():
        raw=(owner/'tests'/name).read_bytes()
        assert _sha(raw)==current.HISTORICAL_TEST_FILES[name]
        assert data['qualified_tests/'+name]==raw.replace(current.OLD_TEST_NAMESPACE,RECORD['namespace'].encode('ascii'))
        assert _sha(data['qualified_tests/'+name])==digest
    for name,digest in current.ORIGINAL_FILES.items():
        assert _sha((owner/'tools/probes/zano_research'/name).read_bytes())==digest
    writer=RECORD['unapproved_active_writer_path']
    assert _sha((owner/writer).read_bytes())==RECORD['unapproved_active_writer_sha256']
    assert not any('position_writer_guard' in name or name.startswith('experiments/') for name in data)
    assert RECORD['qualification_scope']=='detached-default-path-only'
    assert not _target(owner).exists()


def test_unrecognized_record_refused_before_any_materialization(owner):
    with pytest.raises(ValueError,match='unknown HMCE238'):
        current.prepare(owner,'unreviewed-runtime-sha256')
    assert not _target(owner).exists()


@pytest.mark.parametrize('bad',('moe','consumer','new-dendritic','new-credit','flat-port','writer-guard','writer-link','added','deleted','native-link',
                                'old-helper','historical-helper','old-module','old-test',
                                'training','historical-fixture'))
def test_source_mutations_refuse_before_materialization(owner,bad):
    if bad=='added':
        (owner/'ziwago/core/unknown_source.py').write_bytes(b'# not in sealed package')
    elif bad=='deleted':
        (owner/'ziwago/core/dendritic_binding.py').unlink()
    elif bad=='native-link':
        f=owner/'ziwago/core/unknown_source.py';f.symlink_to(owner/'ziwago/core/sdr.py')
    elif bad=='writer-link':
        f=owner/RECORD['unapproved_active_writer_path'];directory=f.parent
        backup=directory.with_name(directory.name+'-backup');directory.rename(backup);directory.symlink_to(backup,target_is_directory=True)
    else:
        names={
            'moe':'ziwago/cortex/moe_cortex.py','consumer':'ziwago/core/dendrite.py',
            'new-dendritic':'ziwago/core/dendritic_binding.py','new-credit':'ziwago/core/spatiotemporal_credit.py',
            'flat-port':'ziwago/organism/flat.py',
            'writer-guard':RECORD['unapproved_active_writer_path'],
            'old-helper':'tools/probes/prepare_wave42_source_qualification.py',
            'historical-helper':'tools/probes/prepare_wave42_criticality_source_qualification.py',
            'old-module':'tools/probes/zano_research/held_mesh_replay.py',
            'old-test':'tests/test_zano_factorized_dynamics.py',
            'historical-fixture':'tests/nightlab_native_fixtures.py',
            'training':'training/legacy/train_ziwago_v14_pure_synaptic_dialogue.py',
        }
        f=owner/names[bad];f.write_bytes(f.read_bytes()+b'\n# mutation\n')
    with pytest.raises(ValueError,match='unreviewed|nonregular'):
        current.prepare(owner,RECORD_ID)
    assert not _target(owner).exists()


def test_real_evidence_seal_required(owner):
    if not SEALED:
        # This branch is intentionally only usable while drafting; no fake
        # evidence commit or caller-supplied digest grants admission.
        with pytest.raises(ValueError,match='independent evidence not sealed'):
            current.prepare(owner,RECORD_ID)
        assert not _target(owner).exists()
        return
    target=current.prepare(owner,RECORD_ID)
    assert target==_target(owner)
    assert current.prepare(owner,RECORD_ID)==target
    current._inventory_exact(target,current._payload(owner,RECORD))
    ran=_import(owner);assert ran.returncode==0,ran.stderr


@pytest.mark.skipif(not SEALED,reason='requires real sealed evidence commit, not draft')
@pytest.mark.parametrize('bad',('manifest','archive','candidate-source','candidate-output','missing','symlink','extra','old-directory','prior-hmt12','prior-nkb260','other-hdk','local-candidate'))
def test_sealed_evidence_and_stale_directory_are_refused(owner,bad):
    evidence=owner/'tools/probes'/current.EVIDENCE_DIRECTORY
    if bad=='manifest':
        f=evidence/'manifest.json';f.write_bytes(f.read_bytes()+b' ')
    elif bad=='archive':
        f=evidence/'reviewed/COMPARISON.json';f.write_bytes(f.read_bytes()+b' ')
    elif bad=='candidate-source':
        f=evidence/'reviewed/LOCAL_CANDIDATE.json';f.write_bytes(f.read_bytes()+b' ')
    elif bad=='candidate-output':
        f=evidence/'reviewed/SOURCE_REVIEW.json';f.write_bytes(f.read_bytes()+b' ')
    elif bad=='missing':
        (evidence/'reviewed/focused_tests.log').unlink()
    elif bad=='symlink':
        f=evidence/'reviewed/COMPARISON.json'
        f.unlink();f.symlink_to(evidence/'reviewed/REPORT_RU.md')
    elif bad=='extra':
        (evidence/'reviewed/extra.txt').write_text('unexpected')
    else:
        package = {'prior-hmt12':'zano_research_hmt12_c552b51','prior-nkb260':'zano_research_nkb260_962bc6c',
                   'other-hdk':'zano_research_hdk245_682fec6','local-candidate':'zano_research_hmce238_audit_candidate'}.get(bad,historical.QUALIFIED_PACKAGE)
        s=owner/'tools/probes'/package;s.mkdir();(s/'marker').write_text('old')
    with pytest.raises(ValueError):
        current.prepare(owner,RECORD_ID)
    assert not _target(owner).exists()


@pytest.mark.skipif(not SEALED,reason='requires real sealed evidence commit, not draft')
@pytest.mark.parametrize('bad',('module','test-output','extra','symlink'))
def test_existing_generated_bytes_cannot_be_overwritten(owner,bad):
    target=current.prepare(owner,RECORD_ID)
    if bad=='module':
        f=target/'held_mesh_replay.py';f.write_text('mutated')
    elif bad=='test-output':
        f=target/'qualified_tests/test_zano_factorized_dynamics.py';f.write_text('mutated')
    elif bad=='extra':
        f=target/'unreviewed.py';f.write_text('mutated')
    else:
        f=target/'held_mesh_replay.py';f.unlink();f.symlink_to(target/'recorded_projection.py')
    with pytest.raises(ValueError):
        current.prepare(owner,RECORD_ID)
    assert f.exists()
    if bad!='symlink':assert f.read_text()=='mutated'


@pytest.mark.skipif(not SEALED,reason='requires real sealed evidence commit, not draft')
@pytest.mark.parametrize('bad',('native','consumer','new-credit','helper'))
def test_fresh_import_guard_refuses_post_materialization_source_change(owner,bad):
    current.prepare(owner,RECORD_ID)
    assert _import(owner).returncode==0
    path={'native':'ziwago/cortex/moe_cortex.py','consumer':'ziwago/core/dendrite.py',
          'new-credit':'ziwago/core/spatiotemporal_credit.py',
          'helper':'tools/probes/prepare_wave42_source_qualification.py'}[bad]
    f=owner/path;f.write_bytes(f.read_bytes()+b'\n# mutation\n')
    refused=_import(owner)
    assert refused.returncode!=0
    assert 'unreviewed current hmce238 unapproved audit candidate native package/consumer bytes' in refused.stderr
