"""Detached Wave42 exact HDK245 compatibility record.

No general re-pin, input hash, source overlay or legacy namespace override.
Only immutable independently reviewed evidence admits the exact record.
CPU source compatibility only; no production enable or new semantic claim.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from tools.probes import prepare_wave42_source_qualification as _prior

PRIOR_HELPERS = {'prepare_wave42_criticality_source_qualification.py': '2e24cd496d63b896006d4acca917aed9a36681da73abf46a100afa1c89ab6ff2',
 'prepare_wave42_p1_source_qualification.py': '13b68de4cfc3e135f82ee6243dd4f2ed4d341cb4ee5c6ef05b47c50950f658e8',
 'prepare_wave42_p1acls_source_qualification.py': '189b3954384a9b6e5865810d5aa6e106f0ce91927effad514020f2418d76d331',
 'prepare_wave42_release_source_qualification.py': '15b3474ffbdac196ea7a487fe6b37e67d31cee13c171d1b6f8b6ea4c8f1de23d',
 'prepare_wave42_second_safety_source_qualification.py': 'be5a4ead9ca373754751ccd735d13ab67eaeedf68c5c3bc933aa38d720ab6a36',
 'prepare_wave42_source_qualification.py': '9ee33156aef1d5d8959e42ddd96484666909c4f85be02210a7c080f5f19cb4f6',
 'prepare_wave42_stepguard_source_qualification.py': 'dc39dc9374967feb346dfcd67bb86c32a2af5e9342ae7216efd912cc11b5de84'}
PRIOR_NAMESPACES = ('zano_research_criticality_b0481df',
 'zano_research_lean2_3dda260',
 'zano_research_lean_bd42ed2',
 'zano_research_p1_f9de64a',
 'zano_research_p1acls_155a038',
 'zano_research_release_01d21b2',
 'zano_research_stepguard_736774d')
ORIGINAL_FILES = {'__init__.py': 'b10fe1288ac54fc3c50a58b57d34a471acec2b7eda724d217a790e0f8d7b85ea',
 'audit_compiled_recorded_projection.py': '065a32bdbb71e3cece205bd7352e81f1a1245c2fd29d4723472718b68cab72c0',
 'audit_factorized_dynamics.py': '10a28c0b49ca44bb352532fc660e1598b433acd51ef02babb981cde6c48552fe',
 'audit_factorized_settlement.py': 'e765a1cb287482f0b700400cf96fc3417d0a6c82b3c400fea8da3a778f75003e',
 'audit_recorded_projection.py': '82d8a3e7dd148f880dcacdf04530203c18d2c532d553d79d084e5873a145b59a',
 'compiled_recorded_projection.c': '710680ad57b26e64598635c2a02d7a9036f6e35d274d3b77fa22d6e9f78dccf1',
 'compiled_recorded_projection.py': '1d0dedba991fe8ab72a2bd0bf23386ae6f7bdb00f5f85a9441cf68076f082564',
 'delayed_credit.py': '56164d02e5b579e72a1205facde5d87afb07c1b98e4560748cde4086d8a50d33',
 'held_mesh_replay.py': 'c74ec0bb21f233c7243cb079ef9c2d094024c2adf3745b5d8889803da7699aa8',
 'matched_delayed_learning.py': '539a3fae725f256d423fb417123526cd5ad968f062b5f5fbd98cf9fd01ea5a79',
 'matched_metaplasticity.py': '495d03cffd620411aa3c8b832fa90a2b58cb578b7df4f1080c0eb1485ddfcd34',
 'native_factorized_dynamics.py': '90b2300ffbe679fa5d650728e5e7044954fb6baa8113653016e47076a5be3086',
 'recorded_projection.py': '12c85f66a7cdc4bc28d3e1152c632e82f611543c0833445d24d8d03fbb6515ec'}
HISTORICAL_TEST_FILES = {'nightlab_native_fixtures.py': '7ddfd399efcc9e248f85fd3cf156c2801357ac9fb375bb043c0d4ad553f0a5fd',
 'test_v19_spiking_language.py': 'e02b0068b6d7a9df67f8aedf32188a6c6a5b5fc18900ed8d48da2e5caab9fe47',
 'test_zano_compiled_recorded_projection.py': '678a06642a9b47c65ae3e53773fdba11ff15e4d899c3dd1ae67447b310a7761a',
 'test_zano_delayed_credit.py': '59fa01b38c96f6ee5f4ef8d8cbcda5cb629449b40a0f128e8dee10e79644bd0b',
 'test_zano_factorized_dynamics.py': 'cf7591d4b016d344aadeb0ba997f6d3badb6a88041af869ecf17d314cae80ebb',
 'test_zano_matched_delayed_learning.py': '2ebca307507c6924fc5cef4cdd913f02f19c0a45cb488e9f57f8918d2e6b6b43',
 'test_zano_matched_metaplasticity.py': '8c1aee39a5e90fccf5044c3dd029541bd0c1e8041b3668d4d3cf3e50cf4f0f00',
 'test_zano_recorded_projection.py': 'f4b69a3570c2c89899f015a7bac986a74cf81ae8400646727d72eabf85f3d7ec',
 'test_zano_source_qualification.py': '07ebbc959bdc22cc34b74b5b082871892906b62ff41b0b2f78526f6e70154d15'}
TRAINING_INPUTS = {'train_ziwago_v14_pure_synaptic_dialogue.py': '0c2856826ae6361525219eb4f8f0e568af5b5a93e11dd0f7b0d327f288d5ccee',
 'train_ziwago_v9_gpt2vocab.py': 'b70b36cf65f41c14fa0d731bcf4105f515af089cc74f7490a372f8d0d47d4ac2',
 'training/__init__.py': 'bceb93577f4675875919e1061320b6626bb0499cff8ac8cd2dafd5fd1f17e22d',
 'training/_compat.py': 'a961bd56974e617327df6c3d8b045c0f1f5097c502084b9f0141934d247a97f4',
 'training/legacy/__init__.py': '8e725437c80d7eeaf9de10f19e77c8c4a3390fb02891c39a204d07edc1cfdfb3',
 'training/legacy/train_ziwago_v14_pure_synaptic_dialogue.py': 'd724ea39a4a62ff97e8564357cd3ee3e395a42fcaef05ae1daf0a078b90aec3a',
 'training/legacy/train_ziwago_v9_gpt2vocab.py': 'd8f7fb6a0782321ea5b6bd1c8f4f66538ca0f6e84c6b3ba25707cb62ca4254dc'}
RECORDS = {'wave42-hdk245-682fec6': {'candidate_source_record_sha256': 'd6e432fa514b98d27ff150804ac0ea72ce5d8029e007c2eb81b7dce418bb68bc',
                           'evidence_commit': '8dab5e8cc7b0c5c74eea6c092dceaad8fc672e50',
                           'evidence_manifest_sha256': '25696c5ff8cf2b55f51b48e28bf835d41bd9c816d46a068a0175d23baa33c1ba',
                           'historical_runtime_sha256': '87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',
                           'historical_source_commit': 'e21f0cb24a883749340c5f1c8e00e31f7bf3786c',
                           'init_append': b'\n# Explicit current-source candidate guard, no historical namespace over'
                                          b'ride.\nimport hashlib as _hashlib\nfrom pathlib import Path as _Path\nfrom '
                                          b'tools.probes import prepare_wave42_source_qualification as _setup\nimport'
                                          b' ziwago as _ziwago\n_root=_Path(__file__).resolve().parents[3]\n_helper=_P'
                                          b"ath(_setup.__file__).resolve()\nif (_helper!=_root/'tools/probes/prepare_"
                                          b"wave42_source_qualification.py' or _hashlib.sha256(_helper.read_bytes())"
                                          b".hexdigest()!='9ee33156aef1d5d8959e42ddd96484666909c4f85be02210a7c080f5f"
                                          b"19cb4f6' or _Path(_ziwago.__file__).resolve().parent!=_root/'ziwago' or "
                                          b"_setup.runtime_package_sha256(_root)!=('682fec6b5cbcf68491b84166a13e43f5"
                                          b"62bad154f22b6500392ebf67a77c1c44',245)):\n    raise ValueError('unreviewe"
                                          b'd current hdk245 unapproved audit candidate native package/consumer byte'
                                          b"s')\ndel _hashlib,_Path,_setup,_ziwago,_root,_helper\n",
                           'namespace': 'zano_research_hdk245_682fec6',
                           'output_files': {'__init__.py': '911727181234a2ed7b1162a5cf9803bdcb7c10cc2caa1b3853373905cdc0b884',
                                            'audit_compiled_recorded_projection.py': '065a32bdbb71e3cece205bd7352e81f1a1245c2fd29d4723472718b68cab72c0',
                                            'audit_factorized_dynamics.py': '10a28c0b49ca44bb352532fc660e1598b433acd51ef02babb981cde6c48552fe',
                                            'audit_factorized_settlement.py': 'e765a1cb287482f0b700400cf96fc3417d0a6c82b3c400fea8da3a778f75003e',
                                            'audit_recorded_projection.py': '82d8a3e7dd148f880dcacdf04530203c18d2c532d553d79d084e5873a145b59a',
                                            'compiled_recorded_projection.c': '710680ad57b26e64598635c2a02d7a9036f6e35d274d3b77fa22d6e9f78dccf1',
                                            'compiled_recorded_projection.py': '1d0dedba991fe8ab72a2bd0bf23386ae6f7bdb00f5f85a9441cf68076f082564',
                                            'delayed_credit.py': '56164d02e5b579e72a1205facde5d87afb07c1b98e4560748cde4086d8a50d33',
                                            'held_mesh_replay.py': 'c74ec0bb21f233c7243cb079ef9c2d094024c2adf3745b5d8889803da7699aa8',
                                            'matched_delayed_learning.py': '539a3fae725f256d423fb417123526cd5ad968f062b5f5fbd98cf9fd01ea5a79',
                                            'matched_metaplasticity.py': '495d03cffd620411aa3c8b832fa90a2b58cb578b7df4f1080c0eb1485ddfcd34',
                                            'native_factorized_dynamics.py': '85c5b4007003d1b249fef25dcdcc8f04d8bce65f0ee5fb39d65065eb02fb6caa',
                                            'recorded_projection.py': '12c85f66a7cdc4bc28d3e1152c632e82f611543c0833445d24d8d03fbb6515ec'},
                           'qualification_scope': 'detached-default-path-only',
                           'qualified_moe_sha256': 'e9be382b084c3362a0b91b920e80ef766a634adf9f653e3f12063db665a2c7d9',
                           'qualified_runtime_file_count': 245,
                           'qualified_runtime_sha256': '682fec6b5cbcf68491b84166a13e43f562bad154f22b6500392ebf67a77c1c44',
                           'qualified_source_commit': 'bfd2d180627a2726999c99fc4c1ce162bce93b92',
                           'record_id': 'wave42-hdk245-682fec6',
                           'source_review_sha256': '18343391a8b87829c0d821a7efd290a7c99e4f96ac34ac5742669d194a8b9b5e',
                           'test_output_files': {'nightlab_native_fixtures.py': '7ddfd399efcc9e248f85fd3cf156c2801357ac9fb375bb043c0d4ad553f0a5fd',
                                                 'test_v19_spiking_language.py': 'e02b0068b6d7a9df67f8aedf32188a6c6a5b5fc18900ed8d48da2e5caab9fe47',
                                                 'test_zano_compiled_recorded_projection.py': 'ecd6eb45ebd48806d4a3e62cfe160d6a752e6b3de5b44d2a01211c968944d162',
                                                 'test_zano_delayed_credit.py': 'fd3ed8f07952ebe76a231aed0c74ac60b98b61c4a1be4ba8bb7333631a4680d9',
                                                 'test_zano_factorized_dynamics.py': '446338540ac300f6b9fd2950845e67f0a35d0730863b6c8fd8afddd98332b25c',
                                                 'test_zano_matched_delayed_learning.py': 'b3cee86e2b2f928757f9907ab271e4cb27c92cb7b842ebf8c356b7fa61028905',
                                                 'test_zano_matched_metaplasticity.py': 'b11093b13658381a9a2e2f5d1e0240091e6c38b6bd7f5742cd0a9947c24069f2',
                                                 'test_zano_recorded_projection.py': '3e856f5fe2612e3bc1f1130665cbc75496655c099c80d8f1523b38cb41f00ad6'},
                           'test_substitution_counts': {'nightlab_native_fixtures.py': 0,
                                                        'test_v19_spiking_language.py': 0,
                                                        'test_zano_compiled_recorded_projection.py': 2,
                                                        'test_zano_delayed_credit.py': 1,
                                                        'test_zano_factorized_dynamics.py': 6,
                                                        'test_zano_matched_delayed_learning.py': 1,
                                                        'test_zano_matched_metaplasticity.py': 2,
                                                        'test_zano_recorded_projection.py': 2}}}


# Evidence is separately committed. A complete manifest and all its artifact
# bytes must accompany this record; neither a hash alone nor a test count is an
# admission. The explicitly approved record pins the manifest's exact bytes.
EVIDENCE_DIRECTORY = 'wave42_hdk245_evidence'
OLD_TEST_NAMESPACE = b'zano_research_criticality_b0481df'
EXACT_EVIDENCE_ARTIFACTS = frozenset(('reviewed/COMPARISON.json',
 'reviewed/LOCAL_CANDIDATE.json',
 'reviewed/REPORT_RU.md',
 'reviewed/SHA256SUMS',
 'reviewed/SOURCE_REVIEW.json',
 'reviewed/candidate/audit_compiled_recorded_projection.json.xz',
 'reviewed/candidate/audit_factorized_dynamics.json.xz',
 'reviewed/candidate/audit_factorized_settlement.json',
 'reviewed/candidate/audit_recorded_projection.json',
 'reviewed/candidate/commands.log',
 'reviewed/candidate/credit_suites.json',
 'reviewed/candidate/delayed_credit.json.xz',
 'reviewed/candidate/matched_delayed_learning.json.xz',
 'reviewed/candidate/public_physical.json.xz',
 'reviewed/focused_tests.log',
 'reviewed/history/audit_compiled_recorded_projection.json.xz',
 'reviewed/history/audit_factorized_dynamics.json.xz',
 'reviewed/history/audit_factorized_settlement.json',
 'reviewed/history/audit_recorded_projection.json',
 'reviewed/history/commands.log',
 'reviewed/history/credit_suites.json',
 'reviewed/history/delayed_credit.json.xz',
 'reviewed/history/matched_delayed_learning.json.xz',
 'reviewed/history/public_physical.json.xz',
 'reviewed/physical_receipts.py',
 'reviewed/prepare_candidate.py',
 'reviewed/run_credit_suites.py',
 'reviewed/verify_receipts.py'))


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _exact(path: Path, expected: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'missing or nonregular reviewed input: {path.name}')
    raw = path.read_bytes()
    if _sha(raw) != expected:
        raise ValueError(f'unreviewed input bytes: {path.name}')
    return raw


def _plain_directory(path: Path) -> None:
    if path.is_symlink() or not path.is_dir() or path.resolve() != path:
        raise ValueError(f'missing or nonregular reviewed directory: {path.name}')


def _native_identity(root: Path, record: dict) -> None:
    native = root / 'ziwago'
    _plain_directory(native)
    for directory, dirs, files in os.walk(native, followlinks=False):
        d = Path(directory)
        for name in dirs + files:
            if (d / name).is_symlink():
                raise ValueError(f'nonregular native inventory: {name}')
    _exact(root / 'tools/probes/prepare_wave42_source_qualification.py',
           PRIOR_HELPERS['prepare_wave42_source_qualification.py'])
    _exact(Path(_prior.__file__).resolve(),
           PRIOR_HELPERS['prepare_wave42_source_qualification.py'])
    _exact(native / 'cortex/moe_cortex.py', record['qualified_moe_sha256'])
    if _prior.runtime_package_sha256(root) != (record['qualified_runtime_sha256'], record['qualified_runtime_file_count']):
        raise ValueError('unreviewed HDK245 native runtime package/consumer bytes')


def _validate_previous(root: Path) -> None:
    _plain_directory(root / 'tools/probes')
    _plain_directory(root / 'tools/probes/zano_research')
    _plain_directory(root / 'tests')
    _plain_directory(root / 'training')
    _plain_directory(root / 'training/legacy')
    for name, digest in PRIOR_HELPERS.items():
        _exact(root / 'tools/probes' / name, digest)
    for name, digest in ORIGINAL_FILES.items():
        _exact(root / 'tools/probes/zano_research' / name, digest)
    for name, digest in HISTORICAL_TEST_FILES.items():
        _exact(root / 'tests' / name, digest)
    for name, digest in TRAINING_INPUTS.items():
        _exact(root / name, digest)


def _evidence(root: Path, record: dict) -> None:
    commit, digest = record['evidence_commit'], record['evidence_manifest_sha256']
    if not re.fullmatch(r'[0-9a-f]{40}', commit) or not re.fullmatch(r'[0-9a-f]{64}', digest):
        raise ValueError('HDK245 Wave42 independent evidence not sealed')
    directory = root / 'tools/probes' / EVIDENCE_DIRECTORY
    _plain_directory(directory)
    raw = _exact(directory / 'manifest.json', digest)
    try:
        obj = json.loads(raw)
    except (ValueError,TypeError) as exc:
        raise ValueError('invalid HDK245 evidence manifest') from exc
    fields = {'schema', 'record_id', 'source_commit', 'historical_source_commit',
              'runtime_package_sha256', 'runtime_file_count', 'historical_runtime_sha256',
              'source_review_sha256', 'candidate_source_record_sha256', 'qualification_scope', 'qualifications', 'artifacts'}
    if set(obj) != fields or obj['schema'] != 'wave42-exact-evidence-v1':
        raise ValueError('unreviewed HDK245 evidence manifest schema')
    expected = {'record_id': 'record_id', 'source_commit':'qualified_source_commit',
                'historical_source_commit':'historical_source_commit',
                'runtime_package_sha256':'qualified_runtime_sha256', 'runtime_file_count':'qualified_runtime_file_count',
                'historical_runtime_sha256':'historical_runtime_sha256', 'source_review_sha256':'source_review_sha256',
                'candidate_source_record_sha256':'candidate_source_record_sha256','qualification_scope':'qualification_scope'}
    if any(obj[key] != record[value] for key,value in expected.items()):
        raise ValueError('HDK245 evidence source identity mismatch')
    q = obj['qualifications']
    expected_q = {'audit_commands_exit0': 6, 'source_candidate_reproduction_exit0':True,
                  'public_receipt_command_exit0':True, 'receipt_comparisons_exact_non_timing':6,
                  'matched_learning_visits_exact':576,
                  'public_panels_exact': 6, 'ordered_public_ticks_exact': 48,
                  'public_receipts_exact': True, 'physical_tests_passed':39, 'credit_tests_passed':32}
    if not isinstance(q,dict) or any(type(q.get(key)) is not type(value) or q.get(key) != value for key,value in expected_q.items()):
        raise ValueError('HDK245 evidence incomplete or negative')
    artifacts = obj['artifacts']
    if not isinstance(artifacts,dict) or artifacts.keys() != EXACT_EVIDENCE_ARTIFACTS:
        raise ValueError('HDK245 evidence artifacts incomplete or unexpected')
    present = set()
    for directory_path, dirs, files in os.walk(directory, followlinks=False):
        base = Path(directory_path)
        for name in dirs + files:
            if (base / name).is_symlink():
                raise ValueError('nonregular HDK245 evidence path')
        for name in dirs:
            if (base / name).relative_to(directory).as_posix() not in ('reviewed','reviewed/candidate','reviewed/history'):
                raise ValueError('unexpected HDK245 evidence directory')
        present.update((base/name).relative_to(directory).as_posix() for name in files)
    if present != {'manifest.json', *artifacts}:
        raise ValueError('unexpected HDK245 evidence inventory')
    for name, checksum in artifacts.items():
        if not isinstance(checksum,str) or not re.fullmatch(r'[0-9a-f]{64}',checksum):
            raise ValueError('invalid HDK245 evidence artifact digest')
        _exact(directory / name,checksum)
    # Verify both independent source/consumer review and issued candidate
    # module hashes. These are exact archive identities, not dynamic new pins.
    source_review = json.loads(_exact(directory/'reviewed/SOURCE_REVIEW.json',record['source_review_sha256']))
    candidate = json.loads(_exact(directory/'reviewed/LOCAL_CANDIDATE.json',record['candidate_source_record_sha256']))
    current_runtime = [record['qualified_runtime_sha256'],record['qualified_runtime_file_count']]
    if (source_review['current_runtime'] != current_runtime or candidate['source_runtime'] != current_runtime
            or source_review['current_original_commit'] != record['qualified_source_commit']
            or source_review['historical_commit'] != record['historical_source_commit']
            or candidate['module_hashes'] != record['output_files']
            or source_review['source_delta'] != candidate['source_delta']):
        raise ValueError('candidate runtime/output identity mismatch')
    candidate_namespace = 'tools/probes/zano_research_hdk245_audit_candidate/'
    outputs = source_review['candidate_file_sha256']
    inputs = source_review['original_current_file_sha256']
    if {name:outputs.get(candidate_namespace+name) for name in record['output_files']} != record['output_files']:
        raise ValueError('candidate output bytes do not match independently reviewed manifest')
    for name in record['test_output_files']:
        historical = _exact(root/'tests'/name,HISTORICAL_TEST_FILES[name])
        candidate_raw = historical.replace(OLD_TEST_NAMESPACE,b'zano_research_hdk245_audit_candidate')
        if inputs.get('tests/'+name) != _sha(historical) or outputs.get('tests/'+name) != _sha(candidate_raw):
            raise ValueError('candidate consumer byte identity mismatch')
    for name,digest in TRAINING_INPUTS.items():
        if inputs.get(name) != digest or outputs.get(name) != digest:
            raise ValueError('candidate training byte identity mismatch')



def _payload(root: Path, record: dict) -> dict[str, bytes]:
    # Only the single legacy source hash marker and the reviewed import-time
    # aggregate gate change. Every generated replay module matches the bytes
    # actually exercised by the detached candidate. Historical files untouched.
    result = {}
    original = root / 'tools/probes/zano_research'
    for name, digest in ORIGINAL_FILES.items():
        raw = _exact(original / name,digest)
        if name == 'native_factorized_dynamics.py':
            marker = _prior.LEGACY_SOURCE_SHA256.encode('ascii')
            if raw.count(marker) != 1:
                raise ValueError('unexpected Wave42 legacy source marker')
            raw = raw.replace(marker,record['qualified_moe_sha256'].encode('ascii'))
        elif name == '__init__.py':
            raw += record['init_append']
        if _sha(raw) != record['output_files'][name]:
            raise ValueError(f'unreviewed HDK245 output bytes: {name}')
        result[name] = raw
    for name, digest in record['test_output_files'].items():
        raw = _exact(root / 'tests' / name,HISTORICAL_TEST_FILES[name])
        if raw.count(OLD_TEST_NAMESPACE) != record['test_substitution_counts'][name]:
            raise ValueError('unexpected Wave42 consumer source marker count')
        raw = raw.replace(OLD_TEST_NAMESPACE,record['namespace'].encode('ascii'))
        if _sha(raw) != digest:
            raise ValueError(f'unreviewed HDK245 consumer output bytes: {name}')
        result['qualified_tests/'+name] = raw
    return result


def _inventory_exact(target: Path, output: dict[str,bytes]) -> None:
    _plain_directory(target)
    _plain_directory(target / 'qualified_tests')
    for directory, dirs, files in os.walk(target, followlinks=False):
        d=Path(directory)
        for name in dirs + files:
            if (d / name).is_symlink():
                raise ValueError('nonregular generated HDK245 inventory')
        # Python caches are not qualification source files; refuse all other
        # unexpected paths, including empty non-cache directories.
        for name in dirs:
            if (d / name).relative_to(target).as_posix() not in ('qualified_tests', '__pycache__', 'qualified_tests/__pycache__'):
                raise ValueError('unexpected generated HDK245 directory')
        dirs[:] = [name for name in dirs if name != '__pycache__']
        for name in files:
            if (d / name).relative_to(target).as_posix() not in output:
                raise ValueError('unexpected generated HDK245 source inventory')
    for name, raw in output.items():
        _exact(target / name, _sha(raw))


def prepare(root: Path, record_id: str) -> Path:
    record = RECORDS.get(record_id)
    if record is None:
        raise ValueError('unknown HDK245 Wave42 qualification record')
    root = Path(root).resolve()
    parent = root / 'tools/probes'
    _validate_previous(root)
    _native_identity(root,record)
    _evidence(root,record)
    target = parent / record['namespace']
    other = {r['namespace'] for r in RECORDS.values()} - {record['namespace']}
    stale = tuple(parent / name for name in (*PRIOR_NAMESPACES,'zano_research_hmt12_c552b51','zano_research_nkb260_962bc6c',*sorted(other)))
    if any(p.exists() or p.is_symlink() for p in stale):
        raise ValueError('stale prior or other generated Wave42 namespace; use a fresh checkout')
    output = _payload(root,record)
    if target.exists() or target.is_symlink():
        _inventory_exact(target, output)
        return target
    with tempfile.TemporaryDirectory(prefix='wave42-hdk245-qualified-',dir=parent) as tmp:
        stage=Path(tmp)/target.name
        stage.mkdir()
        for name, raw in output.items():
            dest=stage/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(raw)
        _inventory_exact(stage,output)
        if target.exists() or target.is_symlink() or any(p.exists() or p.is_symlink() for p in stale):
            raise ValueError('Wave42 namespace changed during materialization')
        stage.rename(target)
    return target


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record',required=True,choices=tuple(RECORDS))
    args=p.parse_args()
    path=prepare(Path(__file__).resolve().parents[2],args.record)
    print(f'Qualified exact HDK245 detached namespace: {path.name}')


if __name__ == '__main__':
    main()
