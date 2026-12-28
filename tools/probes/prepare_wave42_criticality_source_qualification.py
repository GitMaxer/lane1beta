"""Explicit detached Wave42 CRITICALITY compatibility envelope.

Independent actual source qualification sealed; preserve all earlier
records/generators and legacy package.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import tempfile
from tools.probes import prepare_wave42_source_qualification as _prior
from tools.probes import prepare_wave42_second_safety_source_qualification as _second
from tools.probes import prepare_wave42_release_source_qualification as _release
from tools.probes import prepare_wave42_p1_source_qualification as _p1
from tools.probes import prepare_wave42_p1acls_source_qualification as _acls
from tools.probes import prepare_wave42_stepguard_source_qualification as _stepguard

RECORD_ID = 'wave42-criticality-b0481df'
QUALIFIED_SOURCE_COMMIT = 'b0481df5dfde0986ff1686b8be057dc8d1830749'
QUALIFIED_EVIDENCE_COMMIT = '18d4e2b07cc0b15c2e780153defe879ed0e72fd4'
QUALIFIED_RECEIPT_MANIFEST_SHA256 = 'fb5ba07005ff8dde3690527acca44ea8cea4dbe669fbe46a5aaf52e2c5072998'
QUALIFIED_PACKAGE = 'zano_research_criticality_b0481df'
QUALIFIED_RUNTIME_PACKAGE_SHA256 = '87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
QUALIFIED_RUNTIME_FILE_COUNT = 233
QUALIFIED_SOURCE_SHA256 = 'e9be382b084c3362a0b91b920e80ef766a634adf9f653e3f12063db665a2c7d9'
PRIOR_HELPER_SHA256 = '9ee33156aef1d5d8959e42ddd96484666909c4f85be02210a7c080f5f19cb4f6'
SECOND_HELPER_SHA256 = 'be5a4ead9ca373754751ccd735d13ab67eaeedf68c5c3bc933aa38d720ab6a36'
RELEASE_HELPER_SHA256 = '15b3474ffbdac196ea7a487fe6b37e67d31cee13c171d1b6f8b6ea4c8f1de23d'
QUALIFIED_FACTORIZED_SHA256 = '85c5b4007003d1b249fef25dcdcc8f04d8bce65f0ee5fb39d65065eb02fb6caa'
P1_HELPER_SHA256 = '13b68de4cfc3e135f82ee6243dd4f2ed4d341cb4ee5c6ef05b47c50950f658e8'
ACLS_HELPER_SHA256 = '189b3954384a9b6e5865810d5aa6e106f0ce91927effad514020f2418d76d331'
STEPGUARD_HELPER_SHA256 = 'dc39dc9374967feb346dfcd67bb86c32a2af5e9342ae7216efd912cc11b5de84'
INIT_APPEND = b'\n# Source-specific consumer admission once per import, not per physical tick.\nimport hashlib as _hashlib\nfrom pathlib import Path as _Path\nfrom tools.probes import prepare_wave42_source_qualification as _prior_setup\nimport ziwago as _ziwago\n\n_root = _Path(__file__).resolve().parents[3]\n_helper = _Path(_prior_setup.__file__).resolve()\nif (_helper != _root / "tools/probes/prepare_wave42_source_qualification.py"\n        or _hashlib.sha256(_helper.read_bytes()).hexdigest() != "9ee33156aef1d5d8959e42ddd96484666909c4f85be02210a7c080f5f19cb4f6"\n        or _Path(_ziwago.__file__).resolve().parent != _root / "ziwago"\n        or _prior_setup.runtime_package_sha256(_root) != ("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71", 233)):\n    raise ValueError("CRITICALITY Wave42 native runtime package/consumer bytes not qualified")\ndel _hashlib, _Path, _prior_setup, _ziwago, _root, _helper\n'
INIT_OUTPUT_SHA256 = '0ec754404346e3d6f9cafb18475b3ee838016767366c33efe3b9c7cf56f237f1'


def _sha(raw):return hashlib.sha256(raw).hexdigest()


def _read_exact(path,expected):
    if path.is_symlink() or not path.is_file():raise ValueError(f'missing or nonregular qualified input: {path.name}')
    raw=path.read_bytes()
    if _sha(raw)!=expected:raise ValueError(f'unreviewed qualified input bytes: {path.name}')
    return raw


def prepare(root:Path,record_id:str)->Path:
    if record_id!=RECORD_ID:raise ValueError('unknown CRITICALITY Wave42 qualification record')
    if len(QUALIFIED_EVIDENCE_COMMIT)!=40 or len(QUALIFIED_RECEIPT_MANIFEST_SHA256)!=64:
        raise ValueError('CRITICALITY Wave42 evidence not sealed')
    root=Path(root).resolve()
    parent=root/'tools/probes';original=parent/'zano_research';target=parent/QUALIFIED_PACKAGE
    if (parent.is_symlink() or original.is_symlink() or target.is_symlink()
            or parent.resolve()!=parent or original.resolve()!=original):
        raise ValueError('qualified source directories must not be symbolic links')
    stale=(parent/_prior.QUALIFIED_PACKAGE,parent/_second.QUALIFIED_PACKAGE,parent/_release.QUALIFIED_PACKAGE,parent/_p1.QUALIFIED_PACKAGE,parent/_acls.QUALIFIED_PACKAGE,parent/_stepguard.QUALIFIED_PACKAGE)
    if any(p.exists() or p.is_symlink() for p in stale):
        raise ValueError('stale prior Wave42 generated namespace; use a fresh CRITICALITY-source checkout')
    _read_exact(Path(_prior.__file__).resolve(),PRIOR_HELPER_SHA256)
    _read_exact(parent/'prepare_wave42_source_qualification.py',PRIOR_HELPER_SHA256)
    _read_exact(Path(_second.__file__).resolve(),SECOND_HELPER_SHA256)
    _read_exact(parent/'prepare_wave42_second_safety_source_qualification.py',SECOND_HELPER_SHA256)
    _read_exact(Path(_release.__file__).resolve(),RELEASE_HELPER_SHA256)
    _read_exact(parent/'prepare_wave42_release_source_qualification.py',RELEASE_HELPER_SHA256)
    _read_exact(Path(_p1.__file__).resolve(),P1_HELPER_SHA256)
    _read_exact(parent/'prepare_wave42_p1_source_qualification.py',P1_HELPER_SHA256)
    _read_exact(Path(_acls.__file__).resolve(),ACLS_HELPER_SHA256)
    _read_exact(parent/'prepare_wave42_p1acls_source_qualification.py',ACLS_HELPER_SHA256)
    _read_exact(Path(_stepguard.__file__).resolve(),STEPGUARD_HELPER_SHA256)
    _read_exact(parent/'prepare_wave42_stepguard_source_qualification.py',STEPGUARD_HELPER_SHA256)
    _read_exact(root/'ziwago/cortex/moe_cortex.py',QUALIFIED_SOURCE_SHA256)
    if _prior.runtime_package_sha256(root)!=(QUALIFIED_RUNTIME_PACKAGE_SHA256,QUALIFIED_RUNTIME_FILE_COUNT):
        raise ValueError('unreviewed CRITICALITY native runtime package/consumer bytes')
    outputs={}
    for name,old_sha,new_sha in _prior.MODULES:
        raw=_read_exact(original/name,old_sha)
        if name=='native_factorized_dynamics.py':
            marker=_prior.LEGACY_SOURCE_SHA256.encode('ascii')
            if raw.count(marker)!=1:raise ValueError('unexpected legacy source qualification marker')
            raw=raw.replace(marker,QUALIFIED_SOURCE_SHA256.encode('ascii'))
        expected=QUALIFIED_FACTORIZED_SHA256 if name=='native_factorized_dynamics.py' else new_sha
        if _sha(raw)!=expected:raise ValueError(f'unreviewed qualified output bytes: {name}')
        if name=='__init__.py':
            raw+=INIT_APPEND
            if _sha(raw)!=INIT_OUTPUT_SHA256:raise ValueError('unreviewed CRITICALITY import gate bytes')
        outputs[name]=raw
    if target.exists():
        if not target.is_dir():raise ValueError('qualified namespace is not a directory')
        names={p.name for p in target.iterdir() if p.name!='__pycache__'}
        if names!=set(outputs):raise ValueError('qualified namespace has unexpected source inventory')
        for name,raw in outputs.items():_read_exact(target/name,_sha(raw))
        return target
    with tempfile.TemporaryDirectory(prefix='wave42-criticality-qualified-',dir=parent) as tmp:
        stage=Path(tmp)/QUALIFIED_PACKAGE;stage.mkdir()
        for name,raw in outputs.items():(stage/name).write_bytes(raw)
        if target.exists() or target.is_symlink() or any(p.exists() or p.is_symlink() for p in stale):
            raise ValueError('qualified namespace changed during materialization')
        stage.rename(target)
    return target


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--record',required=True,choices=(RECORD_ID,));a=p.parse_args()
    root=Path(__file__).resolve().parents[2];out=prepare(root,a.record)
    print(f'Qualified CRITICALITY detached namespace prepared: {out.name} ({QUALIFIED_RUNTIME_PACKAGE_SHA256})')

if __name__=='__main__':main()
