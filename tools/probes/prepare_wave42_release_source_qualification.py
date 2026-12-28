"""Explicit detached Wave42 release compatibility envelope.

Independent actual source qualification sealed; preserve both old
records/generators and legacy package.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import tempfile
from tools.probes import prepare_wave42_source_qualification as _prior
from tools.probes import prepare_wave42_second_safety_source_qualification as _second

RECORD_ID = 'wave42-release-01d21b2'
QUALIFIED_SOURCE_COMMIT = '01d21b248976b5a705c93d36fb8ff80bc5285da6'
QUALIFIED_EVIDENCE_COMMIT = '79f23a95362ec8d9315a698dc3473e8b53e358d8'
QUALIFIED_RECEIPT_MANIFEST_SHA256 = '62804cf756d1b29fb6716e3f20c81f4d1e47e0b279c8898978600a5995c6d656'
QUALIFIED_PACKAGE = 'zano_research_release_01d21b2'
QUALIFIED_RUNTIME_PACKAGE_SHA256 = 'c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
QUALIFIED_RUNTIME_FILE_COUNT = 233
QUALIFIED_SOURCE_SHA256 = 'df07fc55d8ee81151680e114637df09c09c84961bd102480f178ee8915b216c3'
PRIOR_HELPER_SHA256 = '9ee33156aef1d5d8959e42ddd96484666909c4f85be02210a7c080f5f19cb4f6'
SECOND_HELPER_SHA256 = 'be5a4ead9ca373754751ccd735d13ab67eaeedf68c5c3bc933aa38d720ab6a36'
INIT_APPEND = b'\n# Source-specific consumer admission once per import, not per physical tick.\nimport hashlib as _hashlib\nfrom pathlib import Path as _Path\nfrom tools.probes import prepare_wave42_source_qualification as _prior_setup\nimport ziwago as _ziwago\n\n_root = _Path(__file__).resolve().parents[3]\n_helper = _Path(_prior_setup.__file__).resolve()\nif (_helper != _root / "tools/probes/prepare_wave42_source_qualification.py"\n        or _hashlib.sha256(_helper.read_bytes()).hexdigest() != "9ee33156aef1d5d8959e42ddd96484666909c4f85be02210a7c080f5f19cb4f6"\n        or _Path(_ziwago.__file__).resolve().parent != _root / "ziwago"\n        or _prior_setup.runtime_package_sha256(_root) != ("c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a", 233)):\n    raise ValueError("release Wave42 native runtime package/consumer bytes not qualified")\ndel _hashlib, _Path, _prior_setup, _ziwago, _root, _helper\n'
INIT_OUTPUT_SHA256 = '5a8eaea9c92aa267b11d0f8ba9b3df55f021fd19c9a72c1d7fc4f0e9fa81b2ff'


def _sha(raw):return hashlib.sha256(raw).hexdigest()


def _read_exact(path,expected):
    if path.is_symlink() or not path.is_file():raise ValueError(f'missing or nonregular qualified input: {path.name}')
    raw=path.read_bytes()
    if _sha(raw)!=expected:raise ValueError(f'unreviewed qualified input bytes: {path.name}')
    return raw


def prepare(root:Path,record_id:str)->Path:
    if record_id!=RECORD_ID:raise ValueError('unknown release Wave42 qualification record')
    if len(QUALIFIED_EVIDENCE_COMMIT)!=40 or len(QUALIFIED_RECEIPT_MANIFEST_SHA256)!=64:
        raise ValueError('release Wave42 evidence not sealed')
    root=Path(root).resolve()
    parent=root/'tools/probes';original=parent/'zano_research';target=parent/QUALIFIED_PACKAGE
    if (parent.is_symlink() or original.is_symlink() or target.is_symlink()
            or parent.resolve()!=parent or original.resolve()!=original):
        raise ValueError('qualified source directories must not be symbolic links')
    stale=(parent/_prior.QUALIFIED_PACKAGE,parent/_second.QUALIFIED_PACKAGE)
    if any(p.exists() or p.is_symlink() for p in stale):
        raise ValueError('stale prior Wave42 generated namespace; use a fresh release-source checkout')
    _read_exact(Path(_prior.__file__).resolve(),PRIOR_HELPER_SHA256)
    _read_exact(parent/'prepare_wave42_source_qualification.py',PRIOR_HELPER_SHA256)
    _read_exact(Path(_second.__file__).resolve(),SECOND_HELPER_SHA256)
    _read_exact(parent/'prepare_wave42_second_safety_source_qualification.py',SECOND_HELPER_SHA256)
    _read_exact(root/'ziwago/cortex/moe_cortex.py',QUALIFIED_SOURCE_SHA256)
    if _prior.runtime_package_sha256(root)!=(QUALIFIED_RUNTIME_PACKAGE_SHA256,QUALIFIED_RUNTIME_FILE_COUNT):
        raise ValueError('unreviewed release native runtime package/consumer bytes')
    outputs={}
    for name,old_sha,new_sha in _prior.MODULES:
        raw=_read_exact(original/name,old_sha)
        if name=='native_factorized_dynamics.py':
            marker=_prior.LEGACY_SOURCE_SHA256.encode('ascii')
            if raw.count(marker)!=1:raise ValueError('unexpected legacy source qualification marker')
            raw=raw.replace(marker,QUALIFIED_SOURCE_SHA256.encode('ascii'))
        if _sha(raw)!=new_sha:raise ValueError(f'unreviewed qualified output bytes: {name}')
        if name=='__init__.py':
            raw+=INIT_APPEND
            if _sha(raw)!=INIT_OUTPUT_SHA256:raise ValueError('unreviewed release import gate bytes')
        outputs[name]=raw
    if target.exists():
        if not target.is_dir():raise ValueError('qualified namespace is not a directory')
        names={p.name for p in target.iterdir() if p.name!='__pycache__'}
        if names!=set(outputs):raise ValueError('qualified namespace has unexpected source inventory')
        for name,raw in outputs.items():_read_exact(target/name,_sha(raw))
        return target
    with tempfile.TemporaryDirectory(prefix='wave42-release-qualified-',dir=parent) as tmp:
        stage=Path(tmp)/QUALIFIED_PACKAGE;stage.mkdir()
        for name,raw in outputs.items():(stage/name).write_bytes(raw)
        if target.exists() or target.is_symlink() or any(p.exists() or p.is_symlink() for p in stale):
            raise ValueError('qualified namespace changed during materialization')
        stage.rename(target)
    return target


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--record',required=True,choices=(RECORD_ID,));a=p.parse_args()
    root=Path(__file__).resolve().parents[2];out=prepare(root,a.record)
    print(f'Qualified release detached namespace prepared: {out.name} ({QUALIFIED_RUNTIME_PACKAGE_SHA256})')

if __name__=='__main__':main()
