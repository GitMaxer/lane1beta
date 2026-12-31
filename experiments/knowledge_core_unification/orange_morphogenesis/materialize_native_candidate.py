"""Explicit detached, UNQUALIFIED Orange native-receiver research copy.

This never edits the repository, produces no reviewed Wave42 namespace and
must not be used as preparation for production/CI qualification. It checks
that the source runtime is exactly the current independently reviewed
233-file package before making a separate no-Git copy with two candidate
files. The actual Wave42 gate naturally rejects the resulting 235-file
package; that is intentional. Evidence requires separate maintainer review.
"""
from __future__ import annotations
import argparse,hashlib,json,shutil,struct,tempfile
from pathlib import Path

REVIEWED=('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
CANDIDATE=('f0102d09b7a206eef8a50ba5a56209d72b80e307a56359c4ab142f5e47f3eb1e',235)
PAYLOADS={'source_qualified_afferent.py':'4e983d4ce4f16583ebd68ad2a773f01a7259a9bdcbae40bef04d12cbc76ccffd','phase_source_afferent.py':'0668d70457fc4e462ad4ba377a81727d3dec684fb8e005c867894a2ac3d3a1c6'}
MARKER='ORANGE_NATIVE_CANDIDATE_UNQUALIFIED.json'
REL=Path('experiments/knowledge_core_unification/orange_morphogenesis/native_candidate_payload')

def sha(raw):return hashlib.sha256(raw).hexdigest()

def runtime_digest(root):
    """Independent read-only replication of the existing package hash format.
    Used only to identify the source and research copy, not to authorize either.
    """
    native=Path(root)/'ziwago'
    if not native.is_dir() or native.is_symlink():raise ValueError('missing real package')
    values={}
    for p in native.rglob('*.py'):
        if p.is_symlink() or not p.is_file():raise ValueError('nonregular package member')
        values[p.relative_to(native).as_posix()]=sha(p.read_bytes())
    def frame(t,r):return t+struct.pack('>Q',len(r))+r
    def string(v):return frame(b's',v.encode('utf-8'))
    h=hashlib.sha256(b'ziwago.trainer-handoff.data.v1\0');h.update(frame(b'd',struct.pack('>Q',len(values))))
    for k in sorted(values,key=lambda v:hashlib.sha256(string(v)).digest()):h.update(string(k));h.update(string(values[k]))
    return h.hexdigest(),len(values)

def _real_tree(p):
    if not p.is_dir() or p.is_symlink() or any(q.is_symlink() for q in p.rglob('*')):raise ValueError('research source tree must be real and contained')

def prepare(source,destination):
    src=Path(source).resolve(strict=True);rawdest=Path(destination)
    if rawdest.exists() or rawdest.is_symlink():raise ValueError('fresh explicit destination required')
    dest=rawdest.resolve();parent=dest.parent
    if not parent.is_dir() or src==dest or src in dest.parents or dest in src.parents:raise ValueError('research copy must be outside source tree')
    if runtime_digest(src)!=REVIEWED:raise ValueError('source is not the pinned reviewed 233-file runtime; require separate qualification')
    for name in ('ziwago','experiments'):_real_tree(src/name)
    payload={}
    for name,digest in PAYLOADS.items():
        p=src/REL/name
        if p.is_symlink() or not p.is_file():raise ValueError('missing candidate payload')
        raw=p.read_bytes()
        if sha(raw)!=digest:raise ValueError('candidate payload mismatch')
        if (src/'ziwago/cortex'/name).exists():raise ValueError('candidate already in source package')
        payload[name]=raw
    with tempfile.TemporaryDirectory(prefix='.orange-native-stage-',dir=parent) as tmp:
        stage=Path(tmp)/'copy';stage.mkdir();ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.pyo','.pytest_cache','*.tmp','*.log')
        for name in ('ziwago','experiments'):shutil.copytree(src/name,stage/name,ignore=ignore)
        project=src/'pyproject.toml'
        if project.is_symlink() or not project.is_file():raise ValueError('missing project metadata')
        shutil.copy2(project,stage/'pyproject.toml')
        if runtime_digest(stage)!=REVIEWED:raise ValueError('source changed during copy')
        for name,raw in payload.items():(stage/'ziwago/cortex'/name).write_bytes(raw)
        if runtime_digest(stage)!=CANDIDATE:raise ValueError('unexpected candidate runtime digest')
        marker=dict(status='UNQUALIFIED_RESEARCH_ONLY',source_runtime_sha256=REVIEWED[0],source_runtime_files=REVIEWED[1],candidate_runtime_sha256=CANDIDATE[0],candidate_runtime_files=CANDIDATE[1],candidate_payload_sha256=PAYLOADS,production_qualified=False,wave42_qualified=False,git_checkout=False)
        (stage/MARKER).write_text(json.dumps(marker,indent=2,sort_keys=True)+'\n')
        if runtime_digest(src)!=REVIEWED or dest.exists() or dest.is_symlink():raise ValueError('source/destination changed during preparation')
        stage.rename(dest)
    return marker

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dest',type=Path,required=True);a=p.parse_args();source=Path(__file__).resolve().parents[3];print(json.dumps(prepare(source,a.dest),indent=2,sort_keys=True))
