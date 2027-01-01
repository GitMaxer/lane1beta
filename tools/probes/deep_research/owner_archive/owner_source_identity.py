"""Conservative full Python-source fingerprint with less path-object overhead.

Exact complete file bytes in native and detached-package roots; native root
matches trainer_handoff's reference. Composite domain framing binds both.
No file mtime/size cache, no directory-symlink traversal, no omitted files.
Unreadable directories or matching non-regular entries fail closed. This is
an on-disk source identity, not proof of loaded modules or hardware code.
"""
from __future__ import annotations
import fnmatch,hashlib,os,stat
from ziwago.organism.trainer_handoff import data_sha256


def _raise_walk_error(exc):raise exc


def source_tree_sha256(root):
    root=os.path.abspath(os.fspath(root));records={}
    if not os.path.isdir(root):raise ValueError('owner source root is not a directory')
    for directory,dirs,files in os.walk(root,followlinks=False,onerror=_raise_walk_error):
        relative=os.path.relpath(directory,root)
        prefix='' if relative=='.' else relative.replace(os.sep,'/')+'/'
        # pathlib.rglob('*.py') can surface a matching directory as a path;
        # fail rather than silently dropping it. Regular symlink files follow
        # the same read target as reference Path.read_bytes().
        for name in (*dirs,*files):
            if not fnmatch.fnmatch(name,'*.py'):continue
            path=os.path.join(directory,name)
            if not stat.S_ISREG(os.stat(path).st_mode):raise ValueError('owner source entry is not a regular file')
            with open(path,'rb') as f:
                records[prefix+name]=hashlib.sha256(f.read()).hexdigest()
    return data_sha256(records)


def native_runtime_source_sha256():
    # Resolve the same unchanged ziwago package root as native reference.
    from ziwago.organism import trainer_handoff
    root=os.path.dirname(os.path.dirname(os.path.realpath(trainer_handoff.__file__)))
    return source_tree_sha256(root)


def archive_package_source_sha256():
    return source_tree_sha256(os.path.dirname(os.path.realpath(__file__)))


def runtime_source_sha256():
    # Relocation outside ziwago preserves the sealed native CI fingerprint.
    # Bind *both* actual full on-disk source trees with explicit domain framing;
    # old V581-V585 combined-in-ziwago source receipts require requalification.
    return data_sha256(("lane.owner-archive.detached-source.v2",native_runtime_source_sha256(),archive_package_source_sha256()))
