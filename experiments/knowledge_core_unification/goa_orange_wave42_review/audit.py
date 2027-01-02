"""N18 read-only exact Git tree/source review; never materialize qualification.

This is diagnostic only. It reads pinned Git blobs and existing reviewed
record, reports source hash differences and attribution, and cannot admit a
new source record or alter guard/evidence/runtime. No source or repo writes.
"""
from __future__ import annotations
import argparse,ast,hashlib,json,struct,subprocess
from pathlib import Path

CURRENT='f57fbcf0a44a18f90404639d0cd0843a71fa637a'
BASE='d80d96b04a554cd5b6eb88cd7dcd6f97493de5e1'
RECORD='wave42-nkb260-962bc6c'
GUARD='tools/probes/prepare_wave42_nkb260_source_qualification.py'
PRIOR='tools/probes/prepare_wave42_source_qualification.py'
EVIDENCE='tools/probes/wave42_nkb260_evidence/'


def sha(raw):return hashlib.sha256(raw).hexdigest()

def git_blob(raw):return hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()


class Repo:
    def __init__(self,path):self.path=Path(path);self.cache={};self.trees={}
    def git(self,*a):return subprocess.check_output(['git','-C',str(self.path),*a])
    def tree(self,commit):
        if commit not in self.trees:
            entries={}
            for row in self.git('ls-tree','-r','-z',commit).split(b'\0'):
                if not row:continue
                meta,p=row.split(b'\t',1);mode,kind,blob=meta.decode().split();entries[p.decode()]=(mode,kind,blob)
            self.trees[commit]=entries
        return self.trees[commit]
    def raw(self,commit,p):
        mode,kind,blob=self.tree(commit)[p]
        if mode not in('100644','100755')or kind!='blob':raise ValueError('not exact regular Git source blob')
        if blob in self.cache:return self.cache[blob]
        q=self.path/p
        if q.is_file()and not q.is_symlink():
            v=q.read_bytes()
            if git_blob(v)==blob:self.cache[blob]=v;return v
        v=self.git('show',f'{commit}:{p}')
        if git_blob(v)!=blob:raise ValueError('Git blob identity mismatch')
        self.cache[blob]=v;return v
    def sha(self,commit,p):return sha(self.raw(commit,p))if p in self.tree(commit)else None
    def ancestor(self,a,b):return subprocess.run(['git','-C',str(self.path),'merge-base','--is-ancestor',a,b],capture_output=True).returncode


def constants(raw):
    out={}
    for node in ast.parse(raw).body:
        if isinstance(node,ast.Assign)and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            try:out[node.targets[0].id]=ast.literal_eval(node.value)
            except (TypeError,ValueError):pass
    return out


def runtime_hash(hashes):
    """Independent byte-map diagnostic equivalent to sealed guard, not admission."""
    def frame(tag,raw):return tag+struct.pack('>Q',len(raw))+raw
    def string(v):return frame(b's',v.encode('utf-8'))
    h=hashlib.sha256(b'ziwago.trainer-handoff.data.v1\0');h.update(frame(b'd',struct.pack('>Q',len(hashes))))
    for k in sorted(hashes,key=lambda v:hashlib.sha256(string(v)).digest()):h.update(string(k));h.update(string(hashes[k]))
    return h.hexdigest(),len(hashes)


def runtime_paths(repo,commit):
    paths=tuple(sorted(p for p in repo.tree(commit)if p.startswith('ziwago/')and p.endswith('.py')))
    vals={p[len('ziwago/'):]:repo.sha(commit,p)for p in paths}
    return vals


def diff(a,b):
    return {p:{'old':a.get(p),'new':b.get(p),'kind':'added'if p not in a else 'removed'if p not in b else 'modified'}for p in sorted(set(a)|set(b))if a.get(p)!=b.get(p)}


def audit(repo:Repo,current=CURRENT,base=BASE):
    guards=constants(repo.raw(current,GUARD));rec=guards['RECORDS'][RECORD];reviewed=rec['qualified_source_commit'];history=rec['historical_source_commit'];evidence_commit=rec['evidence_commit']
    trees={label:runtime_paths(repo,c)for label,c in (('current',current),('base',base),('reviewed',reviewed),('history',history))}
    expected_paths={}
    for folder,label in (('tools/probes/','PRIOR_HELPERS'),('tools/probes/zano_research/','ORIGINAL_FILES'),('tests/','HISTORICAL_TEST_FILES'),('','TRAINING_INPUTS')):
        for p,want in guards[label].items():expected_paths[folder+p]=want
    guards_rows={p:{'expected':want,'base':repo.sha(base,p),'current':repo.sha(current,p)}for p,want in expected_paths.items()}
    manifest_raw=repo.raw(current,EVIDENCE+'manifest.json');manifest=json.loads(manifest_raw)
    tree_current=repo.tree(current);tree_evidence=repo.tree(evidence_commit);tree_base=repo.tree(base)
    present={p[len(EVIDENCE):]for p in tree_current if p.startswith(EVIDENCE)}
    evidence_blob_compare={p:{'current_blob':tree_current.get(EVIDENCE+p,('', '', None))[2],'sealed_commit_blob':tree_evidence.get(EVIDENCE+p,('', '', None))[2],'base_blob':tree_base.get(EVIDENCE+p,('', '', None))[2]}for p in ('manifest.json',*manifest['artifacts'])}
    source_review=json.loads(repo.raw(current,EVIDENCE+'reviewed/HMT12_SOURCE_REVIEW.json'))
    # Archived broader consumer inventory not all independently checked by
    # NKB260 current gate; classify source-tree differences separately.
    archived={}
    for p,want in source_review['consumer_files'].items():
        cb=tree_current.get(p,('', '', None))[2];bb=tree_base.get(p,('', '', None))[2];rb=repo.tree(reviewed).get(p,('', '', None))[2]
        archived[p]=dict(archived_review_sha256=want,current_blob=cb,base_blob=bb,reviewed_blob=rb,inherited_diff_from_reviewed=cb!=rb and cb==bb,orange_diff_from_base=cb!=bb)
    return dict(current=current,base=base,reviewed=reviewed,history=history,evidence_commit=evidence_commit,base_ancestor_exit=repo.ancestor(base,current),reviewed_ancestor_of_base_exit=repo.ancestor(reviewed,base),expected_runtime=(rec['qualified_runtime_sha256'],rec['qualified_runtime_file_count']),expected_historical_runtime=rec['historical_runtime_sha256'],runtime={k:runtime_hash(v)for k,v in trees.items()},reviewed_to_base=diff(trees['reviewed'],trees['base']),base_to_current=diff(trees['base'],trees['current']),historical_to_reviewed=diff(trees['history'],trees['reviewed']),runtime_file_hashes=trees,guard_sha=repo.sha(current,GUARD),guard_base_sha=repo.sha(base,GUARD),moe_expected=rec['qualified_moe_sha256'],moe_sha=trees['current']['cortex/moe_cortex.py'],guarded_inputs=guards_rows,guarded_input_mismatches=[p for p,v in guards_rows.items()if v['current']!=v['expected']],evidence_manifest_sha=sha(manifest_raw),expected_manifest_sha=rec['evidence_manifest_sha256'],manifest_inventory_exact=present=={'manifest.json',*manifest['artifacts']},evidence_blob_compare=evidence_blob_compare,evidence_blob_mismatches=[p for p,v in evidence_blob_compare.items()if v['current_blob']!=v['sealed_commit_blob']],evidence_base_drift=[p for p,v in evidence_blob_compare.items()if v['current_blob']!=v['base_blob']],sealed_qualification_fields=manifest['qualifications'],archived_review_consumer_inventory=archived,archived_review_consumer_diff_from_base=[p for p,v in archived.items()if v['orange_diff_from_base']],archived_review_consumer_inherited_diff_from_reviewed=[p for p,v in archived.items()if v['inherited_diff_from_reviewed']],source_admission_performed=False,execution_permitted=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--current',default=CURRENT);p.add_argument('--base',default=BASE);a=p.parse_args();print(json.dumps(audit(Repo(a.repo),a.current,a.base),allow_nan=False))


if __name__=='__main__':main()
