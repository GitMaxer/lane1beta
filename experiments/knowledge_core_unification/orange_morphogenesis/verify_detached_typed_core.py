"""M351 prove minimal typed HDC core has zero native/benchmark dependencies.
Copy only explicit source/test closure into a fresh temporary namespace;
run all targeted tests in a child whose cwd is that namespace. No repo
runtime, candidate native payload or datasets available to imports.
"""
import argparse,ast,hashlib,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
NAMESPACE='experiments.knowledge_core_unification.orange_morphogenesis'
MODULES=(
 'knowledge_numeric_primitives','typed_semantic_microzone','packed_relation_dot',
 'prepared_relation_prefix','sharded_relation_role','typed_relation_composition',
 'hierarchical_source_field','active_source_discovery','active_source_lookahead',
 'dependent_path_lease','dependent_hierarchy_lease','typed_source_journal','typed_journal_segments','typed_segment_manifest','independent_evidence_owner','independent_evidence_journal')
TESTS=(
 'test_typed_semantic_microzone','test_typed_relation_composition','test_prepared_relation_prefix',
 'test_sharded_relation_role','test_sharded_path_fallback','test_relation_source_acquisition',
 'test_relation_source_revision','test_relation_transaction','test_packed_relation_atlas',
 'test_packed_relation_dot','test_hierarchical_source_field','test_incremental_hypernym_degree',
 'test_active_source_discovery','test_active_source_lookahead','test_dependent_path_lease','test_dependent_hierarchy_lease','test_typed_source_journal','test_typed_journal_segments','test_typed_segment_manifest','test_independent_evidence_owner','test_independent_evidence_journal')
LEXICAL_MODULES=('corpus_ppmi_primitives','packed_context_projection','corpus_context_bank','context_composer','lexical_merkle_index','lexical_sense_authority','lexical_path_authority','lexical_path_field','lexical_hierarchy_field','lexical_field_lease','lexical_source_archive','corpus_source_archive','knowledge_bundle','knowledge_generation_store','fast_knowledge_fork','descendant_specificity','growing_corpus_context','observed_projection_basis','projection_basis_archive','independent_projection_charts','projection_chart_repair','projection_basis_archive_v2','projection_repair_lineage')
LEXICAL_TESTS=('test_local_ppmi_geometry','test_packed_context_projection','test_corpus_context_bank','test_lexical_sense_authority','test_lexical_path_authority','test_lexical_path_field','test_lexical_hierarchy_field','test_lexical_field_lease','test_lexical_source_revision','test_lexical_merkle_index','test_lexical_source_archive','test_corpus_source_archive','test_knowledge_bundle','test_knowledge_generation_store','test_fast_knowledge_fork','test_descendant_specificity','test_growing_corpus_context','test_cold_projection_archive','test_cold_projection_archive_v2')
def verify(out,*,lexical=False):
    modules=MODULES+(LEXICAL_MODULES if lexical else ());tests=TESTS+(LEXICAL_TESTS if lexical else ())
    root=Path(__file__).resolve().parent;closure=set(modules);manifest={}
    for n in modules:
        p=root/(n+'.py')
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node,ast.ImportFrom) and node.level==1:
                assert node.module in closure,(n,node.module)
            if isinstance(node,(ast.Import,ast.ImportFrom)) and not getattr(node,'level',0):
                names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module]
                assert all(n.split('.')[0] not in ('ziwago','torch','experiments') for n in names)
        manifest[n+'.py']=hashlib.sha256(p.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix='orange-typed-core-') as tmp:
        base=Path(tmp);dst=base.joinpath(*NAMESPACE.split('.'));dst.mkdir(parents=True)
        for folder in (base/'experiments',base/'experiments'/'knowledge_core_unification',dst):(folder/'__init__.py').write_text('')
        for n in modules+tests:shutil.copyfile(root/(n+'.py'),dst/(n+'.py'))
        code='''import sys,unittest,json
ns="experiments.knowledge_core_unification.orange_morphogenesis."
names=json.loads(sys.argv[1]);suite=unittest.defaultTestLoader.loadTestsFromNames([ns+n for n in names])
r=unittest.TextTestRunner(verbosity=1).run(suite)
for n in sys.modules:
    assert not (n=='torch' or n.startswith('torch.') or n=='ziwago' or n.startswith('ziwago.') or n.startswith(ns+'benchmark_') or n=='sklearn' or n.startswith('sklearn.')),n
print(json.dumps(dict(tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),native_imports=0,benchmark_imports=0)))
sys.exit(not r.wasSuccessful())'''
        env=os.environ.copy()
        # Explicit dependency paths are allowed if outside the checkout;
        # remove repo roots from PYTHONPATH, leaving only installed deps.
        env['PYTHONPATH']=os.pathsep.join(str(Path(v).resolve()) for v in env.get('PYTHONPATH','').split(os.pathsep) if v and not (Path(v).resolve()==root or Path(v).resolve() in root.parents))
        child=subprocess.run([sys.executable,'-c',code,json.dumps(tests)],cwd=base,env=env,capture_output=True,text=True,check=False)
        if child.returncode:
            print(child.stderr);print(child.stdout);child.check_returncode()
        print(child.stderr);result=json.loads(child.stdout.strip().splitlines()[-1])
    record=dict(complete=True,scope='explicit minimal detached '+('typed+lexical' if lexical else 'typed')+' HDC source/test closure; no native, datasets or benchmark imports',source_modules=len(modules),test_modules=len(tests),source_sha256=manifest,**result)
    out.write_text(json.dumps(record,indent=2,sort_keys=True)+'\n');print(record)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--lexical',action='store_true');a=p.parse_args();verify(a.out,lexical=a.lexical)
