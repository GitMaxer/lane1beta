"""Actual compiler/save/load lineage and semantic metadata admission (CPU)."""
import copy
from dataclasses import asdict,replace
import json
import pytest

from ziwago.cognition.language import trace_corpus as tc
from tools.prepare_trace_corpus import synthetic_rows

SHA='a'*64

def encode(s):
    # Deterministic stand-in only; real native codec assets not used.
    return list(s.encode('utf-8'))

def build(rows):
    return tc.compile_records(rows,encode,tokenizer_sha256=SHA)


def distinct_pair():
    a,b=list(synthetic_rows(2))[::4]
    a['split']=b['split']='train'
    return a,b


def lineage_pair(kind):
    a,b=distinct_pair()
    if kind=='family':b['family_id']=a['family_id']
    elif kind=='scene':b['scene_id']=a['scene_id']
    elif kind=='contrast':b['contrast_group']=a['contrast_group']
    elif kind=='document':b['source_document_id']=a['source_document_id']
    elif kind=='scene-text':
        a.update(text='same complete scene',predicates=[],query_role=None)
        b.update(text=' same complete scene ',predicates=[],query_role=None)
    elif kind=='graph':
        b['text']=a['text']+' Additional detail.'
        b['predicates']=copy.deepcopy(a['predicates'])
    else:raise AssertionError(kind)
    return a,b


def read_bundle(root):
    m=json.loads((root/'manifest.json').read_text())
    rows=[json.loads(line) for s in tc.SPLITS for line in (root/f'{s}.jsonl').read_text().splitlines()]
    return m,rows


def rewrite(root,m,rows,*,summary=True):
    rows.sort(key=lambda r:(r['split'],r['component_id'],r['key']))
    m['records_sha256']=tc._record_stream_digest(rows)
    if summary:
        m['splits']={s:{'records':sum(r['split']==s for r in rows),
                         'families':len({r['component_id'] for r in rows if r['split']==s}),
                         'scored_positions':sum(len(r['teacher']['answer_ids'])+1 for r in rows if r['split']==s)}
                     for s in tc.SPLITS}
    for s in tc.SPLITS:
        (root/f'{s}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows if r['split']==s))
    (root/'manifest.json').write_text(json.dumps(m))
    return m['records_sha256']


@pytest.mark.parametrize('kind',['family','scene','contrast','document','scene-text','graph'])
@pytest.mark.parametrize('new_split',['train','dev'])
def test_exact_lineage_even_self_consistent_rehashed_bundle(tmp_path,kind,new_split):
    corpus=build(lineage_pair(kind))
    assert len(corpus.records)==2 and len({r.component_id for r in corpus.records})==1
    root=tmp_path/'canonical';tc.save_compiled(corpus,root)
    m,rows=read_bundle(root)
    rows[1]['component_id']='b'*64
    rows[1]['split']=new_split
    pin=rewrite(root,m,rows)
    with pytest.raises(ValueError,match=f'Exact {kind} lineage component/split contamination'):
        tc.load_compiled(root,expected_tokenizer_sha256=SHA,expected_records_sha256=pin)


def test_hand_constructed_exact_family_component_cannot_bypass_shard():
    c=build(lineage_pair('family'));a,b=c.records
    with pytest.raises(ValueError,match='Exact family lineage'):
        tc.CompiledCorpus((a,replace(b,component_id='b'*64)),c.manifest).verify_disjoint()


@pytest.mark.parametrize('mutation,regex',[
    (lambda r:r['teacher']['predicates'][0].update(extra_annotation='not materialized'),'predicate fields'),
    (lambda r:r['teacher'].update(foil_ids=[]),'native IDs'),
    (lambda r:r['teacher'].update(query_role_status='unknown'),'query role status'),
    (lambda r:r['teacher'].update(acceptable_ids=r['teacher']['acceptable_ids']*2),'target/foil'),
    (lambda r:r.update(confidence=2.0),'confidence'),
    (lambda r:r.update(annotation_source='human'),'synthetic annotation'),
])
def test_rehashed_malformed_supervision_refused(tmp_path,mutation,regex):
    c=build([distinct_pair()[0]])
    root=tmp_path/'canonical';tc.save_compiled(c,root)
    m,rows=read_bundle(root)
    mutation(rows[0]);pin=rewrite(root,m,rows)
    with pytest.raises(ValueError,match=regex):
        tc.load_compiled(root,expected_tokenizer_sha256=SHA,expected_records_sha256=pin)


@pytest.mark.parametrize('mutation,regex',[
    (lambda m:m['splits']['train'].update(scored_positions=999),'summary'),
    (lambda m:m.update(role_query_status={'unsupported':1}),'summary'),
    (lambda m:m.update(input_count=999),'summary'),
    (lambda m:m.update(provenance=[]),'provenance'),
    (lambda m:m.update(source_revision_missing=999),'missing-source'),
])
def test_rehashed_manifest_inconsistent_metadata_refused(tmp_path,mutation,regex):
    c=build([distinct_pair()[0]])
    root=tmp_path/'canonical';tc.save_compiled(c,root)
    m,rows=read_bundle(root);mutation(m);pin=rewrite(root,m,rows,summary=False)
    with pytest.raises(ValueError,match=regex):
        tc.load_compiled(root,expected_tokenizer_sha256=SHA,expected_records_sha256=pin)


@pytest.mark.parametrize('field',['prompt','answer','role'])
def test_optional_codec_fails_closed_on_valid_id_wrong_text(tmp_path,field):
    c=build([distinct_pair()[0]])
    root=tmp_path/'canonical';tc.save_compiled(c,root)
    m,rows=read_bundle(root);r=rows[0]
    if field=='prompt':
        r['raw']['prompt_ids'][0]=1
        r['key']=tc._record_key(r['raw']['prompt'],tuple(r['raw']['prompt_ids']))
    elif field=='answer':
        r['teacher']['answer_ids'][0]=1
        r['teacher']['acceptable_ids'][0][0]=1
    else:r['teacher']['predicates'][0]['roles'][0]['token_ids'][0]=1
    pin=rewrite(root,m,rows)
    # Pinned digest proves only content identity, not text/token equivalence.
    tc.load_compiled(root,expected_tokenizer_sha256=SHA,expected_records_sha256=pin)
    with pytest.raises(ValueError,match='supplied native codec'):
        tc.load_compiled(root,expected_tokenizer_sha256=SHA,expected_records_sha256=pin,encode=encode)


def test_canonical_duplicate_lineage_roundtrip_and_eos_windows(tmp_path):
    a,b=distinct_pair()
    c=copy.deepcopy(a);c.update(family_id='lost duplicate family',scene_id='lost scene',
        contrast_group='lost contrast',source_document_id=None,source_revision=None)
    # Exact duplicate lineage can contribute to the component identity but
    # not appear among retained rows. Source summaries must allow that.
    corpus=build([a,b,c,copy.deepcopy(c)])
    root=tmp_path/'canonical';tc.save_compiled(corpus,root)
    got=tc.load_compiled(root,expected_tokenizer_sha256=SHA,
                         expected_records_sha256=corpus.manifest['records_sha256'],encode=encode)
    assert got==corpus and got.manifest['duplicates_excluded']==2
    for r in got.records:
        windows=tc.TraceWindows([r],3,context=len(r.raw.prompt_ids))
        scored=[i for x,y,valid,loss in windows for i in y[loss].tolist()]
        assert scored==list(r.teacher.answer_ids)+[tc.EOS_ID]


def test_duplicate_json_keys_not_a_canonical_bundle(tmp_path):
    c=build([distinct_pair()[0]])
    root=tmp_path/'canonical';tc.save_compiled(c,root)
    shard=root/'train.jsonl'
    text=shard.read_text()
    shard.write_text('{"split":"dev",'+text[1:])
    with pytest.raises(ValueError,match='Duplicate compiled JSON key'):
        tc.load_compiled(root,expected_tokenizer_sha256=SHA)


def test_invalid_manifest_save_rejected_without_partial_destination(tmp_path):
    c=build([distinct_pair()[0]])
    m=copy.deepcopy(c.manifest);m['splits']['train']['records']=99
    with pytest.raises(ValueError,match='summary'):
        tc.save_compiled(tc.CompiledCorpus(c.records,m),tmp_path/'not-created')
    assert not (tmp_path/'not-created').exists()


def test_manifest_boolean_count_does_not_equal_integer(tmp_path):
    c=build([distinct_pair()[0]])
    root=tmp_path/'canonical';tc.save_compiled(c,root)
    m,rows=read_bundle(root);m['splits']['train']['records']=True
    pin=rewrite(root,m,rows,summary=False)
    with pytest.raises(ValueError,match='summary'):
        tc.load_compiled(root,expected_tokenizer_sha256=SHA,expected_records_sha256=pin)


@pytest.mark.parametrize('field',['prompt','answer','foil','alternative','role'])
def test_eos_rejected_inside_compiled_content_even_with_recomputed_digest(tmp_path,field):
    c=build([distinct_pair()[0]])
    root=tmp_path/'canonical';tc.save_compiled(c,root)
    m,rows=read_bundle(root);r=rows[0];teacher=r['teacher']
    if field=='prompt':
        r['raw']['prompt_ids'][0]=tc.EOS_ID
        r['key']=tc._record_key(r['raw']['prompt'],tuple(r['raw']['prompt_ids']))
    elif field=='answer':
        teacher['answer_ids'][0]=tc.EOS_ID
        teacher['acceptable_ids'][0][0]=tc.EOS_ID
    elif field=='foil':teacher['foil_ids'][0]=tc.EOS_ID
    elif field=='alternative':teacher['acceptable_ids'].append([tc.EOS_ID])
    else:teacher['predicates'][0]['roles'][0]['token_ids'][0]=tc.EOS_ID
    pin=rewrite(root,m,rows)
    with pytest.raises(ValueError,match='native IDs|span or IDs'):
        tc.load_compiled(root,expected_tokenizer_sha256=SHA,expected_records_sha256=pin)
