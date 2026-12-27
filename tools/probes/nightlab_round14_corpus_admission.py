"""Actual trace compiler/loader CPU admission witnesses (no fetched corpus).
Run on exact base and candidate; stand-in UTF-8 codec tests structure only.
"""
from __future__ import annotations
import copy
import hashlib
import inspect
import json
from pathlib import Path
import tempfile

from ziwago.cognition.language import trace_corpus as tc
from ziwago.organism.trainer_handoff import data_sha256
from tools.prepare_trace_corpus import synthetic_rows

SHA='a'*64

def encode(s):return list(s.encode('utf-8'))

def build(rows):return tc.compile_records(rows,encode,tokenizer_sha256=SHA)

def canonical():
    rows=list(synthetic_rows(4))
    # Distinct family splits, exact duplicate discarded after union.
    for i,r in enumerate(rows):r['split']=('train','dev','reserve','train')[i//4]
    duplicate=copy.deepcopy(rows[0]);duplicate.update(family_id='lost duplicate family',
        scene_id='lost duplicate scene',contrast_group='lost duplicate contrast',
        source_revision=None,source_document_id=None)
    return build([*rows,duplicate])


def collect(root):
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


def outcome(root,pin=None,**kw):
    try:
        c=tc.load_compiled(root,expected_tokenizer_sha256=SHA,expected_records_sha256=pin,**kw)
        materialized=tc._record_stream_digest(__import__('dataclasses').asdict(r) for r in c.records)
        return {'accepted':True,'records':len(c.records),'manifest_sha':c.manifest['records_sha256'],
                'materialized_sha':materialized,'materialized_digest_matches':materialized==c.manifest['records_sha256']}
    except Exception as e:
        return {'accepted':False,'error':type(e).__name__,'message':str(e)}


def run():
    report={}
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp);c=canonical();root=base/'canonical';tc.save_compiled(c,root)
        loaded=tc.load_compiled(root,expected_tokenizer_sha256=SHA,
                                expected_records_sha256=c.manifest['records_sha256'])
        assert loaded==c
        windows=[];scored_once=True
        for r in loaded.records:
            ds=tc.TraceWindows([r],3,context=len(r.raw.prompt_ids))
            rows=[ds[i] for i in range(len(ds))]
            windows.extend(rows)
            actual=[i for x,y,v,l in rows for i in y[l].tolist()]
            scored_once &= actual==list(r.teacher.answer_ids)+[tc.EOS_ID]
        report['canonical']={'records_sha':c.manifest['records_sha256'],'lineage_sha':c.manifest['input_lineage_sha256'],
            'manifest':c.manifest,'roundtrip_exact':True,'eos_scored_once':bool(scored_once),
            'windows_sha':data_sha256(windows),
            'file_sha':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}}
        report['witnesses']={}
        # Two exact family members, then fabricate a different component/split,
        # recomputing the record digest and manifest summary as an inconsistent
        # producer might. This is not a signature forgery or bypass.
        a,b=list(synthetic_rows(2))[::4]
        a['split']=b['split']='train';b['family_id']=a['family_id']
        pair=build([a,b])
        for kind in ('family_split','family_shard','unknown_predicate','empty_foil','wrong_role_status',
                     'wrong_manifest','wrong_codec_answer','duplicate_json_key'):
            path=base/kind;tc.save_compiled(pair,path);m,rows=collect(path)
            row=rows[1]
            if kind in ('family_split','family_shard'):
                row['component_id']='b'*64
                if kind=='family_split':row['split']='dev'
            elif kind=='unknown_predicate':row['teacher']['predicates'][0]['extra']='not materialized'
            elif kind=='empty_foil':row['teacher']['foil_ids']=[]
            elif kind=='wrong_role_status':row['teacher']['query_role_status']='unknown'
            elif kind=='wrong_manifest':m['splits']['train']['scored_positions']=999
            elif kind=='wrong_codec_answer':
                row['teacher']['answer_ids'][0]=1;row['teacher']['acceptable_ids'][0][0]=1
            if kind=='duplicate_json_key':
                shard=path/'train.jsonl';text=shard.read_text();shard.write_text('{"split":"dev",'+text[1:])
                pin=m['records_sha256']
            else:pin=rewrite(path,m,rows,summary=kind!='wrong_manifest')
            v=outcome(path,pin)
            if kind=='wrong_codec_answer':
                v={'digest_only':v,'codec_recheck':outcome(path,pin,encode=encode)
                   if 'encode' in inspect.signature(tc.load_compiled).parameters else {'supported':False}}
            report['witnesses'][kind]=v
    return report


if __name__=='__main__':print(json.dumps(run(),sort_keys=True,allow_nan=False))
