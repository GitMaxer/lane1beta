"""Receipt-scope regressions independent of native compute or large raw archives."""
import copy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from audit import audit_geometry,audit
from test_chronology import fixture,SHA


def witnessed_rows(mode='assignment_swap',seed=3191):
    rows=list(fixture(mode));start=rows[0];start['seed']=seed;rows[-1]['seed']=seed
    decl=[];loc=[];by={}
    for i,c in enumerate(start['cases']):
        c.update(prompt=f'The north hall. Jack gave to Emma. Case {i}.',source_role='giver',template=0,
                 prompt_ids=[262,5093,6899,13,3619,2921,284,18966,13,100+i])
        raw=c['prompt'].encode();key=c['key'];by[key]=c
        def occurrence(word,role):
            at=raw.index(word.encode());return dict(start=at,end=at+len(word),literal=word,role=role)
        decl.append(dict(source_id=key,raw_sha256=sha256(raw).hexdigest(),prompt=c['prompt'],requested_role='giver',
                         split=c['split'],status='witnessed',template=0,occurrences=[occurrence('Jack','giver'),occurrence('Emma','receiver')]))
        if c['split']!='negative':loc.append(dict(source_id=key,**occurrence('north','event_context')))
    start['source_declaration']=decl;start['context_declaration']=loc
    for r in rows:
        children=(r,) if r['stage']=='scoped_cleanup' else r.get('scoped',()) if r['stage']=='panel' else ()
        for child in children:
            if child.get('geometry') is None:continue
            child['geometry'].update(source_ids=by[child['source']]['prompt_ids'].copy(),context_ids=[5093],
                event_scope='note_transfer_v1|event_location:north',role='giver',span_ids={'giver':[3619],'receiver':[18966]})
            if seed==3079 and mode!='assignment_swap':
                child['geometry'].pop('assignment');child['geometry'].pop('phase')
    return rows

def training(rows):return next(r for r in rows if r['stage']=='scoped_cleanup')
def panel(rows):return next(r for r in rows if r['stage']=='panel' and r['tag']=='post-A')

class GeometryAuditTests(unittest.TestCase):
    def test_nested_true_eval_coverage_and_top_level_swap(self):
        result=audit_geometry(witnessed_rows(),'assignment_swap',3191)
        self.assertEqual(result['counts']['train_geometry'],96)
        self.assertEqual(result['counts']['eval_geometry'],48)
        self.assertTrue(result['all_known_post_geometry'])
    def test_swapped_eval_refused(self):
        rows=witnessed_rows();panel(rows)['scoped'][0]['geometry'].update(assignment='swapped',phase='train')
        with self.assertRaisesRegex(ValueError,'match independently'):audit_geometry(rows,'assignment_swap',3191)
    def test_true_eval_top_level_impostor_refused(self):
        rows=witnessed_rows();training(rows)['geometry'].update(assignment='true',phase='eval')
        with self.assertRaisesRegex(ValueError,'match independently'):audit_geometry(rows,'assignment_swap',3191)
    def test_foreign_source_child_refused(self):
        rows=witnessed_rows();parent=panel(rows);child=parent['scoped'][0];child['source']='train-1'
        with self.assertRaisesRegex(ValueError,'source occurrence'):audit_geometry(rows,'assignment_swap',3191)
    def test_wrong_role_or_location_span_refused(self):
        rows=witnessed_rows();panel(rows)['scoped'][0]['geometry']['context_ids']=[262]
        with self.assertRaisesRegex(RuntimeError,'location span'):audit_geometry(rows,'assignment_swap',3191)
        rows=witnessed_rows();panel(rows)['scoped'][0]['geometry']['span_ids']['giver']=[18966]
        with self.assertRaisesRegex(RuntimeError,'role spans'):audit_geometry(rows,'assignment_swap',3191)
        rows=witnessed_rows();rows[0]['context_declaration'][0]['start']+=1
        with self.assertRaisesRegex(RuntimeError,'literal byte span'):audit_geometry(rows,'assignment_swap',3191)
    def test_actual_query_join_and_hex(self):
        rows=witnessed_rows();panel(rows)['scoped'][0]['geometry']['mixed_q']='b'*64
        with self.assertRaisesRegex(ValueError,'query hash join'):audit_geometry(rows,'assignment_swap',3191)
        rows=witnessed_rows();row=training(rows);row['actual_q_sha']='g'*64;row['geometry']['mixed_q']='g'*64
        with self.assertRaisesRegex(RuntimeError,'query hash join'):audit_geometry(rows,'assignment_swap',3191)
    def test_missing_and_duplicate_held_panel_refused(self):
        rows=witnessed_rows();held=next(r for r in rows if r.get('tag')=='post-A' and r['key'].startswith('held-'));rows.remove(held)
        with self.assertRaisesRegex(ValueError,'complete held'):audit_geometry(rows,'assignment_swap',3191)
        rows=witnessed_rows();i=rows.index(panel(rows));rows.insert(i,copy.deepcopy(rows[i]))
        with self.assertRaisesRegex(ValueError,'independent panel'):audit_geometry(rows,'assignment_swap',3191)
        rows=witnessed_rows();panel(rows)['scoped']=[]
        with self.assertRaisesRegex(ValueError,'missing known'):audit_geometry(rows,'assignment_swap',3191)
    def test_duplicate_geometry_rejected_in_its_actual_phase(self):
        rows=witnessed_rows();i=rows.index(training(rows));rows.insert(i,copy.deepcopy(rows[i]))
        with self.assertRaisesRegex(ValueError,'duplicate cleanup'):audit_geometry(rows,'assignment_swap',3191)
        rows=witnessed_rows();row=panel(rows);row['scoped'].append(copy.deepcopy(row['scoped'][0]))
        with self.assertRaisesRegex(ValueError,'duplicate cleanup'):audit_geometry(rows,'assignment_swap',3191)
    def test_legacy_baseline_explicit(self):
        for mode in ('scope_only','event_geometry'):
            self.assertTrue(audit_geometry(witnessed_rows(mode,3079),mode,3079)['all_known_post_geometry'])
            rows=witnessed_rows(mode,3079);rows[0]['seed']=rows[-1]['seed']=3191
            with self.assertRaisesRegex(ValueError,'match independently'):audit_geometry(rows,mode,3191)
    def test_trusted_raw_digest_checked_before_parsing(self):
        with TemporaryDirectory() as td:
            p=Path(td)/'wrong.jsonl';p.write_text('not JSON\n')
            with self.assertRaisesRegex(RuntimeError,'trusted raw JSONL SHA mismatch'):audit(p,'assignment_swap',3191,expected_raw_sha=SHA)

if __name__=='__main__':unittest.main()
