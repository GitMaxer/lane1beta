"""Independent Wave20 transfer integrity and compact archive regressions.

Generated panels below exercise valid reader contracts only, not native evidence.
"""
from dataclasses import asdict,replace
import json
from pathlib import Path
import unittest

import numpy as np

from experiments.knowledge_core_unification.hkb import mesh_error_transfer as t
from experiments.knowledge_core_unification.hkb.mesh_error_closeout_audit import audit
from experiments.knowledge_core_unification.hkb.test_mesh_error import build
from experiments.knowledge_core_unification.hkb.test_mesh_attention import panel,HIGH,LOW,ADO,STOP


def observations(prefix,owner,source,group,partition):
    out=[]
    for mode,slope in zip(t.MODES,(.8,.45),strict=True):
        z=[*prefix]
        for _ in range(5):z.append(.1+slope*z[-1])
        out.append(t.Witness.measured(owner,mode,source,group,partition,t.CUT,z))
    return out


def pilot(reader,rows):
    outputs=[]
    for w in rows[::2]:
        session=reader.capture(w.owner,w.cut,w.array()[:2],w.source,expected=reader._generation)
        outputs.append(session.advance(HIGH,expected_pin=session.pin))
    return t._pilot(reader,outputs)


class BoundTransfer(unittest.TestCase):
    def setUp(self):
        self.rows=panel();self.base,self.reader=build(self.rows)
        self.scope=('lab',self.base.generation)
        self.shadow=t._EffectMemory(*self.scope,reader=self.reader)
        r=np.random.default_rng(14067)
        self.support=tuple(w for j in range(2) for w in observations(r.normal(size=(2,256)),
                           'lab',f'fresh-{j}','fresh-group','support'))
        self.keys,self.forecasts=pilot(self.reader,self.support)

    def test_support_derived_from_exact_prefix_and_frozen_reader(self):
        bad=self.keys.copy();bad[0,0]+=1
        with self.assertRaisesRegex(ValueError,'key/baseline mismatch'):
            self.shadow.acquire(self.scope,bad,self.forecasts,self.support)
        target=self.forecasts.copy();target[0,0,0,0]+=1
        with self.assertRaisesRegex(ValueError,'key/baseline mismatch'):
            self.shadow.acquire(self.scope,self.keys,target,self.support)
        self.assertEqual(self.shadow.allocation()[0],0)
        pin=self.shadow.acquire(self.scope,self.keys,self.forecasts,self.support)
        corrected=self.shadow.read(self.scope,self.keys,self.forecasts,expected=pin)
        np.testing.assert_array_equal(corrected[:,1],self.forecasts[:,1])
        payload,meta=self.shadow.allocation();self.assertEqual(payload,21504)
        self.assertGreater(meta,206) # additional source inventory/seal; do not claim old metadata size
        self.shadow.revoke(pin)
        np.testing.assert_array_equal(self.shadow.read(self.scope,self.keys,self.forecasts,expected=None),self.forecasts)

    def test_fit_copies_cannot_be_renamed_as_support(self):
        copied=tuple(replace(w,partition='support',source=f'renamed-{j//2}',group='renamed-group')
                     for j,w in enumerate(self.rows[:4]))
        keys,preds=pilot(self.reader,copied)
        with self.assertRaisesRegex(ValueError,'support overlaps'):
            self.shadow.acquire(self.scope,keys,preds,copied)
        self.assertEqual(self.shadow.allocation()[0],0)

    def test_rehashed_entry_and_old_reader_rejected(self):
        pin=self.shadow.acquire(self.scope,self.keys,self.forecasts,self.support)
        receipt,keys,errors,pins=self.shadow._entry
        changed=keys.copy();changed[0,0]+=1;changed=t._frozen(changed)
        forged=self.shadow._entry_pin(changed,errors,pins)
        self.shadow._entry=(forged,changed,errors,pins)
        with self.assertRaisesRegex(ValueError,'corrupt effect update'):
            self.shadow.read(self.scope,self.keys,self.forecasts,expected=forged)
        self.shadow._entry=(receipt,keys,errors,pins)
        self.base.revise(revoke=(self.rows[0].receipt(),),expected=self.base.generation)
        with self.assertRaisesRegex(ValueError,'stale frozen reader'):
            self.shadow.read(self.scope,self.keys,self.forecasts,expected=pin)
        with self.assertRaisesRegex(ValueError,'stale frozen reader'):
            self.shadow.revoke(pin)

    def test_bound_transfer_full_synthetic_folds(self):
        rows=list(self.rows);rng=np.random.default_rng(14069)
        for i in range(16):rows.extend(observations(rng.normal(size=(2,256)),'lab',f'held-{i}',f'test-{i//2}','test'))
        data=np.stack([np.vstack((w.array()[0],w.array())) for w in rows])
        meta=dict(seed=14069,owner='lab',mesh_sha=t.digest(data),probe={'arms':{k:{'state':asdict(v)} for k,v in
                    [('normal',HIGH),('atp',LOW),('ado',ADO),('empty',STOP)]}},
                  witnesses=[dict(partition=w.partition,topic=w.group,prompt_sha=w.source,
                                  mode=w.context,spikes=[1]*8) for w in rows])
        result=t.evaluate(data,meta)
        json.dumps(result,allow_nan=False)
        self.assertEqual(result['restored'],112);self.assertEqual(result['unique_queries'],16)
        self.assertEqual(result['folds'],8);self.assertEqual(result['payload_bytes'],21504)
        self.assertGreater(result['metadata_bytes'],206)


class Closeout(unittest.TestCase):
    def test_published_terminal_aggregate_arithmetic(self):
        p=Path(__file__).parent/'mesh_evidence'
        actual=audit(p);expected=json.loads((p/'wave20_error_closeout_audit.json').read_text())
        self.assertEqual(actual,expected)
        self.assertEqual(actual['donor_reported_ticks'],2176)
        self.assertFalse(actual['native_replayed_by_audit'])
        self.assertEqual(sum(r['allocation_gate'] for r in actual['rows']),1)
        self.assertEqual(sum(r['guards']['wave19']['pairs'] for r in actual['rows']),8)
        self.assertEqual([r['guards']['wave19']['group_misses'] for r in actual['rows']],[1,8,0])
        self.assertFalse(actual['rows'][-1]['transfer_gate'])
        self.assertEqual(actual['amplitude'][0]['hurt'],1)
