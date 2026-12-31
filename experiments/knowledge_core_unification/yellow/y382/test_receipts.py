"""Synthetic adversarial timing and attenuation controls; never native evidence."""
import tempfile,unittest,json
from hashlib import sha256
from pathlib import Path
from copy import deepcopy
import numpy as np
from .receipts import *
from ..y381.receipt import pack


def row(tick, *,p=0,spike=0,mode='keyed',snapshot='initial_unshifted',source='s0',context='A'):
    raw=np.zeros(128,dtype='<f4');raw[p]=1
    src=np.full(128,-1,dtype='<i4');src[p]=0
    basal=np.zeros((2,128),dtype='<f4');basal[0,p]=1
    volt=np.zeros_like(basal);volt[0,p]=2
    threshold=np.ones_like(basal);thr=threshold.copy()
    refr=np.zeros_like(basal);spikes=np.zeros_like(basal);spikes[0,spike]=1
    cue=np.zeros(64,dtype='<f4');cue[0]=1
    lanes={k:pack(v) for k,v in zip(KINDS,(basal,volt,thr,refr,spikes),strict=True)}
    frames=[dict(tick=tick+i,raw=pack(raw),sources=pack(src,'<i4'),current_events=1,active=[0,1],lanes=lanes) for i in range(8)]
    return dict(snapshot=snapshot,source=source,mode=mode,context=context,ids=[1,2],cue='observed fixture',cue_input=pack(cue),input=pack(cue),resolved={'key':[source,context],'proof':'p','pins':['p']},rows=frames,first=0,configured_mass=1.,delivered_mass=8.)

class Receipts(unittest.TestCase):
    def test_explicit_clock_and_types(self):
        a=row(1);self.assertEqual(validate_rows(a,start=0,full=True),a['rows'][0]);b=row(2)
        # Old audit only required contiguity and accepted b as the same arm.
        with self.assertRaisesRegex(ValueError,'frozen snapshot'):validate_rows(b,start=0,full=True)
        a['first']=False
        with self.assertRaises(ValueError):validate_rows(a,start=0,full=True)
        a=row(1);a['rows'][3]['current_events']=True
        with self.assertRaises(ValueError):validate_rows(a,start=0,full=True)
        a=row(1);a['rows'][7]['lanes']['threshold']=pack(np.zeros((2,127)))
        with self.assertRaises(ValueError):validate_rows(a,start=0,full=True)
        a=row(1);a['rows'][3]['sources']=pack(np.full(128,-1,dtype=float),'<f4')
        with self.assertRaises(ValueError):validate_rows(a,start=0,full=True)
    def test_all_tick_specificity_not_event_count(self):
        a=row(1,p=0,spike=0);b=row(1,p=1,spike=0)
        result=attenuation_pair(a,b);self.assertEqual(len(result),8)
        for z in result:
            self.assertEqual(z['current_counts'],(1,1));self.assertEqual(z['spike_disagreement'],0)
            self.assertAlmostEqual(z['basal_relative'],np.sqrt(2));self.assertEqual(z['comparator_proxy_disagreement'],2)
            self.assertEqual(z['mesh_source_disagreement'],2);self.assertAlmostEqual(z['current_mesh_relative'],np.sqrt(2))
        with self.assertRaises(ValueError):attenuation_pair(a,row(2))
    def test_exact_factorial_and_paired_receipt(self):
        subjects=['s0','s1','s2','s3'];rows=[row(1 if ss==STATES[0] else 769,mode=m,snapshot=ss,source=s,context=c) for ss in STATES for s in subjects for c in ('A','D','E') for m in MODES]
        table=validate_held(rows,subjects,0);a=attenuation_summary(table,subjects)
        self.assertFalse(a['runtime_authority']);self.assertEqual(a['snapshots'][STATES[0]]['matched_ticks'],96)
        changed=list(rows);changed[1]=dict(changed[1],ids=[2,3]);
        with self.assertRaisesRegex(ValueError,'changed cue'):validate_held(changed,subjects,0)
        changed=list(rows);changed[1]=dict(changed[1],delivered_mass=7.)
        with self.assertRaisesRegex(ValueError,'delivered dose'):validate_held(changed,subjects,0)
        changed=list(rows);changed[1]=changed[0]
        with self.assertRaises(ValueError):validate_held(changed,subjects,0)
    def test_external_archive_pin(self):
        raw=json.dumps({'capture':{'manifest':{'seed':24801}}}).encode();checks=[{'seed':24801,'local_raw_bytes':len(raw),'local_raw_sha256':sha256(raw).hexdigest()}]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'raw.json';p.write_bytes(raw);self.assertEqual(pinned_document(p,checks)['capture']['manifest']['seed'],24801)
            p.write_bytes(raw+b' ')
            with self.assertRaises(ValueError):pinned_document(p,checks)
    def test_pure_f64_and_equal_norm_oracle(self):
        x=np.arange(256*32,dtype='<f8').reshape(256,32);packed=pack(x,'<f8')
        np.testing.assert_array_equal(unpack(packed),x)
        for bad in (dict(packed,shape=[257,32]),dict(packed,sha256='0'*64)):
            with self.assertRaises(ValueError):unpack(bad)
        z=address(('lab',1,'x'));self.assertEqual(z.shape,(64,));self.assertAlmostEqual(float(np.linalg.norm(z)),1.)
        x=np.arange(64,dtype=float);self.assertAlmostEqual(float(np.linalg.norm(interact(x,z,.75))),float(np.linalg.norm(x)))
        # The entire reader imports without native runtime or torch.
        from . import audit
        self.assertTrue(callable(audit.evaluate))

if __name__=='__main__':unittest.main()
