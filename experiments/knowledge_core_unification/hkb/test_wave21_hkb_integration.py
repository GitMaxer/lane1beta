"""Cross-stage regression: legacy residual transfer respects HKB13 verification."""
from dataclasses import replace
import unittest
import numpy as np
from . import mesh_error_transfer as t
from .mesh_admission import verified_reader
from .test_mesh_attention import panel
from .test_mesh_error import build
from .test_mesh_retention import verify_rows
from .test_wave20_hkb_closeout import observations, pilot

class FrozenVerification(unittest.TestCase):
    def test_old_transfer_refuses_all_three_verify_overlap_paths(self):
        base,_=build(panel()); verification=verify_rows()
        reader=verified_reader(base,"lab",t.CUT,verification,expected=base.generation)
        scope=("lab",base.generation)
        rng=np.random.default_rng(21601)
        fresh=tuple(w for j in range(2) for w in observations(rng.normal(size=(2,256)),"lab",f"fresh-{j}","fresh-topic","support"))
        source=tuple(replace(w,source=verification[0].source if j<2 else w.source) for j,w in enumerate(fresh))
        group=tuple(replace(w,group=verification[0].group) for w in fresh)
        prefix=tuple(replace(w,partition="support",source=f"renamed-{j//2}",group="renamed-topic") for j,w in enumerate(verification[:4]))
        for rows in (source,group,prefix):
            with self.subTest(rows=rows[0].source):
                shadow=t._EffectMemory(*scope,reader=reader)
                keys,baseline=pilot(reader,rows)
                with self.assertRaisesRegex(ValueError,"verification observations"):
                    shadow.acquire(scope,keys,baseline,rows)
                self.assertEqual(shadow.allocation()[0],0)
        shadow=t._EffectMemory(*scope,reader=reader)
        keys,baseline=pilot(reader,fresh)
        pin=shadow.acquire(scope,keys,baseline,fresh)
        changed=shadow.read(scope,keys,baseline,expected=pin)
        np.testing.assert_array_equal(changed[:,1],baseline[:,1])
        shadow.revoke(pin)
        np.testing.assert_array_equal(shadow.read(scope,keys,baseline,expected=None),baseline)
