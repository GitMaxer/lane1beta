"""Partial independent HKB witnesses, never a proof of unobserved values."""
from dataclasses import replace
import unittest

import numpy as np

from ..hkb.contract import LABELS,decode,encode
from .cross_space import extract
from .cross_space_robust import align_consensus
from .cross_space_witness import WitnessRequest,witness_current,witness_priority
from .test_cross_space import packet,witness,world


def witness_world(seed=7201,*,width=4,mode="same_facet",nheld=12,ncal=4):
    nfit=2*width+5
    ne=nfit//4 if mode!="clean" else 0
    nh=min(6,nheld) if mode!="clean" else 0
    fit_facet=(seed//2)%(width//2)
    if mode=="same_facet":
        held_facet=fit_facet
    elif mode=="new_facet":
        held_facet=(fit_facet+1)%(width//2)
    else:
        held_facet=None
    labels=tuple(LABELS[:width//2])
    origins=tuple(f"witness:{i}:{j}" for i in range(nheld) for j in range(len(labels)))
    b,s,a,f,c,h,x,y,rot,t,data=world(seed,width=width,nfit=nfit,ncal=ncal,nhold=nheld,
            noise=.006,fit_exceptions=ne,held_exceptions=nh,
            fit_exception_facet=fit_facet if mode in ("same_facet","new_facet") else None,
            held_exception_facet=held_facet,
            target_training_only=True,extra_origins=origins+("malicious-origin",))
    # Separate synthetic witness observations whose actual read only
    # supplies one facet. These are declared independent source groups in
    # the fixture, not claims about independent physical measurements.
    packets={}
    for i,anchor in enumerate(h):
        global_i=nfit+ncal+i
        for j,label in enumerate(labels):
            left=f"witness:{i}:{j}"
            for g in range(2):
                b.write(witness("right",left,f"entity{global_i:04d}",y[global_i,2*j:2*j+2],
                        f"independent-witness:{i}:{j}:{g}",labels=(label,)))
            packets[anchor,label]=packet("right",left)
    # Rebuild bounded map after fixture creation; partial held witnesses
    # are not accessed by either atlas or CAL.
    a=extract(b,tuple(r.spec for r in a.regions if r.spec.key in ("left","right")))
    m=align_consensus(a,"left","right",fit_anchors=f,validation_anchors=c,
            tolerance=.045,calibration_tolerance=.045,seed=seed)
    full={k:q for k,q in zip(h,s[1].packets[nfit+ncal:],strict=True)}
    return b,a,m,h,labels,packets,full,y[nfit+ncal:],fit_facet,held_facet,nh


class WitnessTests(unittest.TestCase):
    def test_partial_agreement_never_validates_other_facets(self):
        for mode in ("same_facet","new_facet"):
            b,a,m,h,labels,packets,full,y,ff,hf,nh=witness_world(mode=mode)
            self.assertEqual(m.status,"candidate_only")
            selected=witness_priority(a,m.candidate)[0][0]
            self.assertEqual(selected,labels[ff])
            before=b.dumps()
            requests=tuple(WitnessRequest(k,(selected,),packets[k,selected]) for k in h)
            outcome=witness_current(b,a,m.candidate,requests)
            self.assertEqual(outcome.witness_hkb_calls,len(h))
            self.assertEqual(outcome.witness_inspected,len(h))
            for i,p in enumerate(outcome.outcomes):
                self.assertFalse(p.execution_permitted)
                self.assertEqual(p.observed_labels,(selected,))
                self.assertTrue(p.witness_pins)
                self.assertFalse({x[2] for x in p.witness_pins}&{x[2] for x in p.source_map_pins})
                if i<nh and mode=="same_facet":
                    self.assertEqual(p.status,"witness_context_conflict")
                    self.assertFalse(p.candidate_coordinate)
                    self.assertFalse(p.candidate_labels)
                else:
                    self.assertEqual(p.status,"partial_witness_consistent")
                    self.assertNotIn(selected,p.candidate_labels)
                    self.assertEqual(len(p.candidate_coordinate),2)
                    if mode=="new_facet" and i<nh:
                        # Crucial negative: a compatible measured facet gives
                        # no guarantee about a different, unobserved facet.
                        self.assertGreater(np.linalg.norm(np.asarray(p.candidate_coordinate)-
                                      y[i,2*hf:2*hf+2]),.07)
            self.assertEqual(b.dumps(),before)

    def test_full_witness_has_no_unobserved_prediction(self):
        b,a,m,h,labels,packets,full,y,ff,hf,nh=witness_world()
        requests=tuple(WitnessRequest(k,labels,full[k]) for k in h)
        out=witness_current(b,a,m.candidate,requests)
        self.assertEqual(out.witness_hkb_calls,len(h))
        self.assertEqual(sum(r.status=="witness_context_conflict"for r in out.outcomes),nh)
        for i,p in enumerate(out.outcomes):
            self.assertFalse(p.candidate_coordinate)
            np.testing.assert_allclose(p.observed_coordinate,y[i],atol=1e-14)
            self.assertFalse(p.execution_permitted)

    def test_scope_identity_and_hidden_full_target_refusal(self):
        b,a,m,h,labels,packets,full,y,ff,hf,nh=witness_world()
        k=h[0];label=labels[0]
        bad=(
            WitnessRequest(k,(label,),full[k]),
            WitnessRequest(k,(label,),packets[h[1],label]),
            WitnessRequest(k,(label,),packet("left","left:0")),
        )
        expected=("witness_facet_scope_mismatch","witness_identity_mismatch","witness_wrong_context")
        for r,status in zip(bad,expected,strict=True):
            p=witness_current(b,a,m.candidate,(r,)).outcomes[0]
            self.assertEqual(p.status,status)
            self.assertFalse(p.candidate_coordinate)

    def test_same_witness_group_and_stale_map_denied(self):
        b,a,m,h,labels,packets,full,y,ff,hf,nh=witness_world()
        c=m.candidate
        anchor=h[0];label=labels[0];j=0
        # A distinct HKB source ID using the same two independent groups
        # as FIT cannot become an independent applicability witness.
        f=a.region("right").point(c.all_fit_anchors[0])
        target=a.region("left").point(anchor).identity
        for i,pin in enumerate(f.pins):
            b.write(witness("right","malicious-origin",target,y[0,:2],pin[2],
                    source=f"malicious:{i}",labels=(label,)))
        request=WitnessRequest(anchor,(label,),packet("right","malicious-origin"))
        bad=witness_current(b,a,c,(request,)).outcomes[0]
        self.assertEqual(bad.status,"witness_nonindependent_groups")
        self.assertFalse(bad.candidate_coordinate)
        b.revoke(f.pins[0])
        stale=witness_current(b,a,c,(request,))
        self.assertEqual(stale.map_status,"stale_hkb_regions")
        self.assertEqual(stale.witness_hkb_calls,0)


if __name__=="__main__":
    unittest.main()
