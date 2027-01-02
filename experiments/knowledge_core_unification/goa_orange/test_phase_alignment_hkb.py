import unittest
from dataclasses import replace
import numpy as np
from .cross_space import RegionSpec,extract
from .test_cross_space import witness,packet
from .phase_alignment_hkb import PhaseAnchor,fit_phase_current,project_phase_current
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS

def fixture(seed=41):
    rng=np.random.default_rng(seed);n=18;d=4;z=.07*np.exp(1j*rng.uniform(-np.pi,np.pi,(n,d)));rot=np.exp(1j*rng.uniform(-np.pi,np.pi,d));p=rng.permutation(d);y=z[:,p]*rot
    coords=[np.stack((a.real,a.imag),axis=-1).reshape(n,-1) for a in (z,y)]
    names=tuple(f'ent{i}'for i in range(n));ctx=('left','right');ids=(*names,*(f'{c}:{i}'for c in ctx for i in range(n)));labels=tuple(LABELS[:d])
    b=KnowledgeBody(f'phase-{seed}',ids,{'loc':('observer','object')});specs=[]
    for c,values in zip(ctx,coords):
        ps=[]
        for i,v in enumerate(values):
            for j in range(2):b.write(witness(c,f'{c}:{i}',names[i],v,f'actor{i}:{j}',labels=labels,source=f'{c}:{i}:{j}'))
            ps.append(packet(c,f'{c}:{i}'))
        specs.append(RegionSpec(c,'scope',c,1,labels,tuple(ps)))
    attrs=extract(b,(specs[0],));by={p.identity:p.anchor for p in attrs.regions[0].points}
    rows=tuple(PhaseAnchor(by[name],tuple(s.packets[i]for s in specs),i)for i,name in enumerate(names))
    return b,tuple(specs),rows[:10],rows[10:14],rows[14:],coords,z,y

class PhaseCurrentTests(unittest.TestCase):
    def test_exact_source_current_and_no_target_read(self):
        for seed in range(3):
            b,s,f,c,h,coords,z,y=fixture(seed);prior=b.dumps();a=fit_phase_current(b,s,f,c,permute=True,tolerance=1e-10)
            self.assertEqual(a.status,'candidate_available');self.assertEqual(a.hkb_calls,28)
            for i,v in enumerate(h):
                p=project_phase_current(b,a.proof,v.anchor,v.packets[0]);self.assertEqual(p.status,'numeric_candidate_only');self.assertEqual(p.hkb_calls,29);self.assertFalse(p.execution_permitted)
                np.testing.assert_allclose(p.candidate,y[14+i]/abs(y[14+i]),atol=1e-12)
            self.assertEqual(b.dumps(),prior)
    def test_revision_and_forgery(self):
        b,s,f,c,h,coords,z,y=fixture();a=fit_phase_current(b,s,f,c,permute=True,tolerance=1e-10);proof=a.proof
        p=project_phase_current(b,proof,h[0].anchor,h[0].packets[0]);self.assertEqual(p.status,'numeric_candidate_only')
        b.write(witness('right','right:14','ent14',coords[1][14],'actor14:0',labels=s[1].labels,source='right:14:0',revision=1),expected_prior=0)
        self.assertEqual(project_phase_current(b,proof,h[0].anchor,h[0].packets[0]).candidate,p.candidate)
        # Exact value-preserving FIT revision invalidates support.
        b.write(witness('left','left:0','ent0',coords[0][0],'actor0:0',labels=s[0].labels,source='left:0:0',revision=1),expected_prior=0)
        self.assertEqual(project_phase_current(b,proof,h[0].anchor,h[0].packets[0]).status,'stale_support')
    def test_wrong_role_and_scope(self):
        b,s,f,c,h,coords,z,y=fixture();a=fit_phase_current(b,s,f,c,permute=True,tolerance=1e-10);proof=a.proof
        bad=project_phase_current(b,proof,h[0].anchor,h[1].packets[0]);self.assertEqual(bad.status,'query_not_observed')
        bad=project_phase_current(b,proof,h[0].anchor,h[0].packets[1]);self.assertEqual(bad.status,'query_not_observed')
        m=replace(proof.model,rotor=tuple(-v for v in proof.model.rotor));bad=project_phase_current(b,replace(proof,model=m),h[0].anchor,h[0].packets[0]);self.assertEqual(bad.status,'forged_or_changed_model')
        extra=extract(b,(replace(proof.support[1].spec,packets=(*proof.support[1].spec.packets,h[0].packets[1])),)).regions[0]
        bad=project_phase_current(b,replace(proof,support=(proof.support[0],extra)),h[0].anchor,h[0].packets[0]);self.assertEqual(bad.status,'invalid_exact_support_scope');self.assertEqual(bad.hkb_calls,0)
