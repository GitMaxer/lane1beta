import unittest
from dataclasses import replace
import numpy as np
from tools.probes.zano_research.resonant_wiring import estimate_lag
from tools.probes.zano_research.interventional_lag import intervention_gate,propose_interventional_delay

DS=tuple(range(12,26))
D=19

def fixture(mode,seed=40):
    rng=np.random.default_rng(seed)
    n=1400
    x=rng.normal(size=n)
    y=.8*np.r_[np.zeros(D),x[:-D]]+.15*rng.normal(size=n)
    obs=estimate_lag(x,y,delays=DS)
    assert obs.accepted and obs.proposed_delay==D
    signs=rng.permutation(np.r_[np.ones(64),-np.ones(64)])
    b=rng.normal(0,.1,(len(signs),len(DS)))
    c=rng.normal(0,.1,b.shape)
    # Independent paired differences and common driver matched within trial.
    a=b+rng.normal(0,.01,b.shape)
    cut=c+rng.normal(0,.01,b.shape)
    j=DS.index(D)
    if mode!="hidden_common":a[:,j]+=.4*signs
    if mode=="alias":a[:,j+1]+=.4*signs
    if mode=="wrong_delay":
        a[:,j]-=.4*signs;a[:,j+1]+=.4*signs
    if mode=="cut_leakage":cut[:,j+2]+=.15*signs
    return obs,dict(signs=signs,delays=DS,intact=a,intact_sham=b,cut=cut,
                    cut_sham=c,assignment_seed=seed+99,permutations=511)

class InterventionTests(unittest.TestCase):
    def test_planted_and_off_by_one(self):
        obs,kw=fixture("planted")
        r=intervention_gate(obs,**kw)
        self.assertTrue(r.accepted)
        self.assertEqual(r.first_detected_delay,D)
        self.assertTrue(r.first_arrival_matches_proposal)
        self.assertEqual(propose_interventional_delay(17,obs,r),17)
        self.assertEqual(propose_interventional_delay(17,obs,r,enabled=True),18)
        with self.assertRaises(ValueError):
            propose_interventional_delay(17,obs,replace(r,proposed_delay=20),enabled=True)

    def test_inflight_event_remains_at_emission_delay(self):
        from tools.probes.zano_research.temporal_connectome import Link, Transport
        obs,kw=fixture("planted")
        receipt=intervention_gate(obs,**kw)
        transport=Transport()
        transport.emit(Link(0,12,1.),1.)
        transport.advance(1)
        new_delay=propose_interventional_delay(12,obs,receipt,enabled=True)
        self.assertEqual(new_delay,13)
        transport.emit(Link(0,new_delay,1.),2.)
        self.assertEqual(transport.advance(30),[(12,0,1.),(14,0,2.)])

    def test_negative_controls(self):
        for mode,reason in (("hidden_common","absent_interventional_effect"),
                            ("alias","ambiguous_interventional_delay"),
                            ("wrong_delay","absent_interventional_effect"),
                            ("cut_leakage","cut_path_leakage")):
            obs,kw=fixture(mode)
            r=intervention_gate(obs,**kw)
            self.assertFalse(r.accepted,mode)
            self.assertEqual(r.reason,reason)
            self.assertEqual(propose_interventional_delay(17,obs,r,enabled=True),17)

    def test_first_arrival_does_not_authorize_ambiguous_peak(self):
        obs,kw=fixture("planted")
        kw["intact"][:,DS.index(D)+1]+=.55*kw["signs"]
        r=intervention_gate(obs,**kw)
        self.assertEqual(r.first_detected_delay,D)
        self.assertTrue(r.first_arrival_matches_proposal)
        self.assertFalse(r.accepted)
        self.assertEqual(propose_interventional_delay(17,obs,r,enabled=True),17)

    def test_no_passive_override_or_malformed_control(self):
        obs,kw=fixture("planted")
        self.assertFalse(intervention_gate(replace(obs,accepted=False),**kw).accepted)
        for key,bad in (("signs",np.ones(128)),("intact",np.zeros((128,1))),
                        ("assignment_seed",True),("delays",tuple(range(11,25)))):
            with self.assertRaises(ValueError):
                intervention_gate(obs,**{**kw,key:bad})

if __name__=="__main__":unittest.main()
