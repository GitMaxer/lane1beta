"""CPU arithmetic and detached ownership controls for CAM response diagnostics."""
import json
import struct
import unittest
import numpy as np

from tools.probes.cam_research.cam_response import (
    finite_time_lti, finite_time_ltv, temporal_cross_lag_gram,
    matched_perturbation_response, ResponseObservation, paired_margin_geometry,
    stop_continue_coverage, audit_delay_ring, observational_reverberation,
)


class FiniteResponseTest(unittest.TestCase):
    def test_exact_lti_gramians_and_time_varying_parity(self):
        A=np.array([[.4,.2],[0.,.6]])
        B=np.array([[0.],[1.]])
        C=np.array([[1.,0.]])
        H=5
        atlas=finite_time_lti(A,B,C,horizon=H)
        R=np.column_stack([np.linalg.matrix_power(A,k)@B for k in range(H)])
        O=np.vstack([C@np.linalg.matrix_power(A,k) for k in range(H)])
        np.testing.assert_allclose(atlas['controllability_gramian'],R@R.T)
        np.testing.assert_allclose(atlas['observability_gramian'],O.T@O)
        self.assertEqual(atlas['controllability']['rank'],2)
        self.assertEqual(atlas['observability']['rank'],2)
        ltv=finite_time_ltv(np.repeat(A[None],H,axis=0),B,C)
        np.testing.assert_allclose(ltv['controllability_gramian'],atlas['controllability_gramian'])
        np.testing.assert_allclose(ltv['observability_gramian'],atlas['observability_gramian'])
        self.assertIsNone(ltv['markov_grid'][1][1])
        for k in range(H):
            np.testing.assert_allclose(ltv['markov_grid'][k+1][0],atlas['markov_outputs'][k])
        json.dumps(ltv,allow_nan=False)

    def test_nonnormal_transient_witness(self):
        A=np.array([[.9,2.],[0,.9]])
        report=finite_time_lti(A,np.eye(2),np.eye(2),horizon=60)
        self.assertAlmostEqual(report['spectral_radius'], .9)
        self.assertTrue(report['asymptotically_stable_linear'])
        self.assertGreater(report['peak_initial_state_gain'],7.75)
        self.assertLess(report['initial_state_gain_by_tick'][-1],1.)
        self.assertGreater(report['nonnormal_commutator_norm'],0.)
        self.assertFalse(report['release_permitted'])

    def test_ltv_manual_noncommuting_transitions_and_dead_direction(self):
        A=np.array([[[1.,1.],[0.,1.]],[[.5,0.],[0.,2.]]])
        B=np.array([[[1.],[0.]],[[0.],[1.]]]); C=np.array([[[1.,0.]],[[0.,1.]],[[1.,1.]]])
        out=finite_time_ltv(A,B,C)
        np.testing.assert_allclose(out['controllability_matrix'],np.c_[A[1]@B[0],B[1]])
        np.testing.assert_allclose(out['observability_matrix'],np.r_[C[0],C[1]@A[0]])
        np.testing.assert_allclose(out['markov_grid'][2][0],C[2]@A[1]@B[0])
        zero=finite_time_lti(np.zeros((2,2)),np.zeros((2,1)),np.zeros((1,2)),horizon=2)
        self.assertEqual(zero['controllability']['rank'],0)
        self.assertEqual(zero['observability']['rank'],0)

    def test_nonfinite_shape_and_overflow_rejected(self):
        for A in ([[float('nan')]],[[float('inf')]],[[True]],[[2j]],np.zeros((0,0))):
            with self.assertRaises(ValueError):
                finite_time_lti(A,[[1]],[[1]],horizon=1)
        with self.assertRaises(ValueError):
            finite_time_lti([[1e300]],[[1]],[[1]],horizon=5)
        with self.assertRaises(ValueError):
            finite_time_ltv(np.ones((2,2,2)),np.ones((2,1)),np.ones((2,1,2)))

    def test_cross_lag_statuses(self):
        r=np.array([[[1,0],[0,0],[1,1]],[[1,0],[0,1],[9,9]]])
        observed=np.array([[True,True,True],[True,True,False]])
        eventful=np.array([[True,True,False],[True,True,False]])
        out=temporal_cross_lag_gram(r,observed=observed,eventful=eventful)
        self.assertEqual(out['statuses'],['valid','observed_zero','observed_no_event','valid','valid','missing'])
        self.assertEqual(out['gram'][0][3],1.)
        self.assertEqual(out['gram'][0][4],0.)
        self.assertIsNone(out['gram'][0][1]);self.assertIsNone(out['gram'][0][2]);self.assertIsNone(out['gram'][0][5])
        json.dumps(out,allow_nan=False)
        with self.assertRaises(ValueError):
            temporal_cross_lag_gram(r,observed=observed,eventful=np.ones((2,3),bool))
        with self.assertRaises(ValueError):
            temporal_cross_lag_gram(np.zeros((0,1,2)),observed=np.zeros((0,1),bool))


class DetachedResponseTest(unittest.TestCase):
    # Use a pure disposable Python object; no native receiver or globals.
    anchor=struct.pack('!q',19)
    protocol='4'*64
    def make(self,buf):
        obj={'counter':struct.unpack('!q',buf)[0]}
        self.owner=obj
        return obj
    @staticmethod
    def snap(obj):return struct.pack('!q',obj['counter'])
    @staticmethod
    def restore(obj,buf):obj['counter']=struct.unpack('!q',buf)[0]
    def run_probe(self,measure,**kwargs):
        return matched_perturbation_response(self.anchor,make_detached_owner=self.make,
              snapshot_owner=self.snap,restore_owner=self.restore,observe=measure,
              directions=[[1.,0.],[0.,1.]],step_sizes=[.1,.2],ticks=[1,4,8],
              protocol_sha256=self.protocol,detached_declared=True,**kwargs)

    def test_exact_rollback_and_measured_linear_response(self):
        def measure(obj,v):
            self.assertEqual(obj['counter'],19)
            obj['counter']+=1
            vals=np.array([[3+v[0],2*v[1]],[9+v[0],4*v[1]],[0,0]])
            return ResponseObservation([1,4,8],vals,[True,True,False],[True,False,False])
        out=self.run_probe(measure)
        self.assertEqual(out['arms_restored'],9)
        self.assertEqual(self.owner['counter'],19)
        self.assertTrue(out['caller_serialized_state_restored'])
        self.assertFalse(out['derivative_claimed'])
        self.assertFalse(out['native_owner_identity_verified'])
        self.assertEqual(out['directions'][0]['status_by_tick'],['valid','observed_no_event','missing'])
        sec=out['directions'][1]['central_secants']
        np.testing.assert_allclose(sec[:2],[[0,2],[0,4]])
        self.assertIsNone(sec[2])
        self.assertIsNone(out['directions'][1]['eventful_secants'][1])
        self.assertLess(out['directions'][1]['secant_disagreement_norm'][0],1e-12)
        json.dumps(out,allow_nan=False)

    def test_failure_measures_restore_bytes(self):
        def fail(obj,v):
            obj['counter']=123
            raise LookupError('bad detached observation')
        with self.assertRaises(LookupError): self.run_probe(fail)
        self.assertEqual(self.snap(self.owner),self.anchor)

    def test_fail_closed_snapshot_mismatch_after_restore(self):
        def broken(obj,buf):
            if obj['counter']!=23:obj['counter']=struct.unpack('!q',buf)[0]
        def observe(obj,v):
            obj['counter']=23
            return ResponseObservation([1],[[1.]],[True],[True])
        with self.assertRaises(RuntimeError):
            matched_perturbation_response(self.anchor,make_detached_owner=self.make,
               snapshot_owner=self.snap,restore_owner=broken,observe=observe,directions=[[1]],
               step_sizes=[.1],ticks=[1],protocol_sha256=self.protocol,detached_declared=True)

    def test_wrong_ticks_nonfinite_and_fake_event_rejected(self):
        for obs in (ResponseObservation([1,4,9],[[1],[1],[1]],[True]*3,[True]*3),
                    ResponseObservation([1,4,8],[[1],[float('nan')],[1]],[True]*3,[True]*3),
                    ResponseObservation([1,4,8],[[1],[0],[1]],[True,False,True],[True]*3)):
            with self.assertRaises(ValueError): self.run_probe(lambda obj,v,o=obs:o)
            self.assertEqual(self.snap(self.owner),self.anchor)

    def test_record_event_transition(self):
        def obs(obj,v):
            return ResponseObservation([1,4,8],[[v[0]],[1],[0]],[True]*3,
                                       [bool(v[0]>0),False,True])
        r=self.run_probe(obs,two_radius=False)
        self.assertEqual(r['arms_restored'],5)
        self.assertEqual(r['directions'][0]['eventful_change'],[True,False,False])
        self.assertEqual(r['directions'][0]['status_by_tick'],['event_mismatch','observed_no_event','observed_zero'])
        self.assertIsNone(r['directions'][0]['eventful_secants'][0])


class LanguageCoverageTest(unittest.TestCase):
    def test_margin_no_event_not_collision(self):
        a=np.array([[1.,0.],[1.,0.],[1.,0.],[0.,1.]])
        b=np.array([[1.,0.],[1.,0.],[1.,0.],[1.,0.]])
        r=paired_margin_geometry(a,b,np.eye(2),[0]*4,[1]*4,left_eventful=[True,False,True,True],
                                 right_eventful=[True,True,False,True],right_exposed=[True,True,False,True])
        self.assertEqual(r['observed_eventful_pairs'],2)
        self.assertEqual(r['exact_feature_collisions'],1)
        self.assertEqual(r['missing_pairs'],1);self.assertEqual(r['observed_no_event_pairs'],1)
        self.assertEqual(r['below_required_margin_bound'],1)
        self.assertFalse(r['sufficiency_claimed']);self.assertFalse(r['release_permitted'])
        json.dumps(r,allow_nan=False)

    def test_existing_torch_pair_ceiling_numerical_parity(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch optional for reference parity")
        from ziwago.cognition.language.representation_ceiling import paired_margin_ceiling
        rng=np.random.default_rng(42)
        a=rng.normal(size=(6,8)); b=rng.normal(size=(6,8)); w=rng.normal(size=(8,12))
        w=w/(2*np.linalg.norm(w,axis=0))
        ya=np.arange(6,dtype=np.int64); yb=ya+6
        np_result=paired_margin_geometry(a,b,w,ya,yb,left_eventful=[True]*6,right_eventful=[True]*6)
        torch_result=paired_margin_ceiling(torch.from_numpy(a),torch.from_numpy(b),torch.from_numpy(w),
                                          torch.from_numpy(ya),torch.from_numpy(yb))
        for nr,tr in zip(np_result['rows'],torch_result['rows']):
            for k1,k2 in (("distance","distance"),("left_margin","margin_a"),("right_margin","margin_b"),
                          ("margin_upper_bound","margin_upper_bound")):
                self.assertAlmostEqual(nr[k1],tr[k2],places=10)

    def test_empty_margin_and_bad_columns(self):
        a=np.empty((0,2)); ids=np.empty(0,np.int64); mask=np.empty(0,bool)
        r=paired_margin_geometry(a,a,np.eye(2),ids,ids,left_eventful=mask,right_eventful=mask)
        self.assertFalse(r['ready']);self.assertEqual(r['requested_pairs'],0)
        with self.assertRaises(ValueError):
            paired_margin_geometry([[1,0]],[[0,1]],2*np.eye(2),[0],[1],left_eventful=[True],right_eventful=[True])

    def test_stop_continue_full_vocab_and_missing_denominators(self):
        r=stop_continue_coverage([[4,2,0],[1,3,2],[1,2,4],[4,2,0],[4,0,0],[1,2,0],[4,0,0],[1,3,3]],
                eos_column=0,labels=['STOP','CONTINUE','CONTINUE','STOP','STOP','UNKNOWN','STOP','CONTINUE'],
                acceptable_content=[[],[1],[1],[],[],[],[],[1]],eventful=[True,True,True,False,False,True,True,True],
                exposed=[True,True,True,True,False,True,True,True],independently_adjudicated=True)
        t=r['eventful_stop_continue_coverage']
        self.assertTrue(r['ready_for_stop_continue_comparison'])
        self.assertEqual(t['STOP']['requested'],4);self.assertEqual(t['STOP']['legal_wins'],2)
        self.assertEqual(t['STOP']['legal_win_fraction_requested'],.5)
        self.assertEqual(t['CONTINUE']['legal_wins'],1)
        self.assertEqual(t['CONTINUE']['eos_competition_wins'],3)
        self.assertEqual(t['CONTINUE']['ties'],1)
        self.assertIsNone(t['UNKNOWN']['legal_win_fraction_eventful'])
        self.assertEqual(r['rows'][7]['raw_legal_margin'],0.)
        json.dumps(r,allow_nan=False)

    def test_no_stop_continue_evidence(self):
        r=stop_continue_coverage([[1.,0.],[0.,1.]],eos_column=0,labels=['STOP','CONTINUE'],
                acceptable_content=[[],[1]],eventful=[False,False],independently_adjudicated=True)
        self.assertFalse(r['ready_for_stop_continue_comparison'])
        self.assertIsNone(r['eventful_stop_continue_coverage']['STOP']['legal_win_fraction_eventful'])
        for args in (dict(labels=['STOP'],acceptable_content=[[1]]),dict(labels=['CONTINUE'],acceptable_content=[[]]),
                     dict(labels=['UNKNOWN'],acceptable_content=[[1]])):
            with self.assertRaises(ValueError):
                stop_continue_coverage([[1,0]],eos_column=0,eventful=[True],independently_adjudicated=True,**args)


class SafeTimingTests(unittest.TestCase):
    def test_delay_ring_absolute_time_not_modulo_alias(self):
        r=audit_delay_ring([0,1,5,6],[[0,1],[1,0]],ring_length=5,
                           exposed=[[True,True],[True,True],[False,True],[True,True]])
        self.assertEqual(r['total_off_diagonal_read_opportunities'],8)
        self.assertEqual(r['eligible_reads'],[[0,1],[2,0]])
        self.assertEqual(r['history_unavailable'],[[0,2],[1,0]])
        self.assertEqual(r['source_unexposed'],[[0,1],[0,0]])
        self.assertEqual(r['destination_unexposed'],[[0,0],[1,0]])
        self.assertFalse(r['physical_delivery_claimed'])
        for invalid in ([[0,0],[1,0]],[[0,5],[1,0]],[[0,-1],[1,0]]):
            with self.assertRaises(ValueError):audit_delay_ring([0],invalid,ring_length=5)
    def test_criticality_observational_abstains(self):
        a=np.ones(256);t=np.arange(256);ex=np.ones(256,bool)
        r=observational_reverberation(a,t,ex)
        self.assertFalse(r['ready']);self.assertEqual(r['reason'],'silent_or_constant')
        ex[23]=False;r=observational_reverberation(a,t,ex)
        self.assertEqual(r['reason'],'incomplete_exposure')
        self.assertFalse(r['causal_branching_claimed']);self.assertFalse(r['release_permitted'])
