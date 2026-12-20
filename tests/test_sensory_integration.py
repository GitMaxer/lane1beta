import unittest
from dataclasses import replace
from unittest.mock import patch
import torch
import numpy as np
from test_scco_integration import reduced,differences
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.core.dendrite import DendriticTree
from ziwago.scco.sensory_probe import SensoryCalibration
from run_integration_06 import instrument

class SensoryTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_tonic_centering_zero_and_positive_signal(self):
        a=DendriticTree(8,64,seed=11);b=DendriticTree(8,64,seed=11);b.center_basal_drive=True
        zero=torch.zeros(1,64);s=torch.zeros(1,8)
        self.assertGreater(float(a.step(zero,s).mean()),1.)
        self.assertTrue(torch.equal(b.step(zero,s),s))
        x=torch.randn(1,64,generator=torch.Generator().manual_seed(7))
        self.assertGreater(float(b.step(x,s).max()),0.)
    def test_centering_preserves_plateau(self):
        a=DendriticTree(8,64);a.center_basal_drive=True;a.plateau.fill_(10)
        self.assertGreater(float(a.step(torch.zeros(1,64),torch.zeros(1,8)).min()),0.)
    def test_fast_basal_attack_only(self):
        cfg=USNeuronCfg(stochastic=False);a=USNeuronPool(8,cfg);b=USNeuronPool(8,cfg);b.basal_rise_cap_ms=2;a.reset_state(1);b.reset_state(1)
        one=torch.ones(1,8);zero=torch.zeros_like(one)
        oa=a.step(one,zero,zero);ob=b.step(one,zero,zero)
        self.assertTrue(bool((ob.v_d>oa.v_d).all()));self.assertEqual(a.cfg.tau_d,b.cfg.tau_d)
        self.assertTrue(bool(((ob.s==0)|(ob.s==1)).all()))
    def test_config_bounds_and_fresh_only(self):
        for kw in ({'ff_gain':float('nan')},{'rise_cap_ms':0},{'ff_gain':9},{'center_basal':1}):
            with self.assertRaises(ValueError):SensoryCalibration(**kw)
        c=reduced();SensoryCalibration(True,2,4).apply_fresh(c)
        with self.assertRaises(ValueError):SensoryCalibration().apply_fresh(c)
        c=reduced();c.step(torch.ones(64))
        with self.assertRaises(ValueError):SensoryCalibration().apply_fresh(c)
    def test_default_optin_identity(self):
        a=reduced(77);x=torch.randn(64,generator=torch.Generator().manual_seed(5))
        outa=a.life.present(a,x,plastic_override=False)
        b=reduced(77);SensoryCalibration().apply_fresh(b);outb=b.life.present(b,x,plastic_override=False)
        for f,g in zip(outa.zone_event_frames,outb.zone_event_frames):
            self.assertTrue(torch.equal(f.spikes_by_zone,g.spikes_by_zone));self.assertTrue(torch.equal(f.mesh_activity,g.mesh_activity))
    def test_observation_nonmutating(self):
        a=reduced(77);x=torch.randn(64,generator=torch.Generator().manual_seed(5));a.life.present(a,x,plastic_override=False);sa=a.export_runtime_state()
        b=reduced(77);rows=[]
        with instrument(b,rows):b.life.present(b,x,plastic_override=False)
        self.assertEqual(differences(sa,b.export_runtime_state()),[]);self.assertEqual(len(rows),4)
    def test_full_snapshot_overlap_workspace_views(self):
        c=reduced();g=c.son_column.gw;g.x.fill_(1.)
        c.son_column.organism_reflection={'view':torch.full_like(g.x[0],3.)}
        saved=c.export_runtime_state();g.x.fill_(2.);c.son_column.organism_reflection['view']=g.x[0]
        # Reproduce original bug with the missing root-level prepare disabled.
        with patch('ziwago.organism.flat._prepare_overlap_safe_sources',lambda *a:None):
            c.load_runtime_state(saved,remove_missing_attributes=True)
        self.assertTrue(differences(saved,c.export_runtime_state()))
        g=c.son_column.gw;g.x.fill_(2.);c.son_column.organism_reflection['view']=g.x[0]
        c.load_runtime_state(saved,remove_missing_attributes=True)
        self.assertEqual(differences(saved,c.export_runtime_state()),[])
    def test_config_restored(self):
        c=reduced();SensoryCalibration(True,2,4).apply_fresh(c);snap=c.export_runtime_state()
        c.life.present(c,torch.ones(64),plastic_override=False);c.load_runtime_state(snap,remove_missing_attributes=True)
        self.assertEqual(differences(snap,c.export_runtime_state()),[])
        self.assertTrue(all(x.dendrite.center_basal_drive and x.pyr.basal_rise_cap_ms==2 for x in c.moe_cortex.columns))
