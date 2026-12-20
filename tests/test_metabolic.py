import unittest
import torch
from test_scco_integration import reduced, differences
from ziwago.scco.metabolic import sleep_gains

class MetabolicTests(unittest.TestCase):
    def test_bounds_and_modes(self):
        for mode in ('off','basal','apical','both'):
            for phase in ('awake','nrem','rem'):
                for atp,ado,load in [(0,1,100),(1,0,0),(.7,.4,.7)]:
                    a,b=sleep_gains(mode,phase,atp,ado,load)
                    self.assertTrue(.08<=a<=1 and .08<=b<=1)
                    if phase=='awake' or mode=='off':self.assertEqual((a,b),(1.,1.))
                    if mode=='basal':self.assertEqual(b,1.)
                    if mode=='apical':self.assertEqual(a,1.)
        self.assertEqual(sleep_gains('both','nrem',.5,.5,1,replay=True),(1.,1.))
        self.assertLess(sleep_gains('both','nrem',.3,.8,2)[0],sleep_gains('both','nrem',.9,.1,.2)[0])
    def test_invalid(self):
        for args in [('x','awake',1,0,0),('both','nrem',-1,0,0),('both','rem',1,0,float('nan'))]:
            with self.assertRaises(ValueError):sleep_gains(*args)
    def test_awake_exact(self):
        a=reduced(91);a.learning_enabled=False
        for _ in range(12):a.life.tick(a,torch.ones(64))
        ref=a.export_runtime_state()
        b=reduced(91);b.learning_enabled=False;b.scco_metabolic_mode='both'
        for _ in range(12):b.life.tick(b,torch.ones(64))
        # Opt-in metadata is exported, but the numerical state must be identical.
        trial=b.export_runtime_state();trial['core'].pop('scco_metabolic_mode')
        for c in b.moe_cortex.columns:
            self.assertEqual(c._mod_ctx.get('scco_basal_gain'),1.)
            self.assertEqual(c._mod_ctx.get('scco_apical_gain'),1.)
        # Strip only newly added context metadata from exported tree.
        def strip(x):
            if isinstance(x,dict):
                for k in ('scco_sleep_gains','scco_basal_gain','scco_apical_gain'):x.pop(k,None)
                for v in x.values():strip(v)
            elif isinstance(x,(tuple,list)):
                for v in x:strip(v)
        strip(trial)
        self.assertEqual(differences(ref,trial),[])
    def test_load_is_not_overridden(self):
        c=reduced(92);c.learning_enabled=False;c.scco_metabolic_mode='both';c.chemistry.request_sleep()
        for _ in range(8):
            prev=c.life.previous_load.clone();ca=c.life.previous_ca
            out=c.life.tick(c,torch.zeros(64))
            self.assertTrue(torch.equal(c.chemistry.zone_load,prev.double()))
            self.assertEqual(c.chemistry.last_inputs['ca_mean'],ca)
            self.assertEqual(c.chemistry.tick,c.moe_cortex.global_clock_tick)
            for cid in out.active_expert_ids:
                col=c.moe_cortex.columns[cid];self.assertLess(col._mod_ctx['scco_basal_gain'],1.)
                current=sum(float(getattr(col.pyr,k).abs().mean()) for k in ('last_i_ff','last_i_fb','last_i_inh'))+1.5+float(col.pyr.noise.abs().mean())
                expect=c.life.cfg.baseline_load+float(col._last_s.mean())/c.life.cfg.spike_reference_per_ms+current/c.life.cfg.current_reference
                self.assertAlmostEqual(float(c.life.previous_load[cid]),expect,places=6)
    def test_checkpoint_roundtrip(self):
        c=reduced(93);c.learning_enabled=False;c.scco_metabolic_mode='both';c.chemistry.request_sleep()
        for _ in range(4):c.life.tick(c,torch.zeros(64))
        snap=c.export_runtime_state();c.life.tick(c,torch.zeros(64));ref=c.export_runtime_state()
        c.load_runtime_state(snap,remove_missing_attributes=True)
        c.life.tick(c,torch.zeros(64));self.assertEqual(differences(ref,c.export_runtime_state()),[])
    def test_bad_mode_before_clock(self):
        c=reduced();c.scco_metabolic_mode='bad';snap=c.export_runtime_state()
        with self.assertRaises(ValueError):c.life.tick(c,torch.zeros(64))
        self.assertEqual(differences(snap,c.export_runtime_state()),[])
