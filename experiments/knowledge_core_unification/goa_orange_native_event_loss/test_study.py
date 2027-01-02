from .study import CAPS,MODES,SEEDS,validate_pipeline
from .aggregate import describe


def fake(source,proposal,final):
    sp=[[[source,0]]];m=[[proposal,-1]];f=[[final,-2]]
    r=dict(tick=1,zone=0,cortical_tick=1,spikes=[[source,0]],comparator_valid=True,margin=[[1. if source else -1.,-2.]],eligible=[[True,True]],post_down=[[False,False]],pre_refr=[[0.,0.]],theta_eff=[[-50.,-50.]],pre_reset=[[-49. if source else -51.,-52.]],pre_theta=[[-50.,-50.]],pre_theta_base=[[-50.,-50.]],pre_energy=[[1.,1.]],pre_ado=[[0.,0.]],inputs={'g_gaba':{'mean':0.},'g_ampa':{'mean':1.}})
    branch=dict(tick=1,zone=0,spikes=[[source,0]],branch_act=dict(nonzero=1))
    return dict(features=[dict(ticks=[1],zone_spikes=[source],proposal=[int(proposal>=0)],final=[int(final>=0)])],soma=[r],branches=[branch],mesh=[dict(tick=1,spikes=sp,proposal=m,final=f)])


def test_event_loss_is_localized_without_equating_recurrence_to_zone_event():
    for source,proposal,final,wanted in [(0,-1,-2,'soma_subthreshold'),(1,-1,-2,'source_spikes_without_mesh_proposal'),(1,0,-2,'mesh_recurrent_overrides_all_zonal_proposals'),(1,0,0,'final_zone_event')]:
        x=fake(source,proposal,final);assert describe(x)['stage']==wanted
        assert validate_pipeline(x['soma'],x['branches'],x['mesh'],x['features'])['active_source_exact']==1


def test_fixed_recovery_schedule():
    assert CAPS==(0,2)and MODES==('native','consistent')and len(SEEDS)==3
