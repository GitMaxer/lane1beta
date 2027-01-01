"""Whole-route chronology extension of Y611 tape; actual integration staged only.
Requires Y611 prior.py on PYTHONPATH, no native run from this module.
"""
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y590.frontier import need,body,stamp
from experiments.knowledge_core_unification.yellow.y557.plan import events
from experiments.knowledge_core_unification.yellow.y611.prior import ModelTape
from experiments.knowledge_core_unification.yellow.y622.markov import seal_shortlist,admit_committed

class MarkovTape(ModelTape):
 def nominate_shortlist(self,pre,panel,cur,limit):
  body(panel);need(self.pending is None and pre['tick']==self.last_tick and panel['tick']==self.last_tick+1 and cur['clock']==[self.last_tick,self.last_tick] and cur['resource']['sha']==pre['sha'],'same current actual pre-state, no previous unresolved shortlist')
  old=self.pin();pr=self.p.predict(pre);need(self.pin()==old,'locked model prediction does not update');nom=seal_shortlist(panel,cur,old,pr,limit);self.pending=(nom,pr);return nom
 def advance_shortlist_after_commit(self,nom,attempts,shadow,actual,selected_preview_sha,custody):
  body(nom);body(custody);need(self.pending is not None and digest(self.pending[0])==digest(nom) and self.pin()==nom['model_before_sha'] and nom['tick']==self.last_tick+1,'sealed current shortlist, no duplicate update')
  pr=self.pending[1];selected=admit_committed(nom,attempts,shadow,actual,selected_preview_sha);need(custody['physical_authority'] is False and custody['actual_receipt_sha']==digest(actual['receipt']),'actual independently replayed Y600 current custody before model update')
  if selected is None:need(custody['actual_added_count']==0 and F(*custody['actual_spent'])==0,'actual no-drive adds no facts/dose')
  else:need(custody['full_requested'] and custody['actual_added_count']==nom['requested_coordinates'] and custody['actual_added_sha']==nom['requested_facts_sha'] and F(*custody['actual_spent'])*2**22==selected['selected']['current_mass_units'],'exact same presealed literal facet/cost from actual selected current commit')
  f=shadow['raw']['receipt']['frame'];ev=events(f,f['tick'],4,2);af=actual['receipt']['frame'];treated=events(af,af['tick'],4,2);old=self.pin();self.p.advance(pr,f['active'],ev);self.last_tick=nom['tick'];self.pending=None
  return stamp(dict(kind='actual_committed_stock_shadow_label' if selected is None else 'actual_counterfactual_stock_shadow_label_after_source_commit',nomination_sha=nom['sha'],selected_nomination_sha=selected['sha'] if selected else None,selected_order=selected['order_index'] if selected else None,tick=self.last_tick,model_before_sha=old,model_after_sha=self.pin(),actual_shadow_sha=shadow['sha'],actual_committed_raw_sha=digest(actual),custody_sha=custody['sha'],stock_active=list(f['active']),stock_event=list(ev),committed_treated_active=list(af['active']),committed_treated_event=list(treated),treated_events_used_for_training=False,physical_authority=False))
