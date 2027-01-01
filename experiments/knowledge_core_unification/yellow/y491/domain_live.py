"""Optional Y493-compatible loader for a separately SHA-pinned trained-domain
seal. No model selection or data access beyond immutable selected config.
"""
import json
from hashlib import sha256
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y491.domain_model import Policy
from experiments.knowledge_core_unification.yellow.y489.adaptive import Config,config
from experiments.knowledge_core_unification.yellow.y493.live import LivePolicy
from experiments.knowledge_core_unification.yellow.y491.domain_train import global_cut,logit

def load_domain_live(path,expected_sha,*,score_mode,control,owner,start_tick):
 raw=Path(path).read_bytes()
 if sha256(raw).hexdigest()!=expected_sha:raise ValueError('exact prospective D-rest domain seal required')
 d=json.loads(raw)
 if d['status']!='sealed' or score_mode not in ('voltage','phys') or control not in ('adaptive','frozen','shuffle'):raise ValueError('explicit sealed domain option')
 m='threshold' if score_mode=='voltage' else 'phys';base=Policy(**d['models'][m]['model']);r=d['adaptive'][score_mode]
 if base.threshold is None:raise ValueError('domain calibration refused')
 if control=='adaptive':
  if not r.get('selected'):raise ValueError('adaptive domain configuration refused')
  c=Config(**r['selected'])
 elif control=='shuffle':
  if not r.get('shuffle'):raise ValueError('adaptive domain configuration refused')
  c=Config(**r['shuffle'])
 else:
  cut=global_cut(base) if score_mode=='voltage' else logit(base.threshold);c=config(0,0.,cut,cut,'frozen')
 return LivePolicy(base=base,selected=c,score_mode=score_mode,control=control,owner=owner,start_tick=start_tick,base_sha=expected_sha,seal_sha=expected_sha)
