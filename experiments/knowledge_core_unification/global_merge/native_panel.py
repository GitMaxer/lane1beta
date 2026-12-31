"""Explicit native probe panel identities; no physical execution."""
import json
from hashlib import sha256

CUES=("Describe the measurement.","What does the signal indicate?","Read the current condition.","What is the recorded state?")
WAVE16_SEEDS=(10103,10111,10133)
WAVE16_CUES=("What is the verified reading?","Tell me the recorded condition.","Describe the current observation.","Which state does the evidence show?")

def panel_identity(seeds,cues,replication=False):
    seeds,cues=tuple(seeds),tuple(cues)
    if len(seeds)<1 or len(seeds)!=len(set(seeds)) or any(type(s) is not int or not 1<=s<2**31 for s in seeds):
        raise ValueError("positive distinct owner seeds required")
    if len(cues)!=4 or any(type(c) is not str or not c.strip() for c in cues) or len(cues)!=len(set(c.strip() for c in cues)):
        raise ValueError("four distinct nonempty cue templates required")
    if replication and (len(seeds)<3 or set(seeds)&set(WAVE16_SEEDS) or set(c.strip() for c in cues)&set(WAVE16_CUES+CUES)):
        raise ValueError("replication requires at least three new owners and four new cue templates")
    body=dict(seeds=seeds,cues=cues,replication_requested=bool(replication))
    return dict(**body,panel_sha256=sha256(json.dumps(body,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
                ingress="post_temporal_codec_direct_cortical_step",training=False,
                endpoint="held nearest-centre separability, not generated language")

