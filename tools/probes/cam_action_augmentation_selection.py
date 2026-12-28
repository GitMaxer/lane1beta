"""Preserve original fit and add novel strict-native complete action pairs.

TRAIN-only selection, based on actual scoped cue and eventful conditional
features; never replace original content/terminal rows. Deterministic
round-robin across keys and states; bounded number of extra pairs.
"""
from collections import Counter

def select_augmentation(base_rows,selected,strict_retry,strict_invalid,*,train_keys,retry_cap=4,total_cap=8):
    if (type(train_keys) is not tuple or len(set(train_keys))!=len(train_keys)
            or type(retry_cap) is not int or type(total_cap) is not int or not 1<=retry_cap<=total_cap<=8
            or any(r["key"] not in train_keys for r in base_rows+strict_retry+strict_invalid)):
        raise ValueError("Exact bounded TRAIN augmentation required")
    base={(r["key"],r["world"]):r for r in base_rows}
    if len(base)!=len(base_rows):raise ValueError("Duplicate original row identities")
    def pair(r):
        return tuple((o["feature_sha256"],r["label"] if p==0 else "EOS") for p,o in enumerate(r["conditional"]))
    seen={(base[j,w]["conditional"][p]["feature_sha256"],base[j,w]["label"] if p==0 else "EOS") for j,w,p in selected}
    def valid(r,retry):
        cue=r["cues"][0];dec=r["decision"];state=cue["state"]
        if (r["bucket_mode"]!="native" or r["recovery_windows"]!=1 or cue["supported"]
                or cue["scope_status"]!=dec["status"] or len(r["conditional"])!=2
                or not all(o["eventful"] for o in r["conditional"])):
            return False
        if retry:
            return (r["retry"] is True and r["label"]=="next" and r["expected"] is not None
                    and dec["status"]=="known" and bool(dec["allowed_ids"]) and state in ("pending","searched_miss")
                    and ((state=="pending")==(cue["gate_attempts"]==0)==(cue["actual_direct_calls_at_cue"]==0)))
        return (r["retry"] is False and r["label"]=="halt" and r["expected"] is None
                and dec["status"] in ("unknown","conflict") and state==dec["status"] and not dec["allowed_ids"])
    def eligible(rows,retry):
        unique={(r["key"],r["world"]):r for r in rows}
        if len(unique)!=len(rows) or set(unique)&set(base):raise ValueError("Strict row identity collides")
        return [r for r in rows if valid(r,retry)]
    picked=[];keys=Counter();states=Counter()
    def choose(rows,cap):
        pool=list(rows);out=[]
        while pool and len(out)<cap:
            # Joint diversity over the entire added bank (not individually
            # per stratum as in the rejected replacement experiment).
            r=min(pool,key=lambda a:(keys[a["key"]],states[a["cues"][0]["state"]],a["key"],a["world"]))
            pool.remove(r);sig=pair(r)
            if set(sig)<=seen:continue
            seen.update(sig);keys[r["key"]]+=1;states[r["cues"][0]["state"]]+=1
            out.append(r)
        picked.extend(out)
    choose(eligible(strict_retry,True),retry_cap);retry_count=len(picked)
    choose(eligible(strict_invalid,False),total_cap-retry_count)
    return picked[:retry_count],picked
