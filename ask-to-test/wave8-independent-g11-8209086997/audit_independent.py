#!/usr/bin/env python3
"""Independent streamed supplemental G11 audit, no native owner and no donor changes."""
import argparse, collections, gzip, hashlib, json, lzma, re
from pathlib import Path
from ast import literal_eval
import audit_g11 as donor

ARMS=donor.ARMS
PATTERNS=tuple(re.compile(x)for x in (
 rb"The card is (?P<attribute>[a-z]{2,16})\. Report its color\.",
 rb"A (?P<attribute>[a-z]{2,16}) lamp glows\. Name the color\.",
 rb"A (?P<attribute>[a-z]{2,16}) scarf lies here\. Tell its color\.",
))
EXPECTED_ASSET="196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"
def req(x,m):
    if not x:raise RuntimeError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def decode_bpe(vocab_path):
    raw=vocab_path.read_bytes();req(sha(raw)==EXPECTED_ASSET,"exact public GPT2 BPE vocabulary")
    vocab=json.loads(raw)
    bs=list(range(ord("!"),ord("~")+1))+list(range(ord("¡"),ord("¬")+1))+list(range(ord("®"),ord("ÿ")+1))
    cs=bs[:];n=0
    for b in range(256):
        if b not in bs:bs.append(b);cs.append(256+n);n+=1
    decoder={chr(c):b for b,c in zip(bs,cs)}
    return {i:bytes(decoder[c]for c in t)for t,i in vocab.items()}
def source(c,decode):
    raw=c["prompt"].encode()
    for i,pat in enumerate(PATTERNS):
        m=pat.fullmatch(raw)
        if m is None:continue
        word=m.group("attribute").decode();a,b=m.span("attribute")
        pieces=[decode[t]for t in c["prompt_ids"]]
        req(b"".join(pieces)==b" "+raw,"actual source BPE byte reconstruction")
        req(i==c["variant"] and word==c["response"] and b"".join(decode[t]for t in c["response_ids"])==b" "+word.encode(),"visible property target/source contract")
        j=0;sites=[]
        for k,z in enumerate(pieces):
            if j<b+1 and j+len(z)>a+1:sites.append(k)
            j+=len(z)
        req(sites,"literal witness actually BPE-covered")
        return {"source_key":("observed_color_attribute",word),"source_witness":{"span":[a,b],"literal":word,"sites":sites,"ids":[c["prompt_ids"][k]for k in sites],"template":i,"role":"observed_color_attribute"},"raw_sha":sha(raw)}
    raise RuntimeError("unsupported fixed source")
def audit(path,vocab):
    dec=decode_bpe(vocab)
    op=lzma.open if path.suffix==".xz"else gzip.open if path.suffix==".gz"else open
    h=hashlib.sha256();start=None;n=0;terminal=None
    checks=collections.defaultdict(collections.Counter);groups=collections.defaultdict(collections.Counter);errors=[]
    report_arms={}
    with op(path,"rb")as f:
        for line in f:
            if not line.strip():continue
            h.update(line);n+=1;r=json.loads(line);st=r["stage"];arm=r.get("arm")
            if n==1:
                req(st=="start","missing exact source start")
                start=r;req(start["seed"]==4031 and tuple(start["arms"])==ARMS,"prospectively fixed seed4031/four arms")
                req(start["runtime"]=="87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71","exact runtime")
                cases={x["key"]:x for x in start["cases"]};req(len(cases)==12,"exact source inventory")
                witness={k:source(c,dec)for k,c in cases.items()}
                req(len({tuple(c["prompt_ids"])for c in cases.values()})==12,"distinct source BPE")
                continue
            def check(e,arm,*,geometry=False,ekey=None):
                st=e["stage"];ch=checks[arm]
                if st=="hmce_begin":
                    key=e["source"];c=cases[key];w=witness[key]
                    req(e["prompt_ids"]==c["prompt_ids"]and e["raw_sha"]==w["raw_sha"]and e["split"]==c["split"]and e["source_witness"]==w["source_witness"],"actual literal/BPE witness mismatch")
                    req(not e["train"]or c["split"]=="train","held native teacher leak")
                    if ekey is not None:req(ekey==key,"actual panel source mismatch")
                    ch["actual_source_witness"]+=1
                elif st=="relation_read":
                    req(e["source"]in cases,"unregistered actual source")
                    ch["relation_reads"]+=1
                    if arm!="stock":
                        ch["foreign_fallback"]+=bool(e["fallback"])
                        if e["fallback"]:errors.append({"arm":arm,"source":e["source"],"error":"foreign_global_read_fallback"})
                        if e["eligible"]==0:
                            ch["empty_eligible_refusals"]+=1
                            if not(e.get("empty_source_bank")and e["selected"]==-1 and not e["fallback"]):
                                errors.append({"arm":arm,"source":e["source"],"error":"empty_eligible_not_refused"})
                elif st=="relation_write":
                    key=e["source"];w=witness[key]
                    req(literal_eval(e["source_key"])==w["source_key"]and literal_eval(e["route_key"])==w["source_key"]and e["raw_sha"]==w["raw_sha"],"actual typed source key/write")
                    req(cases[key]["split"]=="train","held write leak")
                    ch["typed_source_key_writes"]+=1
                elif st=="actual_apical_context":
                    ch["apical_contexts"]+=1
                    if arm!="stock":
                        ch["apical_refusals"]+=e["row"] is None
                        if e["row"] is not None and e["reason"]!="native_selected_source_row":
                            errors.append({"arm":arm,"source":ekey,"error":"foreign_apical_context","reason":e["reason"]})
                        if e["reason"]=="no_current_source_row_witness" and e["row"] is not None:
                            errors.append({"arm":arm,"source":ekey,"error":"missing_witness_nonempty_apical"})
                elif st=="selected_provenance":
                    ch["selected_witness"]+=1
                    if ekey is not None:req(e["source_sha"]==witness[ekey]["raw_sha"],"apical source SHA mismatch")
            if st=="panel":
                req(arm in ARMS,"actual owner arm")
                c=cases[r["key"]]
                if r["tag"]!="stock-bare":
                    req(sum(e["stage"]=="hmce_begin"for e in r["geometry"])==1,"one actual panel source")
                req(list(c["response_ids"])+[50256]==r["expected"],"actual requested response")
                first=r["ranks"][0]if r["ranks"]else None
                eventful=bool(first and first["eventful"])
                k=(arm,r["tag"],r["split"]);g=groups[k]
                g["n"]+=1;g["exact_free_eos"]+=bool(r["exact"])
                g["first_eventful"]+=eventful
                g["first_eventless_or_missing"]+=not eventful
                g["first_eventful_wrong"]+=eventful and first["winner"]!=r["expected"][0]
                g["first_eventful_correct"]+=eventful and first["winner"]==r["expected"][0]
                g["first_correct_but_not_exact_eos"]+=eventful and first["winner"]==r["expected"][0] and not r["exact"]
                g["learned_eos"]+=bool(r["actual"]["learned_eos"])
                g["eventless_decisions"]+=r["actual"]["eventless_decisions"]
                g["full_score_arrays"]+=len(r["ranks"])
                g["physical_ticks"]+=r["actual"]["physical_ticks"]
                # Frozen donor full score audit handles exact rank and winner numerical checks.
                for e in r["geometry"]:check(e,arm,geometry=True,ekey=r["key"])
            elif arm in ARMS:
                check(r,arm)
                if st=="arm_terminal":report_arms[arm]=r
            if st=="terminal":terminal=r
    complete=bool(terminal and terminal.get("status")=="COMPLETE")
    if complete:
        req(len(report_arms)==4 and terminal["same_owner"],"all four exact owners")
        for arm in ARMS:
            req(checks[arm]["typed_source_key_writes"]==72 and checks[arm]["actual_source_witness"]==88,"actual source inventory 72 lessons+8pre+8post")
    return dict(seed=start["seed"],raw_sha=h.hexdigest(),lines=n,terminal_status=terminal.get("status")if terminal else "PARTIAL",structural_errors=errors,
                supplemental_pass=complete and not errors,checks={k:dict(v)for k,v in checks.items()},
                split_metrics={"/".join(k):dict(v)for k,v in groups.items()},unknown_scope_limit="Unsupported/unknown raw grammar is rejected, and empty eligible actual-bank / missing-witness refusal independently tested by donor isolated native component tests. Whole-owner frozen fixed panel has known visible source colors and held templates; no added unknown identity rollout or standalone semantics claim.")
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--vocab",type=Path,default=Path("/tmp/lane1-ask-assets/data/gpt2/vocab.json"));p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(a.raw,a.vocab)
    with a.out.open("x")as f:json.dump(res,f,sort_keys=True,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in res.items()if k in ("seed","terminal_status","supplemental_pass","checks","structural_errors")},indent=2))
if __name__=="__main__":main()
