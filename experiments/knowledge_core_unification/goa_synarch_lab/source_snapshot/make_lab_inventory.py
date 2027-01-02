"""Generate compact research inventory from offline runner receipt, no experiments."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
r=json.loads((ROOT/"D10_TEST_RECEIPT.json").read_text())
descriptions={
 "B01":("adaptive read budget","synthetic","HOLD: drift regressions and simple requests harmed; no native gain"),
 "B02":("OOD-gated depth scheduler","synthetic","HOLD: protected simple/shift gate works but false proof count worsened"),
 "B03":("source-lineage crosscheck","synthetic","HOLD: apparent distinct roots cannot detect correlated/hidden faults"),
 "B04":("new observation acquisition","synthetic external sensor","conditional utility only: actual fresh modeled observation helps; no authority promotion"),
 "B05":("sequential causal observation selection","synthetic external sensor","HOLD general adaptation: independent gain small, shared/stale source counterexamples; freshness stronger"),
 "C01":("actual Orange G32 + Yellow GY12 detached proof/rank","actual pinned source + synthetic fixture","qualified interface smoke: rank candidate-only; complete exact proof full Map, no shortlisting authority"),
 "C04":("mixed-curvature local ranking","synthetic typed graph","conditional H/C ranking gain, exact index remains strongest known graph baseline; not facts"),
 "C05":("strict clique / restricted 2-plex / quasi","synthetic observed graph","qualified separate semantics: exact membership vs hypothetical unknown; adaptive relaxed default HOLD"),
 "C06":("active observation for compatible groups","synthetic sensor + graph","conditional dynamic topology acquisition utility; relaxed advantage not qualified; hidden faults remain"),
 "D01-D03":("operator API, actual GY31 count, adversarial audit","detached mixed actual pinned fixture","qualified lab contracts and receipts, no production authority; 11 semantic tasks"),
 "D04":("exact count implementation dispatcher","actual pinned GY31 + generated actual Maps","HOLD external learned planner; internal adaptive stronger"),
 "D05":("acquisition → author revision → reissued exact proof","actual pinned source + synthetic trusted fixture issuer","qualified detached causal interface; no real source/native owner, geometry not proof"),
 "D06":("declared dependency-loss cut","actual GY37 label diagnostic + synthetic lineage","qualified finite conditional diagnostic; lineage trust unresolved, no deletion/independence claim"),
 "D07":("semantic intent qualifier","synthetic partial requests","qualified deterministic guard; HOLD geometric inference of absent intent"),
 "D08":("multiway vs binary / factor count / tree DP","synthetic positive typed graph","conditional kernels only; distinct count/output, no formal WCOJ or default speed claim"),
 "D09":("episodic exact implementation choice","synthetic typed graph","HOLD online selector; oracle headroom too small versus fixed family")
}
entries=[]
for g in r["groups"]:
 name=g["id"];title,scope,decision=descriptions[name];base=Path(g["directory"])
 entries.append(dict(id=name,title=title,scope=scope,decision=decision,
     reports=[str(base/p)for p in g["reports"]],test_modules=[str(base/(m+".py"))for m in g["modules"]],
     test_count=g["tests"],test_status=g["status"],live_manifests=[str(base/x["manifest"])for x in g["checksums"]],
     checksum_entries=sum(x["entries"]for x in g["checksums"]),pinned_local_source=g["pinned"],
     native_execution=False,production_authority=False,write_permitted=False))
d08=json.loads((ROOT/"multiway_d08/result.json").read_text())
metrics={}
for panel in ("held","shift"):
 for purpose in ("count","all"):
  z=[v for v in d08["rows"]if v["panel"]==panel and v["purpose"]==purpose and v["cap"]==10000000]
  metrics[panel+"/"+purpose]={m:sum(v["work"]for v in z if v["method"]==m)for m in sorted(set(v["method"]for v in z))}
out=dict(schema="goa.lab.handoff.v1",scope="SYNARCH delegated B/C/D work only; root-owned A/C02/C03 not counted",offline=True,
         actual_regression=dict(groups=len(entries),tests=r["total_tests"],passed=r["passed_tests"],skips=r["skipped_tests"],
                                manifests=sum(len(g["checksums"])for g in r["groups"]),checksum_entries=sum(x["entries"]for g in r["groups"]for x in g["checksums"]),examples=len(r["examples"])),
         test_environment=dict(python=r["python"],numpy="2.3.5",platform=r["platform"]),
         entries=entries,operator_lab_breakdown={"D01":11,"D02":4,"D03":10,"note":"already included once in D01-D03 runner group"},
         archived_manifests=r["archived_manifests"],actual_source_pins={
          "C01":{"manifest":"joint_c01/SOURCE_MANIFEST.json","verified_blobs":36,"orange":"ed84b4182e2f52fc4884d1815e2d8735676bdc18","yellow":"b7425802ec61d9bb837085cf85cdb4022ee29adc","ultimate":"a262b357b862b295c8ecb9396e82ceeb407b2b15"},
          "D02":{"manifest":"operator_lab/gy31_pinned/MANIFEST.json","verified_files":6,"yellow":"b7e1315460d3fbab580c2c0bac7b44bd8b3cec73"},
          "D06":{"manifest":"resilience_d06/gy37_pinned/MANIFEST.json","verified_files":9,"yellow":"6b09da99caf559c328cd14344bf2d66096653dee"},
          "shared_ultimate_sha256":"68e2cecd92a40d2a110efb4811a75939b67a30a1398801a2bafb069497454998"},
         d08_final=dict(calls=len(d08["rows"]),qualified=sum(x["status"]=="exact_finite_observed"for x in d08["rows"]),work=metrics),
         authority_limits=["all results detached; no native language, physiology, GPU energy or neuromorphic qualification",
                           "geometry candidate-only; no global completeness from shortlist",
                           "source label is not empirical independence; incomplete lineage undefined",
                           "hypothesis and proposal are not authoritative observations",
                           "exact finite count distinct from proof, selected witness and full output",
                           "production source authentication, owner lease, current graph scope and actual native interface still required"],
         next_steps=["preserve immutable HKB + context/version-bound GOA query plan",
                     "delegate explicit recursive/observed count contracts to actual qualified Yellow",
                     "optional chart only for candidate ranking; full verifier remains mandatory",
                     "evaluate new observation freshness/independence and external author path before production writes",
                     "integrate with actual owner and measure causal content/EOS/old-skill retention before native activation"],
         hold=["external learned count dispatcher D04","episodic implementation selector D09","automatic relaxed group inference C05-C06","semantic intent inference from cue alone D07","automatic proof or write from geometry/source agreement"],
         receipts="D10_TEST_RECEIPT.json")
(ROOT/"LAB_INVENTORY.json").write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
