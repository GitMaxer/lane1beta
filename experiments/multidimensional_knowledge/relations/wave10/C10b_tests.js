let n=0;function ck(x,m){assert(x,m);n++}
const seed=347,w=sourceWorld(seed),t=training(w,seed),m=learner(t.ground,t.train,t.cal);
ck(m.prototypes.size===12&&m.rc.length===4&&m.qc.length===2,"learned raw identity and cue prototypes");
ck(t.train.every(e=>!Object.hasOwn(e.record.request,"target")&&!Object.hasOwn(e.record.request,"role")&&!Object.hasOwn(e.record.request,"relation")),"no target or symbolic cue in actual query");
ck([...m.models.values()].filter(x=>x.state==="learned").length===4&&[...m.models.values()].filter(x=>x.state==="observed_closed").length===4,"actual consequence gate");
ck(Object.values(m.qualification).every(v=>v.modes.signed.correct===v.n),"independent calibration witnesses");
let e=(a,b,r,k,opts={})=>eventSource(w,a,b,r,k,2,seed+27,"test|"+a+"|"+b+"|"+r+"|"+k,opts);
for(let [a,b,r,k]of [[0,3,"forward",0],[8,9,"forward",1],[8,2,"reverse",0]]){let x=e(a,b,r,k);ck(m.predict(x.record.request,"signed").value===x.record.witness.target,"unseen actual witness")}
ck(m.predict(e(0,3,"negated",0).record.request,"signed").value===null,"negation absence");
ck(m.predict(e(0,3,"symmetric",0).record.request,"signed").value===null,"symmetric direction absence");
ck(m.predict(e(0,3,"forward",0,{missing:0}).record.request,"signed").value===null,"missing role refusal");
ck(m.predict(e(0,3,"forward",0,{relBlend:2}).record.request,"signed").value===null,"ambiguous positive/negation");
ck(m.predict(e(0,3,"forward",0,{roleBlend:1}).record.request,"signed").value===null,"ambiguous role");
ck(m.predict(e(12,3,"forward",0).record.request,"signed").value===null,"unregistered identity");
let x=measurementSource(w,8,seed),y=measurementSource(w,9,seed+1);
let a=eventSource(w,8,9,"forward",0,2,seed,"paired-a",{measurements:[x,y]}),b=eventSource(w,9,8,"forward",0,2,seed,"paired-b",{measurements:[y,x]});
ck(a.record.request.observations[0].vector===b.record.request.observations[1].vector&&m.predict(a.record.request,"signed").value===8&&m.predict(b.record.request,"signed").value===9,"same actual measured vectors reversed");
ck(m.predict(a.record.request,"sum").value===m.predict(b.record.request,"sum").value,"exact bag invariance");
let bad=eventSource(w,8,9,"forward",1,2,seed,"paired-bad",{measurements:[x,y],signalRole:0});ck(JSON.stringify(a.record.request.roleSignal)===JSON.stringify(bad.record.request.roleSignal)&&m.predict(bad.record.request,"signed").value!==bad.record.witness.target,"hidden role alias failure retained");
let forged={record:{...t.train[0].record},owns:t.train[0].owns},failure=false;try{learner(t.ground,[forged,...t.train.slice(1)],t.cal)}catch(e){failure=true}ck(failure,"forged observed witness refused");
let r=evaluate(seed);ck(r.groundedCollision.signed.refused===6,"grounded identical-sensor collision refuse");
ck(r.rows["hidden_entity_alias|signed"].wrong===24,"unregistered indistinguishable identity negative");
return n;