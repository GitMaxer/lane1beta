let n=0;function ck(x,m){assert(x,m);n++}
const seed=419,w=world(seed),t=buildTraining(w,seed),m=learn(t.grounding,t.train,t.cal);
ck(m.kc.length===5&&m.rc.length===5,"observed raw cue clusters");
ck([...m.models.values()].filter(x=>x.state==="learned").length===12,"learned 3+4+5 role schemas");
ck(t.train.every(e=>!Object.hasOwn(e.record.request,"roles")&&!Object.hasOwn(e.record.request.root,"kind")&&!Object.hasOwn(e.record.request,"target")),"no symbolic inference labels or target");
const leaves=Array.from({length:8},(_,u)=>{let ms=measurement(w,u,seed+u*99);return leaf(w,u,0,ms)}),tri=tree("tri",leaves.slice(0,3));
let nsrc=0,src=(spec,roles,opts={})=>{let id="test|"+(++nsrc);return actualSource(spec,roles,2,seed+nsrc*77,id,opts)};
for(let r=0;r<3;r++){let q=src(tri,[r]);ck(m.predict(q.record.request,"pointer").value===q.record.witness.target,"actual learned root role");ck(m.inverse(q.record.request.root,q.record.witness.target,"pointer")===m.roleCluster(q.record.request.roleSignals[0])[0],"actual root inverse")}
let nested=tree("tri",[leaves[0],leaves[1],tree("tri",leaves.slice(3,6))]),q=src(nested,[0,1]);ck(m.predict(q.record.request,"pointer").value===q.record.witness.target,"unseen nested path");
ck(JSON.stringify(m.inversePath(q.record.request.root,q.record.witness.target,"pointer"))===JSON.stringify(q.record.request.roleSignals.map(s=>m.roleCluster(s)[0])),"nested inverse");
let child1=tree("tri",leaves.slice(3,6)),child2=tree("tri",leaves.slice(3,6)),collision=tree("tri",[child2,leaves[0],child1]),c=src(collision,[0]);ck(m.predict(c.record.request,"pointer").value===c.record.witness.target&&m.predict(c.record.request,"tensor_semantic").value===null,"distinct event identity despite structural vector alias");
ck(m.inversePath(c.record.request.root,c.record.witness.target,"pointer")!==null&&m.inversePath(c.record.request.root,c.record.witness.target,"tensor_semantic")===null,"inverse actual event address collision");
let q2=src(tri,[0],{missing:new Set(["test|"+(nsrc+1)+"|node0|0"])});ck(m.predict(q2.record.request,"pointer").value===q2.record.witness.target&&m.inverse(q2.record.request.root,q2.record.witness.target,"pointer")===null,"missing alternative inverse refusal");
let q3=src(tri,[0],{missing:new Set(["test|"+(nsrc+1)+"|node0|2"])});ck(m.predict(q3.record.request,"pointer").value===null,"missing target refuse");
let du=src(tree("tri",[leaves[2],leaves[1],leaves[2]]),[0]);ck(m.inverse(du.record.request.root,du.record.witness.target,"pointer")===null,"repeated referent inverse ambiguous");
ck(m.predict(src(tri,[4]).record.request,"pointer").value===null,"out-of-arity observed closure");
ck(m.predict(src(tree("negated",leaves.slice(0,3)),[0]).record.request,"pointer").value===null,"negation actual closure");
ck(m.predict(src(tri,[0],{blends:[1]}).record.request,"pointer").value===null,"unsupported mid-cue refuse");
let aa=actualSource(tri,[0],2,seed,"alias-a"),bb=actualSource(tri,[1],2,seed,"alias-b",{signalRoles:[0]});ck(JSON.stringify(aa.record.request.roleSignals)===JSON.stringify(bb.record.request.roleSignals)&&m.predict(bb.record.request,"pointer").value!==bb.record.witness.target,"exact same measured cue distinct actual witness negative");
let forged={record:{...t.train[0].record},owns:t.train[0].owns},failure=false;try{learn(t.grounding,[forged,...t.train.slice(1)],t.cal)}catch(e){failure=true}ck(failure,"forged observed source witness refused");
return n;