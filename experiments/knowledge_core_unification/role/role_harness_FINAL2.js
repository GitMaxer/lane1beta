"use strict";
const rng=s=>()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296};
const roleIds=["r0","r1","r2","r3"],key=JSON.stringify;
const names=[
["Aró","Bex","Cind","Drel","Evar","Fyn","Gell","Hest","Ivar","Jurn","Kest","Lorn","Mave","Noss"],
["alder fin","brass seed","copper ash","dawn reed","elm shell","faint stone","glass fern","hollow leaf","indigo dust","jade moon","kind rain","lilac thread","mild glow","north salt"],
["amber! leaf","blue múun","cold thread","dusk glass","even reed","fine ash","gold fern","hazy cloud","iris seed","jade salt","keen shell","low rain","moon dust","night clay"]];
const ctxs=[["Hall","Nook"],["quiet hall","small nook"],["east vault","west vault"]];
const fact=[
 (c,a)=>({raw:c+" records "+a[0]+" carrying "+a[2]+" "+a[1]+" at "+a[3],slots:["context","r0","r2","r1","r3"],polarity:"positive"}),
 (c,a)=>({raw:"At "+a[3]+" within "+c+", "+a[1]+" of "+a[2]+" belongs to "+a[0],slots:["r3","context","r1","r2","r0"],polarity:"positive"}),
 (c,a)=>({raw:c+" denies "+a[0]+" carrying "+a[2]+" "+a[1]+" at "+a[3],slots:["context","r0","r2","r1","r3"],polarity:"negative"})];
const query=[
 (c,a)=>({raw:"Within "+c+", from "+a[0]+" with "+a[1]+", which shade?",slots:["context","r0","r1"],destination_role:"r2",polarity:"positive"}),
 (c,a)=>({raw:"At "+a[3]+" in "+c+", "+a[0]+" with "+a[1]+": what shade?",slots:["r3","context","r0","r1"],destination_role:"r2",polarity:"positive"}),
 (c,a)=>({raw:c+" asks, "+a[2]+" at "+a[3]+": which carrier?",slots:["context","r2","r3"],destination_role:"r0",polarity:"positive"}),
 (c,a)=>({raw:"Where in "+c+" does "+a[0]+" carry "+a[2]+" "+a[1]+"?",slots:["context","r0","r2","r1"],destination_role:"r3",polarity:"positive"}),
 (c,a)=>({raw:"Which object, "+a[0]+" at "+a[3]+" inside "+c+"?",slots:["r0","r3","context"],destination_role:"r1",polarity:"positive"}),
 (c,a)=>({raw:"Within "+c+", "+a[0]+" denies holding "+a[1]+": which shade?",slots:["context","r0","r1"],destination_role:"r2",polarity:"negative"}),
 (_,a)=>({raw:"From "+a[0]+" with "+a[1]+", which shade?",slots:["r0","r1"],destination_role:"r2",polarity:"positive"}),
 (c,a)=>({raw:"Concerning "+a[1]+" and "+a[0]+" of "+c+", hue requested?",slots:["r1","r0","context"],destination_role:"r2",polarity:"positive"})];
function run(seed){
 let R=rng(seed),core=new BindingCore(),ground=[],charts=[],edits=[],factRows=[],evals=[],n=0;
 let directions=Array.from({length:16},()=>{let a=Array.from({length:16},()=>R()-.5),m=Math.sqrt(a.reduce((s,x)=>s+x*x,0));return a.map(x=>x/m)});directions[5]=directions[4].slice(); // deliberate noninjective anchor geometry
 // Random independently observed identity permutation avoids fixed answer identity between seeds.
 let order=Array.from({length:14},(_,i)=>i);for(let i=13;i>0;i--){let j=Math.floor(R()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
 let entity=i=>"E"+order[i],context=i=>"C"+i;
 for(let p=0;p<3;p++){for(let i=0;i<14;i++){let r={source_id:"ground:"+p+":"+i,literal:names[p][i],kind:"identity",anchor_id:entity(i),direction:directions[i]};core.addGround(r);ground.push(r)}
 for(let i=0;i<2;i++){let r={source_id:"ctx:"+p+":"+i,literal:ctxs[p][i],kind:"context",anchor_id:context(i),direction:directions[14+i]};core.addGround(r);ground.push(r)}}
 function render(f,p,c,a){return f(ctxs[p][c],a.map(i=>names[p][i]))}
 function chart(f,kind,p,c,a,scope,variant=false){let z=render(f,p,c,a);if(variant)z.raw+="!";let receipt={...z,source_id:"chart"+(++n),revision:1,kind,scope};core.addChart(receipt);charts.push(receipt);return receipt}
 // Independently observed role alignments for several literal families. No role IDs injected into inference.
 for(let f of fact)for(let i=0;i<3;i++)chart(f,"event",0,i%2,[i,i+2,i+4,i+6],"fit");
 for(let f=0;f<7;f++)for(let i=0;i<3;i++)chart(query[f],"query",0,i%2,[i,i+2,i+4,i+6],"fit");
 // Real paired source role evidence on two different observed input signatures, independently acquired lexical calibration.
 for(let f of [0,1])for(let stage of ["fit","cal"]){let p=stage==="fit"?0:1,c=stage==="fit"?0:1,a=stage==="fit"?[0,2,4,6]:[1,3,5,7];let x=chart(query[f],"query",p,c,a,stage),y=chart(query[f],"query",p,c,a,stage,true);core.addEdit(x.source_id,y.source_id);edits.push([x.source_id,y.source_id])}
 function add(id,c,a,f=0,revision=1){let z=render(fact[f],2,c,a),r={occurrence_id:id,source_id:"occ-source:"+id,revision,polarity:z.polarity,raw:z.raw};let out=core.ingest(r);if(out.status==="no-authority")throw Error("fact chart");factRows.push({r,out,truth:{c,roles:a.map(entity)}});return out}
 add("o0",0,[0,1,4,7]);add("o1",0,[1,0,5,7],1);add("o2",1,[0,1,6,7]);add("o3",0,[2,3,6,8],1);add("o4",0,[2,3,9,10]);add("o5",0,[0,1,11,9],2);add("o6",0,[12,13,2,3]);add("o7",0,[12,13,2,3],1);add("o8",1,[8,9,10,11]);add("o9",1,[8,9,10,11],2);
 const panels=[
 ["swap",0,0,[0,1,4,7],"addressed",4],["swap",0,0,[1,0,5,7],"addressed",5],
 ["conj",1,0,[2,3,6,8],"addressed",6],["conj",1,0,[2,3,9,10],"addressed",9],
 ["inverse",2,0,[0,1,4,7],"addressed",0],["inverse",3,0,[1,0,5,7],"addressed",7],["inverse",4,0,[0,1,4,7],"addressed",1],
 ["context",0,1,[0,1,6,7],"addressed",6],["context",6,0,[0,1,4,7],"ambiguous",null],
 ["ambig-conj",0,0,[2,3,6,8],"ambiguous",null],["negative",5,0,[0,1,11,9],"addressed",11],
 ["unknown",0,1,[3,2,6,8],"unknown",null],["conflict",0,1,[8,9,10,11],"conflict",null],
 ["repeated-occurrence",0,0,[12,13,2,3],"addressed",2],["held-syntax",7,0,[0,1,4,7],"unknown",null],
 ["edit-transfer",2,0,[0,1,4,7],"addressed",0,true],["edit-transfer",3,0,[1,0,5,7],"addressed",7,true],
 ["edit-unknown",2,0,[0,1,4,7],"unknown",null,false,true]
 ];
 const totals={};for(let mode of ["authority","exact","pointer","bag","tensor","tensor_guard"])totals[mode]={correct:0,wrong:0,refused:0};
 for(let i=0;i<panels.length;i++){let [panel,f,c,a,status,target,variant,unseen]=panels[i],z=render(query[f],2,c,a);if(variant)z.raw+="!";if(unseen)z.raw+="??";let expected={status,anchor_id:target===null?null:entity(target)},row={id:"eval"+i,panel,raw:z.raw,expected,arms:{}};
 for(let mode of Object.keys(totals)){let r=core.query(z.raw,mode),ids=[...new Set(r.candidates.map(c=>c.anchor_id))],ok=r.status===status&&(status!=="addressed"||ids.length===1&&ids[0]===expected.anchor_id),q=totals[mode];if(ok)q.correct++;else if(r.status==="addressed")q.wrong++;else q.refused++;row.arms[mode]={r,ok}}evals.push(row)}
 // Lifecycle from actual source correction: new conflicting event changes the entire candidate set and invalidates exact old receipt.
 let q=render(query[0],2,0,[0,1,4,7]).raw,receipt=core.query(q),before=core.validate(receipt);let tampered=core.query(q);tampered.candidates[0].direction[0]+=1;let tamperSafe=!core.validate(tampered)&&core.validate(receipt);let noAuthority=core.ingest({occurrence_id:"unsupported",source_id:"foreign-unsupported",revision:1,polarity:"positive",raw:"unknown utterance"});let extra=add("o10",0,[0,1,6,7]);let ambiguous=core.query(q),stale=!core.validate(receipt);
 let retraction={occurrence_id:"o10",source_id:"occ-source:o10",revision:2,polarity:"retracted"};core.ingest(retraction);let afterRetract=core.query(q),restored=afterRetract.status==="addressed"&&afterRetract.candidates[0].anchor_id===entity(4);
 let oldO0=core.query(q);add("o0",0,[0,1,4,8],0,2);let revised=core.query(q),oldStale=!core.validate(oldO0);let historical=core.history.get("o0@1"),retained=historical.occurrence_id==="o0"&&historical.binding.r2.anchor_id===entity(4);
 let errors=0;for(let bad of [{occurrence_id:"o0",source_id:"occ-source:o0",revision:1,polarity:"retracted"},{occurrence_id:"o0",source_id:"foreign",revision:3,polarity:"retracted"}])try{core.ingest(bad)}catch(e){errors++}
 // Same literal detected through distinct grounding source with conflicting opaque identity: no guess.
 let aliasRaw=render(query[0],2,0,[0,1,4,7]).raw;core.addGround({source_id:"foreign-alias",literal:names[2][0],kind:"identity",anchor_id:entity(8),direction:directions[8]});let aliasConflict=core.query(aliasRaw);
 // Independent same-source chart/ground installation, randomized actual n-ary occurrence stream and exact symbolic set oracle.
 let rcore=new BindingCore();for(let x of ground)rcore.addGround(x);for(let x of charts)rcore.addChart(x);for(let [x,y] of edits)rcore.addEdit(x,y);
 const randomEvents=[],randomQueries=[],randomTotals={};for(let mode of ["authority","exact","pointer","bag","tensor","tensor_guard"])randomTotals[mode]={correct:0,wrong:0,refused:0};
 for(let i=0;i<96;i++){let p=Array.from({length:14},(_,j)=>j);for(let j=13;j>0;j--){let k=Math.floor(R()*(j+1));[p[j],p[k]]=[p[k],p[j]]}let a=p.slice(0,4),c=Math.floor(R()*2),f=i%7===0?2:i%2,z=render(fact[f],2,c,a),r={occurrence_id:"random-o"+i,source_id:"random-source"+i,revision:1,polarity:z.polarity,raw:z.raw};let out=rcore.ingest(r);if(out.status==="no-authority")throw Error("random source");randomEvents.push({r,a,c,out})}
 const cueMap=[[0,1],[0,1,3],[2,3],[0,1,2],[0,3],[0,1],[0,1]],destMap=[2,2,0,3,1,2,2];
 for(let i=0;i<120;i++){let old=randomEvents[Math.floor(R()*randomEvents.length)],f=i%7,a=old.a.slice(),c=i%5===0?1-old.c:old.c;if(i%9===0)[a[0],a[1]]=[a[1],a[0]];let z=render(query[f],2,c,a);if(i%8===0&&f>=2&&f<5)z.raw+="!";let relevant=randomEvents.filter(e=>(f===6||e.c===c)&&cueMap[f].every(k=>e.a[k]===a[k]));let conflict=relevant.some(x=>relevant.some(y=>x.c===y.c&&key(x.a)===key(y.a)&&x.r.polarity!==y.r.polarity)),eligible=relevant.filter(e=>e.r.polarity===z.polarity),ids=[...new Set(eligible.map(e=>entity(e.a[destMap[f]])))],expected={status:conflict?"conflict":ids.length===1?"addressed":ids.length?"ambiguous":"unknown",anchor_id:ids.length===1?ids[0]:null};
  let row={id:"r-query"+i,raw:z.raw,expected,arms:{}};
  for(let mode of Object.keys(randomTotals)){let r=rcore.query(z.raw,mode),ids=[...new Set(r.candidates.map(c=>c.anchor_id))],ok=r.status===expected.status&&(expected.status!=="addressed"||ids.length===1&&ids[0]===expected.anchor_id),q=randomTotals[mode];if(ok)q.correct++;else if(r.status==="addressed")q.wrong++;else q.refused++;row.arms[mode]={r,ok}}randomQueries.push(row)
 }
 return{seed,ground,charts,edits,factRows,evals,totals,randomEvents,randomQueries,randomTotals,identityPermutation:order,sourceGeometryCollision:[entity(4),entity(5)],lifecycle:{receipt,before,tamperSafe,noAuthority,extra,ambiguous,stale,retraction,afterRetract,restored,noRevival:receipt.authority_revision!==afterRetract.authority_revision,revised,oldStale,retained,errors,aliasConflict},storage:{groundAnchors:16,groundAliases:48,eventRows:core.events.size,historyRows:core.history.size,chartReceipts:core.charts.length,editPairs:core.edits.length,roleFactorsPerEvent:4}}
}
return [1063,1069,1087].map(run);