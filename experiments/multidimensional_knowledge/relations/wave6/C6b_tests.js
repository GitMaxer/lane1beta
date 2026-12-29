const f=fixture(223),m=learn(f.ep,"chart"),dense=learn(f.ep,"dense"),graph=learn(f.ep,"graph");
let n=0;function check(x,msg){assert(x,msg);n++}
check(m.length===4&&dense.length===4&&graph.length===4,"actual independent groups");
check(f.known.every(w=>PROBES.slice(0,2).every(([u,c])=>w.step(u,c)===f.known[0].step(u,c))),"shared fixed cheap observations");
check(PROBES.every(([u,c])=>f.alias.step(u,c)===f.known[0].step(u,c)),"all available actual alias observations");
check(IDS.slice(8).some(u=>CUES.some(c=>f.alias.step(u,c)!==f.known[0].step(u,c))),"alias distinct queried mapping");
let s=makeSource(f.known[0]),r=s.observe(0),copy={...r};check(s.owns(r)&&!s.owns(copy),"receipt identity");
let s2=makeSource(f.known[0]);check(!s2.owns(r),"foreign source receipt");
check(policy(m,makeSource(f.known[0],1,f.known[1]),[8,"shift"],"active",42).status==="boundary_or_source","actual transition boundary");
check(policy(m,makeSource(f.known[0]),[8,"shift"],"fixed",42).value===null,"ambiguous fixed evidence refused");
check(policy(m,makeSource(f.known[0]),[8,"shift"],"active",42).value===f.known[0].step(8,"shift"),"actual active acquisition");
check(policy(m,makeSource(f.known[0]),[8,"shift"],"active",42,0).value===null,"zero budget refusal");
check(policy(m,makeSource(f.alias),[8,"shift"],"all",42,18).status==="conditional_candidate","fully observed alias only conditional");
check(policy(m,makeSource(f.unknown),[8,"shift"],"active",42).value===null,"independent unknown refuses");
return n;