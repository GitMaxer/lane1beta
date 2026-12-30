const fs=require("fs"),crypto=require("crypto"),path=require("path");
const read=p=>fs.readFileSync(path.join(__dirname,p),"utf8");
const {BindingCore}=Function(read("role_core_FINAL2.js"))();
const raw=Function("BindingCore",read("role_harness_FINAL2.js"))(BindingCore);
const manifest=JSON.parse(read("MANIFEST.json"));
for(const x of raw){const buffer=Buffer.from(JSON.stringify(x));const h=crypto.createHash("sha256").update(buffer).digest("hex");if(h!==manifest.raw.find(v=>v.seed===x.seed).sha)throw Error("exact replay mismatch");console.log(buffer.toString("utf8"))}
