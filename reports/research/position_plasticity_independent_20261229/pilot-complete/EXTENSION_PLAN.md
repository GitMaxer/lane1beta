# Planned independent family extension (before any outcomes on these families)
   
This extension is **not part of the 24-arm preregistered pilot**. It follows pilot protocol without tuning on failed acquisitions. Run only after pilot is stabilized; all planned failures remain visible. Add additional novel payload pairs and typed role/history families:
   
| Seed | Payloads | Intended contrast | Fillers |
|---|---|---|---|
| 305 | `stone` / `the bright red bird` | 1-vs-4 content, distinct suffix | Irene, Ravi, Malik, Noemi, Yara |
| 306 | `bright red bird` / `the bright red bird` | 3-vs-4 content, shared multi-token suffix | Oleg, Priya, Maja, Felix, Sara |
| 307 | `café` / `naïve green leaf` | native UTF-8 bytes and variable length | Яна, Мирон, Léa, Dario, Mei |
| 308 | `étoile` / `another quiet lake` | native accented lexical distinction and variable length | Sofia, Αλέξης, Ren, Vera, Omar |
   
Exact histories fixed before any outcome: 
- 305: "the field is open", "the bird calls"
- 306: "the river flows", "the village wakes"
- 307: "the café opens", "the street is empty"
- 308: "the stars appear", "the lake is calm"
   
Use same six arms, fixed waves, no alternate tokenizer or target-specific inference. Record actual GPT2 content-token length and exact raw byte receipt; if any response exceeds fixed probe cap (5 in legacy old lexical qualification, 8 role and after control), mark cap limitation and do not silently substitute. This is a new extension, not retrospective threshold adjustment; if necessary, preregister a separately matched higher uniform cap protocol for all extension arms before launch.

Additional desired suite after extension: fresh acquisition families across >=5 content lengths with truly independent stimulus representations and adversarial/eventful ambiguous aliases; more seeds per family; split training and held-out lexical/role payloads (currently same payload vocabulary but novel role/context forms); independent source-registration order and event timing; calibrated old identity preservation and abstention; actual GPU pilot only after all such controls qualify. Existing source-authority diagnostics are not output-silence guarantees.
