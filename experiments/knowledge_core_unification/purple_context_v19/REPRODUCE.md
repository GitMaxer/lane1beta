# Reproduce actual P19
Exact common research tree bce7df6f994b2b6bd4ae556a661ea0c33542552c,
native runtime source 87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71,
actual CPU Torch 2.9.1, public full GPT-2 BPE 50,257. From this
directory use public assets and the verified receiver source.
Set C to experiments/knowledge_core_unification in exact common
checkout, REPO to actual receiver source root, ASSETS to public
tokenizer assets root. Configure:
```sh
export PYTHONPATH="$C/relation_native:$C/native_pilot:$C/pole_reader:$C/pole_writer:$C/pole_witness:$C/context_transport:$C/fact_trace_bank:$C/relation_edge_index:$C/relation_panel:$C/relation_fact_proposal:$C/next_native:$REPO"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p raw_reproduced
for seed in 2963 2971; do
 for route in context fact; do
  for credit in stock hard dose; do
   python run.py --seed "$seed" --route "$route" --credit "$credit" --repo "$REPO" --assets "$ASSETS" --out "raw_reproduced/${seed}_${route}_${credit}.json"
  done
 done
done
python audit.py raw_reproduced/*.json --out summary_reproduced.json
python -m unittest -v test_credit
```
Raw local per-call scores are independently verified and compressed;
internal owner/read/trace/teacher receipts and arrays are not
published. The two-source exact native write/registration provenance,
actual teacher scope and runtime pins come from common A2959.
All P19 arms are disposable fresh owners, no saved/private model.
