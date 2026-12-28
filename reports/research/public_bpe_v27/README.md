# V27 — real public GPT-2 BPE/VSA, fresh full native Flat receiver

Started ~01:15 UTC. The previous synthetic-token experiments are not
a tokenizer/corpus/G3 benchmark. Here instantiate the **actual**
Flat constructor, 2×128 coincidence cortex, native public
CompositionalVSABPEEncoder, GPT-2 BPE and strict generation/teacher
trace. No external model weights or inference, no private root.
Source [openai-community/gpt2 files](https://huggingface.co/openai-community/gpt2/tree/main)
and [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers),
oracle version 0.22.1. Only public vocab/merges/tokenizer configuration
downloaded, their exact SHA256 verified on all runs:

- vocab.json 196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783
- merges.txt 1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5
- tokenizer.json 8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6

Actual BPE oracle ID equality and byte decode roundtrip **65/65**,
13 strings per each of 5 native owners (8 controlled prompts + 5
Unicode examples; same strings repeated across seeds). Public BPE
full vocabulary has 50,257 IDs, native SLL registers fixed
**287** candidate IDs (256 byte IDs + predeclared general task
words + native EOS); all registered columns compete, no per-case
answer mask or external generation. Real input token IDs not remapped.
This is a restricted output vocabulary; do not claim all GPT-2 IDs
in generation. Original controlled color prompts, not natural-language
benchmark or general semantic reasoning.

Both variants use explicit SLL-only fixture seam with TDR/episodic/
BA44 disabled, 3 ticks per token, native eventful teacher/free
rollout and actual VSA representations. Stock variant retains
native threshold/stochastic settings; controlled variant changes
threshold to -80 and stochastic false only on fresh fixture.
Train cup/book/lamp object families versus heldout bowl/coat
templates, no exact prompt/family overlap. One train and one heldout
object per class in this first run. Actual owner snapshots restored
by strict teacher/free routines. Compact cumulative statistics and
clean candidate bit equal on every completed run.

## Results: 5 owners (709 smoke controlled + 719/727 paired stock/control)

40 actual teacher positions, 120 native teacher ticks, all eventful;
90 actual free rollouts, 819 physical free ticks, zero eventless.
Untrained all 20 exact-free cases fail. Old-fit 7/10 exact.
New-only old **0/10**, new 7/10. Cumulative old 2/10, new 3/10.
Protected policy (constrained proposal or explicit fallback to old
weights) old 7/10, new 0/10. **Real BPE initial transfer/retention
gate negative**; no safe claim of robust knowledge preservation.
The original runs did not record whether protected arm had solver
abstention separately from a zero-novelty candidate; current script
now records that distinction on rerun, so do not ascribe the result
to successful constrained learning. Stock/control 719 identical
exact counts; 727 controlled cumulative worse new result, no
evidence threshold adjustment helps. No G3 fit, GPU, external LLM
or production modification.

```sh
# Acquire only the pinned public tokenizer assets, not model weights.
mkdir -p /tmp/lane-public-gpt2
for f in vocab.json merges.txt tokenizer.json; do
  curl -fsSL "https://huggingface.co/openai-community/gpt2/resolve/main/$f" -o "/tmp/lane-public-gpt2/$f"
done
# Use tokenizers==0.22.1, torch CPU and native repo dependencies.
export PYTHONPATH=$PWD:$PWD/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_research_public_bpe.py
python tools/probes/deep_research_v_public_bpe.py --assets /tmp/lane-public-gpt2 --seeds 709 --mode controlled --train-count 1 --holdout-count 1 --output-dir /tmp/v27smoke
python tools/probes/deep_research_v_public_bpe.py --assets /tmp/lane-public-gpt2 --seeds 719 727 --mode both --train-count 1 --holdout-count 1 --output-dir /tmp/v27panel
```
Two focused inventory/asset guard tests and actual full constructor
experiments. Future V29: expand train families with true BPE context
and roles, preserve matched physical acquisition/free budgets;
explore native on-policy feature rehearsal, not cross-path reuse,
before claiming transfer. No widening of production default.
