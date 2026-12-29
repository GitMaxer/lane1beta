# Public-only replay instructions
Use the published independent CPU workspace [instructions](../pilot-complete/REPRODUCE.md) for native package 4aa429014f4a06ddc96b5140081389e98d477b6b, public GPT2 assets and earlier public research source. Their SHA values appear in prior documents. The historical overnight Wave01 report explicitly specified torch2.16.0+cpu; current independent later workspace uses 2.9.1+cpu. The latter fails exact original Wave22 state hashes despite correct tick count. Install torch2.16.0+cpu into a separate directory and put it before standard deps. No original private donor/read archives needed. This replays the subset of original Wave22 factor-donor panels used in Wave26, not the unrelated off/own-donor panels.
 
```bash
source independent_protocol/env.sh
mkdir -p wave26_rebuild
python -m pip install --no-deps --target wave26_rebuild/torch216 --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
export PYTHONPATH="$PWD/wave26_rebuild/torch216:$PWD/prior/wave-26-functional-drift:$PYTHONPATH"
python -c 'import torch; print(torch.__version__); assert torch.__version__=="2.16.0+cpu"'
# Copy rebuild_wave26.py into independent_protocol/ from this report folder.
for seed in 193 194; do
 python -u independent_protocol/rebuild_wave26.py --assets /path/to/assets --dir wave26_rebuild --published prior/wave-22-plasticity-localization --seed "$seed" --arm factor
done
python -u independent_protocol/rebuild_wave26.py --assets /path/to/assets --dir wave26_rebuild --published prior/wave-22-plasticity-localization --seed 193 --arm both_freeze
for arm in both_freeze mesh_encoder_freeze; do
 python -u independent_protocol/rebuild_wave26.py --assets /path/to/assets --dir wave26_rebuild --published prior/wave-22-plasticity-localization --seed 194 --arm "$arm"
done
python wave26_rebuild/verify_rebuild.py --dir wave26_rebuild --prior prior/wave-26-functional-drift
(cd wave26_rebuild && python -m unittest -v test_verify_rebuild.py)
```

The two local regenerated donor .pt files are not included in repository; their serialized SHA256 can be checked against the public original manifest, and native W SHA against published states. Code loads only its newly generated local donor, uses weights_only=True, checks shape, source, vocab, owner, digest, and restores original post-training W after panel. New actual native panel ticks are counted separately from the original historical study. No runtime transplant or production modification.
