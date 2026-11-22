# Time-Series-Library integration

`patch_tslib.py` adds our losses to the unmodified [Time-Series-Library](https://github.com/thuml/Time-Series-Library) (tested at commit `4e938a1767106324dd753b2a44832bf870a0252e`) with four small, idempotent changes:

1. `_select_criterion` returns `WSTLoss` for `--loss WST_AR`, `WST_SAR`, `WST_AR_WC` and the official FreDF objective for `--loss FREDF`;
2. the loss parameters are added to the optimiser as a separate group (learning rate 3e-3, excluded from the learning-rate schedule);
3. validation uses the MSE for every loss, so early stopping selects models in the same way for all of them;
4. loss names ending in `_WC` train 2 epochs with MSE first (warm start) and, after early stopping, 2 MSE epochs from the selected model (cool-down), kept only if the validation MSE improves. The large `pred.npy` / `true.npy` arrays are not written unless `SAVE_PRED=1`.

```bash
git clone https://github.com/thuml/Time-Series-Library && cd Time-Series-Library
git checkout 4e938a1767106324dd753b2a44832bf870a0252e
pip install -r requirements.txt
cp ../tslib/wst_loss_torch.py . && python ../tslib/patch_tslib.py
# any official script, with the loss changed:
bash scripts/long_term_forecast/ETT_script/iTransformer_ETTh2.sh   # add  --loss WST_AR_WC  to the python command
```

Notebook `notebooks/F_SOTA_Backbones_TSLib.ipynb` does all of this automatically: it reads every official script, runs each command once per loss, checks from the library's printout that the requested loss was used, deletes checkpoints after every run, adapts the closest dataset's script when no official script exists, saves one JSON per run and resumes from earlier Kaggle outputs.
