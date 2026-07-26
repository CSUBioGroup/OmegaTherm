# UniStable

UniStable: Unified prediction of protein stability changes from single and multiple mutations.

We also provides a user-friendly web server: https://zhanggroup.org/DeepTherm , where you can submit your data to get the predicted results of our model.


## Environment

Install Python dependencies:

```bash
pip install -r requirements.txt
```

The code expects ESM2 at:

```text
weights/esm2_t33_650M_UR50D/
```

If ESM2 is stored elsewhere, create a symlink or pass `--model-name-or-path` for scripts that expose the option.

## Data Format

Training and prediction files are CSV files. The core columns are:

```text
name     Optional sample identifier.
wt_seq   Wild-type amino-acid sequence.
mut_seq  Mutant amino-acid sequence.
pH       Experimental or assumed pH.
temp     Experimental or assumed temperature in Celsius. Required for ddG; filled with 25.0 when absent in some utilities.
ddG      ddG label for ddG training/evaluation.
dTm      dTm label for dTm training/evaluation.
```

For prediction, `predict_mutations.py` also accepts `sequence` plus `mutation` or `mutations` instead of `wt_seq` plus `mut_seq`. Mutation positions are 1-based, for example:

```csv
name,sequence,mutation,pH,temp
example_1,ACDEFGHIK,E4F,7.0,25.0
example_2,ACDEFGHIK,A1V;K9R,7.0,25.0
```

Multiple substitutions can be separated by semicolons, commas, or spaces.

## Training Overview

UniStable contains single-task ddG/dTm branches and one joint ddG+dTm branch. The single-task branches have three stages:

```text
Light PLM + Stage 1 + Stage 2
  -> self-distillation pseudo labels
      -> Stage 3 single-task pseudo-finetuned models
      -> cross-distillation joint model

Final prediction = Stage 3 single-task predictions + cross-distillation joint predictions
```

The arrows indicate either pretrained-weight transfer or pseudo-label/data flow. Stage 1 provides pretrained weights to Stage 2 and to the joint model. Stage 2 and the light PLM models provide teacher predictions for self-distillation. The self-distillation output feeds both Stage 3 single-task training and cross-distillation joint training. Stage 3 does not provide pretrained weights to the joint model; Stage 3 and the joint model are combined only at prediction time.

![UniStable training workflow](assets/unistable_training_workflow.svg)

The `ddG_light_plm.py` and `dTm_light_plm.py` scripts train light PLM models used by self-distillation. They are shown beside Stage 1/2 because they also provide teacher predictions for pseudo-label generation, but they are not part of the Stage 1/2/3 naming.

## Training Commands

Run all commands from the repository root:

```bash
cd Github_version
```

The cleaned training scripts are train-only: they do not evaluate on test sets during training, do not early-stop on test metrics, and save one final checkpoint after the configured number of epochs.

Train light PLM models:

```bash
python ddG_light_plm.py
python dTm_light_plm.py
```

Outputs:

```text
weights/single_ddG_light_plm_NB30_final.pt  # 8 epochs
weights/dTm_light_plm_NB30_final.pt         # 10 epochs
```

Train Stage 1 single-task rank models:

```bash
python ddG_LocalTransformer_AntiSym_rank.py
python dTm_LocalTransformer_AntiSym_rank.py
```

Outputs:

```text
weights/single_ddG_LocalTransformer_AntiSym_rank_final.pt  # 2 epochs
weights/single_dTm_LocalTransformer_AntiSym_rank_final.pt  # 8 epochs
```

Train Stage 2 single-task FullFT models:

```bash
python ddG_LocalTransformer_AntiSym_rank_FullFT.py
python dTm_LocalTransformer_AntiSym_rank_FullFT.py
```

Outputs:

```text
weights/single_ddG_LocalTransformer_AntiSym_rank_FullFT_final.pt  # 9 epochs
weights/single_dTm_LocalTransformer_AntiSym_rank_FullFT_final.pt  # 5 epochs
```

Generate self-distillation pseudo labels:

```bash
python add_cross_task_pseudo_labels.py
```

Default outputs:

```text
dataset/multi_muts/processed/mmseqs25_split_ddG_single_guard/ddG_train_single_plus_multi_mmseqs25_dTm_pseudo.csv
dataset/multi_muts/processed/mmseqs25_split_dTm_single_guard/dTm_train_single_plus_multi_mmseqs25_ddG_pseudo.csv
```

Train Stage 3 single-task pseudo-finetuned models:

```bash
python ddG_LocalTransformer_AntiSym_rank_FullFT_pseudo_finetune.py
python dTm_LocalTransformer_AntiSym_rank_FullFT_pseudo_finetune.py
```

Outputs:

```text
weights/single_ddG_LocalTransformer_AntiSym_rank_FullFT_pseudo_finetune_final.pt  # 2 epochs
weights/single_dTm_LocalTransformer_AntiSym_rank_FullFT_pseudo_finetune_final.pt  # 2 epochs
```

Train the cross-distillation joint model:

```bash
python joint_fullft_localtransformer_cross_pseudo.py
```

The joint model initializes its task modules from the Stage 1 rank checkpoints, uses the self-distillation pseudo-labeled ddG/dTm training files, uses `--trainable-scope full` by default, trains for 2 epochs, and saves:

```text
weights/joint_fullft_localtransformer_cross_pseudo_final.pt
```

## Evaluation

Evaluate Stage 3 single-task models and the cross-distillation joint model:

```bash
python evaluate_fullft_localtransformer_models.py \
  --ddg-fullft-weights ./weights/single_ddG_LocalTransformer_AntiSym_rank_FullFT_pseudo_finetune_final.pt \
  --dtm-fullft-weights ./weights/single_dTm_LocalTransformer_AntiSym_rank_FullFT_pseudo_finetune_final.pt \
  --joint-weights ./weights/joint_fullft_localtransformer_cross_pseudo_final.pt
```

The script writes predictions and metrics to:

```text
logs/evaluate_fullft_localtransformer_models_*/
```

Main metric files:

```text
metrics.csv
metrics_all_direction.csv
predictions_ddG_*.csv
predictions_dTm_*.csv
```

## Predict New Mutations

Prepare a CSV with either `wt_seq` and `mut_seq`:

```csv
name,wt_seq,mut_seq,pH,temp
example_1,ACDEFGHIK,ACDFFGHIK,7.0,25.0
```

or `sequence` and `mutation`:

```csv
name,sequence,mutation,pH,temp
example_1,ACDEFGHIK,E4F,7.0,25.0
example_2,ACDEFGHIK,A1V;K9R,7.0,25.0
```

Run:

```bash
python predict_mutations.py \
  --input-csv new_mutations.csv \
  --output-csv new_mutations_predictions.csv
```

Default checkpoints:

```text
weights/single_ddG_LocalTransformer_AntiSym_rank_FullFT_pseudo_finetune_final.pt
weights/single_dTm_LocalTransformer_AntiSym_rank_FullFT_pseudo_finetune_final.pt
weights/joint_fullft_localtransformer_cross_pseudo_final.pt
```

The output CSV includes:

```text
ddG_fullft
dTm_fullft
ddG_joint
dTm_joint
ddG_pred
dTm_pred
```

`ddG_pred` and `dTm_pred` are the mean of available single-task and joint predictions. To disable the joint model during prediction:

```bash
python predict_mutations.py \
  --input-csv new_mutations.csv \
  --joint-weights ''
```

## Citation
If you use this repository in your research, please cite:
```
@article{UniStable,
  title={UniStable: Unified prediction of protein stability changes from single and multiple mutations},
  author={Wang, Wenkang and Zhou, Yihang and Huang, Xiaoqiang and Yu, Wentao and Wu, Yifan and Yang, Qiurong and Xu, Fanding and Li, Min and Zhang, Yang},
  journal={},
  year={2026},
  doi={}
}
```