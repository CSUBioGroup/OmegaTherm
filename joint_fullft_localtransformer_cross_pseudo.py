import argparse
import json
import os
import types
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

from fullft_pseudo_finetune_common import (
    load_architecture,
    patch_fullft_contacts,
    setup_run_logging,
    strip_module_prefix_if_present,
)
from joint_student_ddg_dtm_cross_pseudo import (
    aggregate_selection_score,
    append_metrics,
    build_cross_pseudo_training_dataframe,
    build_grad_scaler,
    calc_regression_metrics,
    effective_loss_masks,
    get_autocast_context,
    load_eval_frames,
    metric_higher_is_better,
    resolve_dtm_to_ddg_scale,
    resolve_precision,
    save_eval_predictions,
    save_json,
    set_random_seed,
    validate_precision,
)


def make_task_train_without_pre_model(task_model):
    def train_without_pre_model(self, mode=True):
        nn.Module.train(self, mode)
        return self

    task_model.train = types.MethodType(train_without_pre_model, task_model)


class JointFullFTLocalTransformer(nn.Module):
    def __init__(self, ddg_namespace: Dict, dtm_namespace: Dict, fullft_contact_source: str):
        super().__init__()
        self.ddG_model = ddg_namespace['ESM_FTModel']()
        patch_fullft_contacts(self.ddG_model, fullft_contact_source)
        self.dTm_model = dtm_namespace['ESM_FTModel']()

        # dTm keeps its task-specific local transformer/head, while ESM2 is shared
        # through ddG_model.pre_model.
        self.dTm_model.pre_model = None
        make_task_train_without_pre_model(self.dTm_model)

    def get_esm_features(self, token_ids, token_mask, sequences=None):
        return self.ddG_model.get_esm_features(token_ids, token_mask, sequences)

    @staticmethod
    def score_task(task_model, hidden1, contact1, seq_lens1, hidden2, contact2, seq_lens2, pos, pH, Temp, seqs1, seqs2):
        score_forward = task_model.score_local_pair(
            hidden1,
            contact1,
            seq_lens1,
            hidden2,
            contact2,
            seq_lens2,
            pos,
            pH,
            Temp,
            seqs1=seqs1,
            seqs2=seqs2,
        )
        score_reverse = task_model.score_local_pair(
            hidden2,
            contact2,
            seq_lens2,
            hidden1,
            contact1,
            seq_lens1,
            pos,
            pH,
            Temp,
            seqs1=seqs2,
            seqs2=seqs1,
        )
        return (score_forward - score_reverse) / 2.0

    def forward(self, token_ids1, token_mask1, token_ids2, token_mask2, pos, pH, Temp, seqs1=None, seqs2=None):
        hidden1, contact1, seq_lens1 = self.get_esm_features(token_ids1, token_mask1, seqs1)
        hidden2, contact2, seq_lens2 = self.get_esm_features(token_ids2, token_mask2, seqs2)
        return {
            'ddG': self.score_task(
                self.ddG_model,
                hidden1,
                contact1,
                seq_lens1,
                hidden2,
                contact2,
                seq_lens2,
                pos,
                pH,
                Temp,
                seqs1,
                seqs2,
            ),
            'dTm': self.score_task(
                self.dTm_model,
                hidden1,
                contact1,
                seq_lens1,
                hidden2,
                contact2,
                seq_lens2,
                pos,
                pH,
                Temp,
                seqs1,
                seqs2,
            ),
        }


class JointFullFTDataset(TensorDataset):
    def __init__(self, df, tokenizer, max_length: int):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.token_cache = {}
        unique_sequences = []
        seen = set()
        for seq in list(self.df['wt_seq'].astype(str)) + list(self.df['mut_seq'].astype(str)):
            if seq not in seen:
                seen.add(seq)
                unique_sequences.append(seq)
        for sequence in unique_sequences:
            tokens = self.tokenizer.encode_plus(
                sequence,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors='pt',
            )
            self.token_cache[sequence] = (
                tokens['input_ids'].squeeze(0),
                tokens['attention_mask'].squeeze(0),
            )

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        wt_seq = str(row['wt_seq'])
        mut_seq = str(row['mut_seq'])
        wt_ids, wt_mask = self.token_cache[wt_seq]
        mut_ids, mut_mask = self.token_cache[mut_seq]
        pos = torch.from_numpy(np.array(np.where(np.array(list(wt_seq)) != np.array(list(mut_seq)))[0].tolist()))
        if len(pos) == 0:
            raise ValueError(f'Row {idx} has no sequence difference between wt_seq and mut_seq.')

        ph_value = row['pH'] if 'pH' in row and not np.isnan(float(row['pH'])) else 7.0
        temp_value = row['temp'] if 'temp' in row and not np.isnan(float(row['temp'])) else 25.0
        pH = torch.clamp(torch.tensor(float(ph_value)).float(), 0, 11)
        temp = torch.clamp(torch.tensor(float(temp_value)).float() / 10, 0, 12)
        return (
            wt_ids,
            wt_mask,
            mut_ids,
            mut_mask,
            pos,
            torch.FloatTensor([pH]),
            torch.FloatTensor([temp]),
            torch.FloatTensor([float(row['ddG_target'])]),
            torch.FloatTensor([float(row['dTm_target'])]),
            torch.FloatTensor([float(row['ddG_mask'])]),
            torch.FloatTensor([float(row['dTm_mask'])]),
            torch.FloatTensor([float(row['ddG_weight'])]),
            torch.FloatTensor([float(row['dTm_weight'])]),
            wt_seq,
            mut_seq,
        )

    def __len__(self) -> int:
        return len(self.df)


def collate_fn(batch):
    wt_input_ids = [item[0] for item in batch]
    wt_attention_mask = [item[1] for item in batch]
    mut_input_ids = [item[2] for item in batch]
    mut_attention_mask = [item[3] for item in batch]
    pos = torch.nn.utils.rnn.pad_sequence([item[4] for item in batch], batch_first=True, padding_value=-1)
    pH = torch.stack([item[5] for item in batch])
    Temp = torch.stack([item[6] for item in batch])
    ddG_target = torch.stack([item[7] for item in batch])
    dTm_target = torch.stack([item[8] for item in batch])
    ddG_mask = torch.stack([item[9] for item in batch])
    dTm_mask = torch.stack([item[10] for item in batch])
    ddG_weight = torch.stack([item[11] for item in batch])
    dTm_weight = torch.stack([item[12] for item in batch])
    wt_sequences = [item[13] for item in batch]
    mut_sequences = [item[14] for item in batch]

    wt_input_ids = torch.nn.utils.rnn.pad_sequence(wt_input_ids, batch_first=True, padding_value=1)
    wt_attention_mask = torch.nn.utils.rnn.pad_sequence(wt_attention_mask, batch_first=True, padding_value=0)
    mut_input_ids = torch.nn.utils.rnn.pad_sequence(mut_input_ids, batch_first=True, padding_value=1)
    mut_attention_mask = torch.nn.utils.rnn.pad_sequence(mut_attention_mask, batch_first=True, padding_value=0)
    return (
        wt_input_ids,
        wt_attention_mask,
        mut_input_ids,
        mut_attention_mask,
        pos,
        pH,
        Temp,
        ddG_target,
        dTm_target,
        ddG_mask,
        dTm_mask,
        ddG_weight,
        dTm_weight,
        wt_sequences,
        mut_sequences,
    )


def weighted_smooth_l1_or_zero(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    active_count = weight.gt(0).float().sum()
    if float(active_count.detach().cpu()) <= 0.0:
        return pred.sum() * 0.0
    loss = F.smooth_l1_loss(pred, target, reduction='none')
    return (loss * weight).sum() / torch.clamp(active_count, min=1e-8)


def task_loss(pred, target, mask, sample_weight) -> torch.Tensor:
    effective_weight = sample_weight * mask
    return weighted_smooth_l1_or_zero(pred, target, effective_weight)


def move_batch(batch, device: str):
    (
        input_ids1,
        input_mask1,
        input_ids2,
        input_mask2,
        pos,
        pH,
        Temp,
        ddG_target,
        dTm_target,
        ddG_mask,
        dTm_mask,
        ddG_weight,
        dTm_weight,
        wt_sequences,
        mut_sequences,
    ) = batch
    return (
        input_ids1.to(device),
        input_mask1.to(device),
        input_ids2.to(device),
        input_mask2.to(device),
        pos.to(device),
        pH.to(device),
        Temp.to(device),
        ddG_target.to(device),
        dTm_target.to(device),
        ddG_mask.to(device),
        dTm_mask.to(device),
        ddG_weight.to(device),
        dTm_weight.to(device),
        wt_sequences,
        mut_sequences,
    )


def compute_batch_outputs(model, batch, device: str, args):
    (
        input_ids1,
        input_mask1,
        input_ids2,
        input_mask2,
        pos,
        pH,
        Temp,
        ddG_target,
        dTm_target,
        ddG_mask,
        dTm_mask,
        ddG_weight,
        dTm_weight,
        wt_sequences,
        mut_sequences,
    ) = move_batch(batch, device)

    with get_autocast_context(device, args.precision):
        dir_outputs = model(
            input_ids1,
            input_mask1,
            input_ids2,
            input_mask2,
            pos=pos,
            pH=pH,
            Temp=Temp,
            seqs1=wt_sequences,
            seqs2=mut_sequences,
        )
        ddG_loss = task_loss(
            dir_outputs['ddG'],
            ddG_target,
            ddG_mask,
            ddG_weight,
        )
        dTm_loss = task_loss(
            dir_outputs['dTm'],
            dTm_target,
            dTm_mask,
            dTm_weight,
        )
        total_loss = args.lambda_ddg * ddG_loss + args.lambda_dtm * dTm_loss

    return {
        'loss': total_loss,
        'ddG_supervised_loss': ddG_loss.detach(),
        'dTm_supervised_loss': dTm_loss.detach(),
        'ddG_dir_logits': dir_outputs['ddG'].detach(),
        'dTm_dir_logits': dir_outputs['dTm'].detach(),
        'ddG_target': ddG_target.detach(),
        'dTm_target': dTm_target.detach(),
        'ddG_mask': ddG_mask.detach(),
        'dTm_mask': dTm_mask.detach(),
    }


def unique_trainable_parameters(model):
    seen = set()
    params = []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        param_id = id(param)
        if param_id in seen:
            continue
        seen.add(param_id)
        params.append(param)
    return params


def configure_trainable_scope(model, scope: str) -> None:
    if scope == 'full':
        for param in model.parameters():
            param.requires_grad = True
        return
    if scope == 'heads':
        for param in model.parameters():
            param.requires_grad = False
        for task_model in [model.ddG_model, model.dTm_model]:
            for module in [task_model.local_encoder, task_model.trans_env, task_model.scorer]:
                for param in module.parameters():
                    param.requires_grad = True
        return
    raise ValueError(f'Unsupported trainable scope: {scope}')


def train_epoch(model, training_loader, optimizer, device: str, epoch: int, args, scaler):
    print(f'Train Epoch {epoch}')
    model.train()
    totals = {
        'loss': 0.0,
        'ddG_supervised_loss': 0.0,
        'dTm_supervised_loss': 0.0,
    }
    nb_tr_steps = 0
    for batch in tqdm(training_loader, total=len(training_loader), leave=False):
        optimizer.zero_grad(set_to_none=True)
        outputs = compute_batch_outputs(model, batch, device, args)
        if scaler is not None and scaler.is_enabled():
            scaler.scale(outputs['loss']).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs['loss'].backward()
            torch.nn.utils.clip_grad_norm_(unique_trainable_parameters(model), max_norm=args.max_grad_norm)
            optimizer.step()
        for key in totals:
            totals[key] += outputs[key].item()
        nb_tr_steps += 1
    for key in totals:
        totals[key] = totals[key] / max(nb_tr_steps, 1)
    print(f"Training total loss: {totals['loss']}")
    print(f"Training ddG supervised: {totals['ddG_supervised_loss']}")
    print(f"Training dTm supervised: {totals['dTm_supervised_loss']}")
    return totals


def extend_masked(targets: List[float], predictions: List[float], target_tensor: torch.Tensor, pred_tensor: torch.Tensor, mask_tensor: torch.Tensor) -> None:
    mask = mask_tensor.detach().cpu().view(-1).numpy().astype(bool)
    if not np.any(mask):
        return
    targets.extend(target_tensor.detach().cpu().view(-1).numpy()[mask].astype(float).tolist())
    predictions.extend(pred_tensor.detach().cpu().view(-1).numpy()[mask].astype(float).tolist())


def valid(model, testing_loader, device: str, args):
    model.eval()
    totals = {
        'loss': 0.0,
        'ddG_supervised_loss': 0.0,
        'dTm_supervised_loss': 0.0,
    }
    nb_eval_steps = 0
    predictions = {
        'ddG': {'dir_labels': [], 'dir_predictions': []},
        'dTm': {'dir_labels': [], 'dir_predictions': []},
    }

    with torch.no_grad():
        for batch in tqdm(testing_loader, total=len(testing_loader), leave=False):
            outputs = compute_batch_outputs(model, batch, device, args)
            for key in totals:
                totals[key] += outputs[key].item()
            nb_eval_steps += 1
            extend_masked(
                predictions['ddG']['dir_labels'],
                predictions['ddG']['dir_predictions'],
                outputs['ddG_target'],
                outputs['ddG_dir_logits'],
                outputs['ddG_mask'],
            )
            extend_masked(
                predictions['dTm']['dir_labels'],
                predictions['dTm']['dir_predictions'],
                outputs['dTm_target'],
                outputs['dTm_dir_logits'],
                outputs['dTm_mask'],
            )
    for task_predictions in predictions.values():
        task_predictions['rev_labels'] = [-label for label in task_predictions['dir_labels']]
        task_predictions['rev_predictions'] = [-prediction for prediction in task_predictions['dir_predictions']]
    for key in totals:
        totals[key] = totals[key] / max(nb_eval_steps, 1)
    return totals, predictions


def metrics_for_task(task_predictions: Dict[str, List[float]]) -> Dict[str, Dict[str, float]]:
    dir_metrics = calc_regression_metrics(task_predictions['dir_labels'], task_predictions['dir_predictions'])
    rev_metrics = calc_regression_metrics(task_predictions['rev_labels'], task_predictions['rev_predictions'])
    all_metrics = calc_regression_metrics(
        task_predictions['dir_labels'] + task_predictions['rev_labels'],
        task_predictions['dir_predictions'] + task_predictions['rev_predictions'],
    )
    return {'dir': dir_metrics, 'rev': rev_metrics, 'all': all_metrics}


def build_loader(df, tokenizer, max_length: int, batch_size: int, num_workers: int, shuffle: bool):
    dataset = JointFullFTDataset(df, tokenizer, max_length=max_length)
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, collate_fn=collate_fn, shuffle=shuffle)


def load_task_checkpoint(task_model, checkpoint_path: str, task_name: str) -> None:
    if not checkpoint_path:
        return
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint))
    state_dict = strip_module_prefix_if_present(state_dict)
    task_state = {key: value for key, value in state_dict.items() if not key.startswith('pre_model.')}
    missing_keys, unexpected_keys = task_model.load_state_dict(task_state, strict=False)
    print(f'Loaded {task_name} task checkpoint (without pre_model): {checkpoint_path}')
    print(f'{task_name} missing keys: {len(missing_keys)}, unexpected keys: {len(unexpected_keys)}')
    if missing_keys:
        print(f'{task_name} missing key examples: {missing_keys[:10]}')
    if unexpected_keys:
        print(f'{task_name} unexpected key examples: {unexpected_keys[:10]}')


def count_trainable_parameters(model) -> int:
    seen = set()
    count = 0
    for param in model.parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        count += param.numel()
    return int(count)


def parse_args():
    parser = argparse.ArgumentParser(description='Train a joint ddG+dTm FullFT LocalTransformer with shared ESM2 and task-specific heads.')
    parser.add_argument('--model-name-or-path', default='./weights/esm2_t33_650M_UR50D/', help='ESM2 pretrained model path')
    parser.add_argument('--ddg-arch-script', default='ddG_LocalTransformer_AntiSym_rank_FullFT.py')
    parser.add_argument('--dtm-arch-script', default='dTm_LocalTransformer_AntiSym_rank_FullFT.py')
    parser.add_argument('--ddg-init-checkpoint', default='./weights/single_ddG_LocalTransformer_AntiSym_rank_final.pt', help='Optional ddG rank checkpoint for ddG task initialization; pre_model weights are skipped')
    parser.add_argument('--dtm-init-checkpoint', default='./weights/single_dTm_LocalTransformer_AntiSym_rank_final.pt', help='Optional dTm rank checkpoint for dTm task initialization; pre_model weights are skipped')
    parser.add_argument('--ddg-train-csv', default='./dataset/multi_muts/processed/mmseqs25_split_ddG_single_guard/ddG_train_single_plus_multi_mmseqs25_dTm_pseudo.csv')
    parser.add_argument('--dtm-train-csv', default='./dataset/multi_muts/processed/mmseqs25_split_dTm_single_guard/dTm_train_single_plus_multi_mmseqs25_ddG_pseudo.csv')
    parser.add_argument('--ddg-eval-csv', nargs='+', default=['./dataset/Test_S461/S461.csv', './dataset/multi_muts/processed/mmseqs25_split_ddG_single_guard/multi_ddG_mmseqs25_test.csv'])
    parser.add_argument('--dtm-eval-csv', nargs='+', default=['./dataset/Test_S571/S571.csv', './dataset/multi_muts/processed/mmseqs25_split_dTm_single_guard/multi_dTm_mmseqs25_test.csv'])
    parser.add_argument('--ddg-true-col', default='ddG')
    parser.add_argument('--dtm-true-col', default='dTm')
    parser.add_argument('--ddg-train-dtm-pseudo-col', default='en_dTm')
    parser.add_argument('--dtm-train-ddg-pseudo-col', default='en_ddG')
    parser.add_argument('--max-length', type=int, default=1022)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--eval-batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--lr', type=float, default=5e-6)
    parser.add_argument('--weight-decay', type=float, default=0.0)
    parser.add_argument('--max-grad-norm', type=float, default=0.1)
    parser.add_argument('--trainable-scope', choices=['full', 'heads'], default='full')
    parser.add_argument('--lambda-ddg', type=float, default=1.0)
    parser.add_argument('--lambda-dtm', type=float, default=1.0)
    parser.add_argument('--true-ddg-weight', type=float, default=1.0)
    parser.add_argument('--true-dtm-weight', type=float, default=1.0)
    parser.add_argument('--ddg-single-weight', type=float, default=1.0)
    parser.add_argument('--ddg-multi-weight', type=float, default=1.0)
    parser.add_argument('--dtm-single-weight', type=float, default=1.0)
    parser.add_argument('--dtm-multi-weight', type=float, default=1.0)
    parser.add_argument('--pseudo-label-weight', type=float, default=1.0)
    parser.add_argument('--pseudo-ddg-weight', type=float, default=1.0)
    parser.add_argument('--pseudo-dtm-weight', type=float, default=1.0)
    parser.add_argument('--ddg-train-pseudo-dtm-weight', type=float, default=1.0)
    parser.add_argument('--dtm-train-pseudo-ddg-weight', type=float, default=1.0)
    parser.add_argument('--pseudo-ddg-single-weight', type=float, default=1.0)
    parser.add_argument('--pseudo-ddg-multi-weight', type=float, default=1.0)
    parser.add_argument('--pseudo-dtm-single-weight', type=float, default=1.0)
    parser.add_argument('--pseudo-dtm-multi-weight', type=float, default=1.0)
    parser.add_argument('--ddg-label-std', type=float, default=2.15, help='Used only for pseudo consistency scale when dtm-to-ddg-scale <= 0')
    parser.add_argument('--dtm-label-std', type=float, default=8.31, help='Used only for pseudo consistency scale when dtm-to-ddg-scale <= 0')
    parser.add_argument('--dtm-to-ddg-scale', type=float, default=0.0)
    parser.add_argument('--pseudo-consistency-abs-tol', type=float, default=0.5)
    parser.add_argument('--pseudo-consistency-rel-tol', type=float, default=0.25)
    parser.add_argument('--ddg-true-abs-filter', type=float, default=0.0)
    parser.add_argument('--dtm-true-abs-filter', type=float, default=0.0)
    parser.add_argument('--precision', choices=['auto', 'fp32', 'fp16', 'bf16'], default='fp32')
    parser.add_argument('--gradient-checkpointing', action='store_true')
    parser.add_argument('--fullft-contact-source', choices=['auto', 'cache', 'live'], default='auto')
    parser.add_argument('--select-metric', default='mean_all_scc', choices=['valid_loss', 'ddG_all_rmse', 'ddG_all_mae', 'ddG_all_pcc', 'ddG_all_scc', 'dTm_all_rmse', 'dTm_all_mae', 'dTm_all_pcc', 'dTm_all_scc', 'mean_all_rmse', 'mean_all_mae', 'mean_all_pcc', 'mean_all_scc'])
    parser.add_argument('--keep-topk', type=int, default=3)
    parser.add_argument('--checkpoint-dir', default='./weights')
    parser.add_argument('--output-prefix', default='joint_fullft_localtransformer_cross_pseudo')
    parser.add_argument('--seed', type=int, default=77)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()


def validate_args(args) -> None:
    if args.epochs <= 0:
        raise ValueError('--epochs must be positive.')
    if args.lr <= 0:
        raise ValueError('--lr must be positive.')
    if args.ddg_label_std <= 0 or args.dtm_label_std <= 0:
        raise ValueError('--ddg-label-std and --dtm-label-std must both be positive.')
    if args.pseudo_consistency_abs_tol < 0 or args.pseudo_consistency_rel_tol < 0:
        raise ValueError('--pseudo-consistency-abs-tol and --pseudo-consistency-rel-tol must be non-negative.')
    nonnegative = {
        'true_ddg_weight': args.true_ddg_weight,
        'true_dtm_weight': args.true_dtm_weight,
        'ddg_single_weight': args.ddg_single_weight,
        'ddg_multi_weight': args.ddg_multi_weight,
        'dtm_single_weight': args.dtm_single_weight,
        'dtm_multi_weight': args.dtm_multi_weight,
        'pseudo_label_weight': args.pseudo_label_weight,
        'pseudo_ddg_weight': args.pseudo_ddg_weight,
        'pseudo_dtm_weight': args.pseudo_dtm_weight,
        'ddg_train_pseudo_dtm_weight': args.ddg_train_pseudo_dtm_weight,
        'dtm_train_pseudo_ddg_weight': args.dtm_train_pseudo_ddg_weight,
        'pseudo_ddg_single_weight': args.pseudo_ddg_single_weight,
        'pseudo_ddg_multi_weight': args.pseudo_ddg_multi_weight,
        'pseudo_dtm_single_weight': args.pseudo_dtm_single_weight,
        'pseudo_dtm_multi_weight': args.pseudo_dtm_multi_weight,
    }
    negative = {key: value for key, value in nonnegative.items() if value < 0}
    if negative:
        raise ValueError(f'Loss/sample weights must be non-negative: {negative}')


def build_optimizer_and_scheduler(model, args):
    params = unique_trainable_parameters(model)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
    return optimizer, scheduler


def main():
    args = parse_args()
    validate_args(args)
    args.precision = resolve_precision(args.device, args.precision)
    validate_precision(args.device, args.precision)
    set_random_seed(args.seed)
    resolved_dtm_to_ddg_scale = resolve_dtm_to_ddg_scale(args)

    run_name, run_dir, console_log_path = setup_run_logging('joint_fullft_localtransformer_cross_pseudo')
    print(f'Run directory: {run_dir}')
    print(f'Console log: {console_log_path}')
    print('Model: shared ESM2, task-specific FullFT LocalTransformer heads for ddG and dTm')
    print('Loss: direct-label smooth_l1_loss; no ddG/dTm label std scaling in model outputs')
    print(f'Pseudo consistency: dTm * {resolved_dtm_to_ddg_scale:.6f} ~= ddG, abs_tol={args.pseudo_consistency_abs_tol}, rel_tol={args.pseudo_consistency_rel_tol}')
    print(f'Precision mode: {args.precision}')

    train_df, train_frame_info = build_cross_pseudo_training_dataframe(args)
    ddg_effective, dtm_effective, effective_keep = effective_loss_masks(train_df, args)
    before_effective_filter = len(train_df)
    train_df = train_df[effective_keep].reset_index(drop=True)
    if len(train_df) == 0:
        raise ValueError('No training samples remain after effective-loss filtering.')
    train_frame_info.append({
        'source': 'effective_loss_filter',
        'samples_before_effective_filter': before_effective_filter,
        'samples_after_effective_filter': len(train_df),
        'removed_no_effective_loss_samples': before_effective_filter - len(train_df),
    })

    print('Training frame summary:')
    for info in train_frame_info:
        print(f'  {json.dumps(info, ensure_ascii=False)}')
    print(f'Total training samples: {len(train_df)}')
    print(f'Training sources: {train_df["source"].value_counts().to_dict()}')
    print(f'ddG labeled samples: {int(train_df["ddG_mask"].sum())}')
    print(f'dTm labeled samples: {int(train_df["dTm_mask"].sum())}')
    print(f'Samples with both labels: {int(((train_df["ddG_mask"] > 0) & (train_df["dTm_mask"] > 0)).sum())}')
    print(
        'Loss weights: true/pseudo task/source weights and single/multi multipliers '
        'are materialized as per-row ddG_weight and dTm_weight before training.'
    )
    print(
        f'Effective pseudo dTm base weight [ddG train -> dTm loss]: '
        f'{args.pseudo_label_weight * args.pseudo_dtm_weight * args.ddg_train_pseudo_dtm_weight}'
    )
    print(
        f'Effective pseudo ddG base weight [dTm train -> ddG loss]: '
        f'{args.pseudo_label_weight * args.pseudo_ddg_weight * args.dtm_train_pseudo_ddg_weight}'
    )
    print(f'ddG weight sum: {float(train_df["ddG_weight"].sum()):.6f}')
    print(f'dTm weight sum: {float(train_df["dTm_weight"].sum()):.6f}')

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    esm_model = AutoModel.from_pretrained(args.model_name_or_path)
    if args.gradient_checkpointing:
        try:
            esm_model.gradient_checkpointing_enable()
        except AttributeError:
            pass
        if hasattr(esm_model, 'config') and hasattr(esm_model.config, 'use_cache'):
            esm_model.config.use_cache = False
    esm_model.to(args.device)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    ddg_namespace = load_architecture(os.path.join(script_dir, args.ddg_arch_script), esm_model, tokenizer, args.model_name_or_path)
    dtm_namespace = load_architecture(os.path.join(script_dir, args.dtm_arch_script), esm_model, tokenizer, args.model_name_or_path)
    model = JointFullFTLocalTransformer(ddg_namespace, dtm_namespace, args.fullft_contact_source)
    load_task_checkpoint(model.ddG_model, args.ddg_init_checkpoint, 'ddG')
    load_task_checkpoint(model.dTm_model, args.dtm_init_checkpoint, 'dTm')
    configure_trainable_scope(model, args.trainable_scope)
    model.to(args.device)
    print(f'Trainable parameters: {count_trainable_parameters(model):,}')

    training_loader = build_loader(train_df, tokenizer, args.max_length, args.batch_size, args.num_workers, shuffle=True)

    optimizer, scheduler = build_optimizer_and_scheduler(model, args)
    scaler = build_grad_scaler(args.device, args.precision)
    config_path = os.path.join(run_dir, 'config.json')
    metrics_path = os.path.join(run_dir, 'metrics.csv')
    save_json(config_path, {
        'run_name': run_name,
        'console_log_path': console_log_path,
        'script': 'joint_fullft_localtransformer_cross_pseudo.py',
        'model_policy': 'Shared ESM2 feature extractor from ddG FullFT module; task-specific FullFT local transformer/environment/scorer heads for ddG and dTm.',
        'loss_policy': 'Direct-label smooth_l1_loss for ddG and dTm using one forward pass per batch; reverse predictions are generated as -dir because the task heads are anti-symmetric by construction.',
        'model_name_or_path': args.model_name_or_path,
        'ddg_arch_script': args.ddg_arch_script,
        'dtm_arch_script': args.dtm_arch_script,
        'ddg_init_checkpoint': args.ddg_init_checkpoint,
        'dtm_init_checkpoint': args.dtm_init_checkpoint,
        'train_data_policy': 'cross pseudo row-level union copied from joint_student_ddg_dtm_cross_pseudo.py',
        'train_frame_info': train_frame_info,
        'ddg_train_csv': args.ddg_train_csv,
        'dtm_train_csv': args.dtm_train_csv,
        'ddg_true_col': args.ddg_true_col,
        'dtm_true_col': args.dtm_true_col,
        'ddg_train_dtm_pseudo_col': args.ddg_train_dtm_pseudo_col,
        'dtm_train_ddg_pseudo_col': args.dtm_train_ddg_pseudo_col,
        'epochs': args.epochs,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'max_grad_norm': args.max_grad_norm,
        'trainable_scope': args.trainable_scope,
        'lambda_ddg': args.lambda_ddg,
        'lambda_dtm': args.lambda_dtm,
        'true_ddg_weight': args.true_ddg_weight,
        'true_dtm_weight': args.true_dtm_weight,
        'ddg_single_weight': args.ddg_single_weight,
        'ddg_multi_weight': args.ddg_multi_weight,
        'dtm_single_weight': args.dtm_single_weight,
        'dtm_multi_weight': args.dtm_multi_weight,
        'pseudo_label_weight': args.pseudo_label_weight,
        'pseudo_ddg_weight': args.pseudo_ddg_weight,
        'pseudo_dtm_weight': args.pseudo_dtm_weight,
        'ddg_train_pseudo_dtm_weight': args.ddg_train_pseudo_dtm_weight,
        'dtm_train_pseudo_ddg_weight': args.dtm_train_pseudo_ddg_weight,
        'pseudo_ddg_single_weight': args.pseudo_ddg_single_weight,
        'pseudo_ddg_multi_weight': args.pseudo_ddg_multi_weight,
        'pseudo_dtm_single_weight': args.pseudo_dtm_single_weight,
        'pseudo_dtm_multi_weight': args.pseudo_dtm_multi_weight,
        'loss_weight_policy': (
            'Per-row ddG_weight/dTm_weight are copied from joint_student_ddg_dtm_cross_pseudo.py: '
            'true labels use true task weight times single/multi multiplier; trusted pseudo labels use '
            'pseudo_label_weight times pseudo task weight times source-specific pseudo weight times single/multi multiplier. '
            'Global lambda_ddg/lambda_dtm are applied after task losses.'
        ),
        'ddg_label_std_for_pseudo_filter_only': args.ddg_label_std,
        'dtm_label_std_for_pseudo_filter_only': args.dtm_label_std,
        'dtm_to_ddg_scale': resolved_dtm_to_ddg_scale,
        'pseudo_consistency_abs_tol': args.pseudo_consistency_abs_tol,
        'pseudo_consistency_rel_tol': args.pseudo_consistency_rel_tol,
        'precision': args.precision,
        'gradient_checkpointing': args.gradient_checkpointing,
        'fullft_contact_source': args.fullft_contact_source,
        'train_only': True,
        'seed': args.seed,
        'device': args.device,
        'train_size': len(train_df),
        'trainable_parameters': count_trainable_parameters(model),
    })

    for ep in range(args.epochs):
        train_totals = train_epoch(model, training_loader, optimizer, args.device, ep, args, scaler)
        scheduler.step()
        append_metrics(metrics_path, {
            'epoch': ep,
            'train_loss': train_totals['loss'],
            'train_ddG_supervised_loss': train_totals['ddG_supervised_loss'],
            'train_dTm_supervised_loss': train_totals['dTm_supervised_loss'],
            'learning_rate': float(optimizer.param_groups[0]['lr']),
        })

    final_checkpoint = os.path.join(args.checkpoint_dir, f'{args.output_prefix}_final.pt')
    os.makedirs(os.path.dirname(final_checkpoint), exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': args.epochs - 1,
        'config_path': config_path,
    }, final_checkpoint)
    print(f'Saved final checkpoint: {final_checkpoint}')


if __name__ == '__main__':
    main()
