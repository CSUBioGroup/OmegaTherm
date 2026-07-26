import argparse
from contextlib import nullcontext
import datetime
import json
import os
import random
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

from fullft_pseudo_finetune_common import (
    load_architecture,
    patch_fullft_contacts,
    setup_run_logging,
    strip_module_prefix_if_present,
)
from joint_fullft_localtransformer_cross_pseudo import JointFullFTLocalTransformer
from joint_student_ddg_dtm_cross_pseudo import calc_regression_metrics, save_json


TASK_DEFAULTS = {
    'ddG': {
        'label_col': 'ddG',
        'architecture_script': 'ddG_LocalTransformer_AntiSym_rank_FullFT.py',
        'eval_csv': [
            './dataset/Test_S461/S461.csv',
            './dataset/multi_muts/processed/mmseqs25_split_ddG_single_guard/multi_ddG_mmseqs25_test.csv',
            './dataset/DMS_test/protein_stability_DMS.csv',
            # './gfp_test/gfp_ddG_small.csv',
        ],
    },
    'dTm': {
        'label_col': 'dTm',
        'architecture_script': 'dTm_LocalTransformer_AntiSym_rank_FullFT.py',
        'eval_csv': [
            './dataset/Test_S571/S571.csv',
            './dataset/multi_muts/processed/mmseqs25_split_dTm_single_guard/multi_dTm_mmseqs25_test.csv',
            './dataset/DMS_test/protein_stability_DMS.csv',
            # './gfp_test/gfp_dTm.csv',
        ],
    },
}


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def make_dataset_name(csv_path: str) -> str:
    stem = os.path.splitext(os.path.basename(csv_path))[0]
    return stem.replace(' ', '_') or 'dataset'


def require_columns(df: pd.DataFrame, csv_path: str, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f'{csv_path} is missing required columns: {missing}')


def prepare_eval_frame(csv_path: str, label_col: str, default_temp: float) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    require_columns(df, csv_path, ['wt_seq', 'mut_seq', 'pH', label_col])
    if 'temp' not in df.columns:
        df['temp'] = default_temp
    df['pH'] = pd.to_numeric(df['pH'], errors='coerce').fillna(7.0)
    df['temp'] = pd.to_numeric(df['temp'], errors='coerce').fillna(default_temp)
    df[label_col] = pd.to_numeric(df[label_col], errors='coerce')
    return df.dropna(subset=['wt_seq', 'mut_seq', label_col]).reset_index(drop=True)


class FullFTEvalDataset(TensorDataset):
    def __init__(self, df: pd.DataFrame, tokenizer, label_col: str, max_length: int):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.label_col = label_col
        self.max_length = max_length
        self.token_cache = {}
        unique_sequences = pd.concat([self.df['wt_seq'].astype(str), self.df['mut_seq'].astype(str)]).unique()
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
        pH = float(torch.clamp(torch.tensor(float(row['pH'])).float(), 0, 11).item())
        temp = float(torch.clamp(torch.tensor(float(row['temp'])).float() / 10, 0, 12).item())
        label = float(row[self.label_col])
        return (
            int(idx),
            wt_ids,
            wt_mask,
            mut_ids,
            mut_mask,
            pos,
            torch.FloatTensor([pH]),
            torch.FloatTensor([temp]),
            torch.FloatTensor([label]),
            wt_seq,
            mut_seq,
        )

    def __len__(self) -> int:
        return len(self.df)


def collate_eval(batch):
    row_indices = torch.tensor([item[0] for item in batch], dtype=torch.long)
    wt_input_ids = [item[1] for item in batch]
    wt_attention_mask = [item[2] for item in batch]
    mut_input_ids = [item[3] for item in batch]
    mut_attention_mask = [item[4] for item in batch]
    pos = torch.nn.utils.rnn.pad_sequence([item[5] for item in batch], batch_first=True, padding_value=-1)
    pH = torch.stack([item[6] for item in batch])
    temp = torch.stack([item[7] for item in batch])
    labels = torch.stack([item[8] for item in batch])
    wt_sequences = [item[9] for item in batch]
    mut_sequences = [item[10] for item in batch]

    wt_input_ids = torch.nn.utils.rnn.pad_sequence(wt_input_ids, batch_first=True, padding_value=1)
    wt_attention_mask = torch.nn.utils.rnn.pad_sequence(wt_attention_mask, batch_first=True, padding_value=0)
    mut_input_ids = torch.nn.utils.rnn.pad_sequence(mut_input_ids, batch_first=True, padding_value=1)
    mut_attention_mask = torch.nn.utils.rnn.pad_sequence(mut_attention_mask, batch_first=True, padding_value=0)
    return (
        row_indices,
        wt_input_ids,
        wt_attention_mask,
        mut_input_ids,
        mut_attention_mask,
        pos,
        pH,
        temp,
        labels,
        wt_sequences,
        mut_sequences,
    )


def make_loader(df: pd.DataFrame, tokenizer, label_col: str, max_length: int, batch_size: int, num_workers: int):
    dataset = FullFTEvalDataset(df, tokenizer, label_col, max_length)
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, collate_fn=collate_eval, shuffle=False)


def resolve_precision(device: str, precision: str) -> str:
    if precision != 'auto':
        return precision
    if str(device).startswith('cuda'):
        if hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported():
            return 'bf16'
        return 'fp16'
    return 'fp32'


def get_autocast_context(device: str, precision: str):
    if not str(device).startswith('cuda'):
        return nullcontext()
    if precision == 'fp16':
        return torch.autocast(device_type='cuda', dtype=torch.float16)
    if precision == 'bf16':
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    return nullcontext()


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ('model_state_dict', 'state_dict'):
            if key in checkpoint:
                return checkpoint[key]
    return checkpoint


def load_checkpoint_state(model: nn.Module, checkpoint_path: str, strict: bool, device: str) -> None:
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = strip_module_prefix_if_present(extract_state_dict(checkpoint))
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=strict)
    if missing_keys or unexpected_keys:
        print(f'Loaded {checkpoint_path} with missing_keys={len(missing_keys)}, unexpected_keys={len(unexpected_keys)}')
        if missing_keys:
            print(f'  missing examples: {missing_keys[:10]}')
        if unexpected_keys:
            print(f'  unexpected examples: {unexpected_keys[:10]}')
    model.to(device)
    model.eval()


def build_single_fullft_model(task: str, tokenizer, args):
    esm_model = AutoModel.from_pretrained(args.model_name_or_path)
    esm_model.to(args.device)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    arch_script = args.ddg_arch_script if task == 'ddG' else args.dtm_arch_script
    arch_path = os.path.join(script_dir, arch_script)
    namespace = load_architecture(arch_path, esm_model, tokenizer, args.model_name_or_path)
    model = namespace['ESM_FTModel']()
    patch_fullft_contacts(model, args.fullft_contact_source)
    return model


def build_joint_model(tokenizer, args):
    esm_model = AutoModel.from_pretrained(args.model_name_or_path)
    esm_model.to(args.device)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ddg_namespace = load_architecture(os.path.join(script_dir, args.ddg_arch_script), esm_model, tokenizer, args.model_name_or_path)
    dtm_namespace = load_architecture(os.path.join(script_dir, args.dtm_arch_script), esm_model, tokenizer, args.model_name_or_path)
    return JointFullFTLocalTransformer(ddg_namespace, dtm_namespace, args.fullft_contact_source)


def move_eval_batch(batch, device: str):
    (
        row_indices,
        input_ids1,
        input_mask1,
        input_ids2,
        input_mask2,
        pos,
        pH,
        temp,
        labels,
        wt_sequences,
        mut_sequences,
    ) = batch
    return (
        row_indices,
        input_ids1.to(device),
        input_mask1.to(device),
        input_ids2.to(device),
        input_mask2.to(device),
        pos.to(device),
        pH.to(device),
        temp.to(device),
        labels.to(device),
        wt_sequences,
        mut_sequences,
    )


def predict_single_fullft_model(model, loader: DataLoader, device: str, precision: str) -> pd.DataFrame:
    rows = []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, total=len(loader), leave=False, desc='predict single'):
            row_indices, input_ids1, input_mask1, input_ids2, input_mask2, pos, pH, temp, labels, wt_sequences, mut_sequences = move_eval_batch(batch, device)
            with get_autocast_context(device, precision):
                dir_logits = model(
                    input_ids1,
                    input_mask1,
                    input_ids2,
                    input_mask2,
                    pos=pos,
                    pH=pH,
                    Temp=temp,
                    seqs1=wt_sequences,
                    seqs2=mut_sequences,
                )
                rev_logits = model(
                    input_ids2,
                    input_mask2,
                    input_ids1,
                    input_mask1,
                    pos=pos,
                    pH=pH,
                    Temp=temp,
                    seqs1=mut_sequences,
                    seqs2=wt_sequences,
                )
            rows.extend(prediction_rows(row_indices, labels, dir_logits, rev_logits))
    return pd.DataFrame(rows).sort_values('row_index').reset_index(drop=True)


def predict_joint_model(model, loader: DataLoader, task: str, device: str, precision: str) -> pd.DataFrame:
    rows = []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, total=len(loader), leave=False, desc=f'predict joint {task}'):
            row_indices, input_ids1, input_mask1, input_ids2, input_mask2, pos, pH, temp, labels, wt_sequences, mut_sequences = move_eval_batch(batch, device)
            with get_autocast_context(device, precision):
                dir_outputs = model(
                    input_ids1,
                    input_mask1,
                    input_ids2,
                    input_mask2,
                    pos=pos,
                    pH=pH,
                    Temp=temp,
                    seqs1=wt_sequences,
                    seqs2=mut_sequences,
                )
                rev_outputs = model(
                    input_ids2,
                    input_mask2,
                    input_ids1,
                    input_mask1,
                    pos=pos,
                    pH=pH,
                    Temp=temp,
                    seqs1=mut_sequences,
                    seqs2=wt_sequences,
                )
            rows.extend(prediction_rows(row_indices, labels, dir_outputs[task], rev_outputs[task]))
    return pd.DataFrame(rows).sort_values('row_index').reset_index(drop=True)


def prediction_rows(row_indices, labels, dir_logits, rev_logits) -> List[Dict]:
    rows = []
    for row_idx, label, dir_pred, rev_pred in zip(
        row_indices.cpu().numpy(),
        labels.detach().cpu().view(-1).numpy(),
        dir_logits.detach().cpu().view(-1).numpy(),
        rev_logits.detach().cpu().view(-1).numpy(),
    ):
        rows.append({
            'row_index': int(row_idx),
            'label': float(label),
            'dir_pred': float(dir_pred),
            'rev_pred': float(rev_pred),
        })
    return rows


def metric_rows_for_predictions(
    metrics_rows: List[Dict],
    task: str,
    dataset_name: str,
    dataset_path: str,
    method: str,
    checkpoint_path: str,
    labels: np.ndarray,
    dir_predictions: np.ndarray,
    rev_predictions: np.ndarray,
) -> None:
    metric_inputs = {
        'dir': (labels, dir_predictions),
        'rev': (-labels, rev_predictions),
        'all': (
            np.concatenate([labels, -labels]),
            np.concatenate([dir_predictions, rev_predictions]),
        ),
    }
    for direction, (direction_labels, predictions) in metric_inputs.items():
        metrics_rows.append({
            'task': task,
            'dataset': dataset_name,
            'dataset_path': dataset_path,
            'method': method,
            'checkpoint_path': checkpoint_path,
            'direction': direction,
            **calc_regression_metrics(direction_labels, predictions),
        })


def evaluate_series(
    series_name: str,
    checkpoint_paths: List[str],
    model_builder,
    predict_fn,
    args,
) -> Dict:
    dir_predictions = []
    rev_predictions = []
    labels = None
    used_paths = []
    for ckpt_idx, checkpoint_path in enumerate(checkpoint_paths):
        if not checkpoint_path:
            continue
        if not os.path.exists(checkpoint_path):
            if args.allow_missing_checkpoints:
                print(f'[{series_name}] skipping missing checkpoint: {checkpoint_path}')
                continue
            raise FileNotFoundError(checkpoint_path)

        print(f'[{series_name}] loading checkpoint {ckpt_idx}: {checkpoint_path}')
        model = model_builder()
        load_checkpoint_state(model, checkpoint_path, strict=not args.non_strict_load, device=args.device)
        pred_df = predict_fn(model)
        if labels is None:
            labels = pred_df['label'].to_numpy(dtype=float)
        dir_predictions.append(pred_df['dir_pred'].to_numpy(dtype=float))
        rev_predictions.append(pred_df['rev_pred'].to_numpy(dtype=float))
        used_paths.append(checkpoint_path)
        del model
        if str(args.device).startswith('cuda'):
            torch.cuda.empty_cache()

    if not dir_predictions:
        return {}
    dir_stack = np.vstack(dir_predictions).T
    rev_stack = np.vstack(rev_predictions).T
    return {
        'labels': labels,
        'dir_stack': dir_stack,
        'rev_stack': rev_stack,
        'dir_mean': np.nanmean(dir_stack, axis=1),
        'rev_mean': np.nanmean(rev_stack, axis=1),
        'used_paths': used_paths,
    }


def add_series_to_outputs(
    output_df: pd.DataFrame,
    metrics_rows: List[Dict],
    task: str,
    dataset_name: str,
    dataset_path: str,
    series_name: str,
    result: Dict,
) -> None:
    labels = result['labels']
    for ckpt_idx, checkpoint_path in enumerate(result['used_paths']):
        method = f'{series_name}_ckpt{ckpt_idx}'
        output_df[f'{method}_dir'] = result['dir_stack'][:, ckpt_idx]
        output_df[f'{method}_rev'] = result['rev_stack'][:, ckpt_idx]
        metric_rows_for_predictions(
            metrics_rows,
            task,
            dataset_name,
            dataset_path,
            method,
            checkpoint_path,
            labels,
            result['dir_stack'][:, ckpt_idx],
            result['rev_stack'][:, ckpt_idx],
        )

    method = f'{series_name}_mean'
    output_df[f'{method}_dir'] = result['dir_mean']
    output_df[f'{method}_rev'] = result['rev_mean']
    metric_rows_for_predictions(
        metrics_rows,
        task,
        dataset_name,
        dataset_path,
        method,
        ';'.join(result['used_paths']),
        labels,
        result['dir_mean'],
        result['rev_mean'],
    )


def add_ensemble_to_outputs(
    output_df: pd.DataFrame,
    metrics_rows: List[Dict],
    task: str,
    dataset_name: str,
    dataset_path: str,
    series_results: List[Dict],
) -> None:
    active_results = [result for result in series_results if result]
    if not active_results:
        raise ValueError(f'No evaluated checkpoints are available for {task}:{dataset_name}.')
    labels = active_results[0]['labels']
    dir_stack = np.concatenate([result['dir_stack'] for result in active_results], axis=1)
    rev_stack = np.concatenate([result['rev_stack'] for result in active_results], axis=1)
    used_paths = []
    for result in active_results:
        used_paths.extend(result['used_paths'])
    ensemble_dir = np.nanmean(dir_stack, axis=1)
    ensemble_rev = np.nanmean(rev_stack, axis=1)
    output_df['ensemble_mean_dir'] = ensemble_dir
    output_df['ensemble_mean_rev'] = ensemble_rev
    output_df['ensemble_model_count'] = np.isfinite(dir_stack).sum(axis=1)
    metric_rows_for_predictions(
        metrics_rows,
        task,
        dataset_name,
        dataset_path,
        'ensemble_mean',
        ';'.join(used_paths),
        labels,
        ensemble_dir,
        ensemble_rev,
    )


def print_dataset_summary(metrics_rows: List[Dict], task: str, dataset_name: str) -> None:
    subset = [row for row in metrics_rows if row['task'] == task and row['dataset'] == dataset_name and row['direction'] == 'all']
    for row in subset:
        print(
            f'[{task}:{dataset_name}] {row["method"]} all '
            f'RMSE={row["rmse"]:.4f} MAE={row["mae"]:.4f} '
            f'SCC={row["scc"]:.4f} PCC={row["pcc"]:.4f}'
        )


def split_paths(paths) -> List[str]:
    return [path for path in (paths or []) if path]


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate FullFT LocalTransformer ddG/dTm checkpoints and their ensemble mean.')
    parser.add_argument('--model-name-or-path', default='./weights/esm2_t33_650M_UR50D/')
    parser.add_argument('--ddg-fullft-weights', nargs='*', default=[], help='ddG FullFT pseudo-finetune checkpoint(s)')
    parser.add_argument('--dtm-fullft-weights', nargs='*', default=[], help='dTm FullFT pseudo-finetune checkpoint(s)')
    parser.add_argument('--joint-weights', nargs='*', default=[], help='Joint FullFT LocalTransformer checkpoint(s); evaluated for both ddG and dTm')
    parser.add_argument('--ddg-eval-csv', nargs='+', default=TASK_DEFAULTS['ddG']['eval_csv'])
    parser.add_argument('--dtm-eval-csv', nargs='+', default=TASK_DEFAULTS['dTm']['eval_csv'])
    parser.add_argument('--ddg-label-col', default='ddG')
    parser.add_argument('--dtm-label-col', default='dTm')
    parser.add_argument('--ddg-arch-script', default='ddG_LocalTransformer_AntiSym_rank_FullFT.py')
    parser.add_argument('--dtm-arch-script', default='dTm_LocalTransformer_AntiSym_rank_FullFT.py')
    parser.add_argument('--max-length', type=int, default=1022)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--default-temp', type=float, default=25.0)
    parser.add_argument('--precision', choices=['auto', 'fp32', 'fp16', 'bf16'], default='fp32')
    parser.add_argument('--fullft-contact-source', choices=['auto', 'cache', 'live'], default='auto')
    parser.add_argument('--allow-missing-checkpoints', action='store_true')
    parser.add_argument('--non-strict-load', action='store_true', help='Load checkpoints with strict=False')
    parser.add_argument('--output-dir', default='', help='Default: logs/evaluate_fullft_localtransformer_models_TIMESTAMP')
    parser.add_argument('--seed', type=int, default=77)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()


def validate_args(args) -> None:
    if not split_paths(args.ddg_fullft_weights) and not split_paths(args.dtm_fullft_weights) and not split_paths(args.joint_weights):
        raise ValueError('Specify at least one of --ddg-fullft-weights, --dtm-fullft-weights, or --joint-weights.')
    if args.batch_size <= 0:
        raise ValueError('--batch-size must be positive.')
    if args.max_length <= 0:
        raise ValueError('--max-length must be positive.')


def main():
    args = parse_args()
    validate_args(args)
    args.precision = resolve_precision(args.device, args.precision)
    set_random_seed(args.seed)

    if args.output_dir:
        ensure_dir(args.output_dir)
        output_dir = args.output_dir
        console_log_path = ''
    else:
        run_name, output_dir, console_log_path = setup_run_logging('evaluate_fullft_localtransformer_models')
        print(f'Run name: {run_name}')
    print(f'Output directory: {output_dir}')
    if console_log_path:
        print(f'Console log: {console_log_path}')
    print(f'Precision mode: {args.precision}')

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    metrics_rows = []
    config = vars(args).copy()
    config['evaluation_policy'] = (
        'Each specified checkpoint is evaluated separately on dir/rev/all. '
        'For each model series, checkpoint predictions are averaged as series_mean. '
        'The final ensemble_mean averages all individual checkpoint predictions available for that task.'
    )
    save_json(os.path.join(output_dir, 'config.json'), config)

    task_specs = {
        'ddG': {
            'label_col': args.ddg_label_col,
            'eval_csv': args.ddg_eval_csv,
            'single_weights': split_paths(args.ddg_fullft_weights),
            'single_series_name': 'ddG_fullft',
        },
        'dTm': {
            'label_col': args.dtm_label_col,
            'eval_csv': args.dtm_eval_csv,
            'single_weights': split_paths(args.dtm_fullft_weights),
            'single_series_name': 'dTm_fullft',
        },
    }
    joint_weights = split_paths(args.joint_weights)

    for task, spec in task_specs.items():
        if not spec['single_weights'] and not joint_weights:
            print(f'Skipping {task}: no {task} single checkpoints and no joint checkpoints were provided.')
            continue
        for csv_path in spec['eval_csv']:
            dataset_name = make_dataset_name(csv_path)
            eval_df = prepare_eval_frame(csv_path, spec['label_col'], args.default_temp)
            print(f'Evaluating {task}:{dataset_name}, samples={len(eval_df)}, path={csv_path}')
            loader = make_loader(eval_df, tokenizer, spec['label_col'], args.max_length, args.batch_size, args.num_workers)
            output_df = eval_df.copy()
            series_results = []

            if spec['single_weights']:
                single_result = evaluate_series(
                    spec['single_series_name'],
                    spec['single_weights'],
                    model_builder=lambda task=task: build_single_fullft_model(task, tokenizer, args),
                    predict_fn=lambda model, loader=loader: predict_single_fullft_model(model, loader, args.device, args.precision),
                    args=args,
                )
                if single_result:
                    add_series_to_outputs(output_df, metrics_rows, task, dataset_name, csv_path, spec['single_series_name'], single_result)
                    series_results.append(single_result)

            if joint_weights:
                joint_result = evaluate_series(
                    'joint_fullft',
                    joint_weights,
                    model_builder=lambda: build_joint_model(tokenizer, args),
                    predict_fn=lambda model, loader=loader, task=task: predict_joint_model(model, loader, task, args.device, args.precision),
                    args=args,
                )
                if joint_result:
                    add_series_to_outputs(output_df, metrics_rows, task, dataset_name, csv_path, 'joint_fullft', joint_result)
                    series_results.append(joint_result)

            add_ensemble_to_outputs(output_df, metrics_rows, task, dataset_name, csv_path, series_results)
            prediction_path = os.path.join(output_dir, f'predictions_{task}_{dataset_name}.csv')
            output_df.to_csv(prediction_path, index=False)
            print(f'Saved predictions: {prediction_path}')
            print_dataset_summary(metrics_rows, task, dataset_name)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_path = os.path.join(output_dir, 'metrics.csv')
    metrics_df.to_csv(metrics_path, index=False)
    print(f'Saved metrics: {metrics_path}')
    summary_path = os.path.join(output_dir, 'metrics_all_direction.csv')
    metrics_df[metrics_df['direction'].eq('all')].to_csv(summary_path, index=False)
    print(f'Saved all-direction summary: {summary_path}')


if __name__ == '__main__':
    main()
