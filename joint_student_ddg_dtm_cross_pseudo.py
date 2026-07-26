import argparse
from contextlib import nullcontext
import datetime
import json
import os
import random
import re
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer


class TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def setup_run_logging(script_name: str) -> Tuple[str, str, str]:
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    run_name = f'{script_name}_{timestamp}'
    run_dir = os.path.join('.', 'logs', run_name)
    ensure_dir(run_dir)

    console_log_path = os.path.join(run_dir, 'console.log')
    console_log = open(console_log_path, 'a', encoding='utf-8', buffering=1)
    sys.stdout = TeeStream(sys.stdout, console_log)
    sys.stderr = TeeStream(sys.stderr, console_log)
    return run_name, run_dir, console_log_path


def save_json(path: str, payload: Dict) -> None:
    with open(path, 'w', encoding='utf-8') as fw:
        json.dump(payload, fw, ensure_ascii=False, indent=2)


def append_metrics(path: str, metrics: Dict) -> None:
    metrics_df = pd.DataFrame([metrics])
    if os.path.exists(path):
        metrics_df.to_csv(path, mode='a', header=False, index=False)
    else:
        metrics_df.to_csv(path, index=False)


def save_eval_predictions(path: str, result: Dict) -> None:
    rows = []
    for task_name in ['ddG', 'dTm']:
        task_result = result[f'{task_name}_predictions']
        for direction in ['dir', 'rev']:
            for label, prediction in zip(task_result[f'{direction}_labels'], task_result[f'{direction}_predictions']):
                rows.append({
                    'task': task_name,
                    'direction': direction,
                    'label': label,
                    'prediction': prediction,
                })
    pd.DataFrame(rows).to_csv(path, index=False)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def safe_float_metric(fn, labels: np.ndarray, predictions: np.ndarray) -> float:
    try:
        if len(labels) < 2:
            return float('nan')
        value = fn(labels, predictions)
        if isinstance(value, tuple):
            value = value[0]
        return float(value)
    except Exception:
        return float('nan')


def calc_regression_metrics(labels: List[float], predictions: List[float]) -> Dict[str, float]:
    if len(labels) == 0:
        return {'rmse': float('nan'), 'mae': float('nan'), 'pcc': float('nan'), 'scc': float('nan')}
    labels_np = np.asarray(labels, dtype=float)
    preds_np = np.asarray(predictions, dtype=float)
    return {
        'rmse': float(np.sqrt(np.mean((labels_np - preds_np) ** 2))),
        'mae': float(np.mean(np.abs(labels_np - preds_np))),
        'pcc': safe_float_metric(stats.pearsonr, labels_np, preds_np),
        'scc': safe_float_metric(stats.spearmanr, labels_np, preds_np),
    }


def resolve_precision(device: str, precision: str) -> str:
    if precision != 'auto':
        return precision
    if str(device).startswith('cuda'):
        if hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported():
            return 'bf16'
        return 'fp16'
    return 'fp32'


def validate_precision(device: str, precision: str) -> None:
    if precision == 'bf16' and str(device).startswith('cuda'):
        if hasattr(torch.cuda, 'is_bf16_supported') and not torch.cuda.is_bf16_supported():
            raise ValueError('bf16 precision was requested, but the current CUDA device does not support bf16.')


def get_amp_dtype(precision: str):
    if precision == 'fp16':
        return torch.float16
    if precision == 'bf16':
        return torch.bfloat16
    return None


def get_autocast_context(device: str, precision: str):
    amp_dtype = get_amp_dtype(precision)
    if str(device).startswith('cuda') and amp_dtype is not None:
        return torch.autocast(device_type='cuda', dtype=amp_dtype)
    return nullcontext()


def build_grad_scaler(device: str, precision: str):
    return torch.cuda.amp.GradScaler(enabled=str(device).startswith('cuda') and precision == 'fp16')


def freeze_backbone_params(pre_model) -> None:
    for param in pre_model.parameters():
        param.requires_grad = False


def maybe_enable_gradient_checkpointing(model) -> None:
    if hasattr(model.sequence_encoder.pre_model, 'gradient_checkpointing_enable'):
        model.sequence_encoder.pre_model.gradient_checkpointing_enable()
    if hasattr(model.sequence_encoder.pre_model, 'config') and hasattr(model.sequence_encoder.pre_model.config, 'use_cache'):
        model.sequence_encoder.pre_model.config.use_cache = False


def count_trainable_parameters(model) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def get_esm_backbone_root(pre_model):
    if hasattr(pre_model, 'encoder') and hasattr(pre_model.encoder, 'layer'):
        return pre_model
    if hasattr(pre_model, 'esm') and hasattr(pre_model.esm, 'encoder') and hasattr(pre_model.esm.encoder, 'layer'):
        return pre_model.esm
    raise ValueError('Unable to locate ESM transformer layers for partial unfreezing.')


def unfreeze_last_n_transformer_layers(model, last_n_layers: int) -> Tuple[int, int]:
    freeze_backbone_params(model.sequence_encoder.pre_model)
    backbone_root = get_esm_backbone_root(model.sequence_encoder.pre_model)
    layers = backbone_root.encoder.layer
    total_layers = len(layers)
    actual_layers = min(max(int(last_n_layers), 0), total_layers)

    for layer in list(layers)[-actual_layers:]:
        for param in layer.parameters():
            param.requires_grad = True

    if hasattr(backbone_root, 'emb_layer_norm_after'):
        for param in backbone_root.emb_layer_norm_after.parameters():
            param.requires_grad = True
    elif hasattr(backbone_root.encoder, 'emb_layer_norm_after'):
        for param in backbone_root.encoder.emb_layer_norm_after.parameters():
            param.requires_grad = True

    return actual_layers, total_layers


def weighted_mse_or_zero(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    active_count = weight.gt(0).float().sum()
    if float(active_count.detach().cpu()) <= 0.0:
        return pred.sum() * 0.0
    loss = (pred - target) ** 2
    return (loss * weight).sum() / torch.clamp(active_count, min=1e-8)


def make_dataset_name(csv_path: str) -> str:
    stem = os.path.splitext(os.path.basename(csv_path))[0]
    name = re.sub(r'[^A-Za-z0-9_.-]+', '_', stem).strip('_')
    return name if name else 'dataset'


def normalize_optional_col(col: Optional[str]) -> Optional[str]:
    if col is None:
        return None
    col = col.strip()
    return col if col else None


def require_columns(df: pd.DataFrame, csv_path: str, cols: List[str]) -> None:
    missing_cols = [col for col in cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f'{csv_path} is missing required columns: {missing_cols}')


def build_standardized_frame(
    df: pd.DataFrame,
    csv_path: str,
    source_name: str,
    ddg_col: Optional[str],
    dtm_col: Optional[str],
    ddg_weight: float,
    dtm_weight: float,
    ddg_is_pseudo: int,
    dtm_is_pseudo: int,
) -> pd.DataFrame:
    ddg_col = normalize_optional_col(ddg_col)
    dtm_col = normalize_optional_col(dtm_col)
    require_columns(df, csv_path, ['wt_seq', 'mut_seq'])
    if ddg_col is not None:
        require_columns(df, csv_path, [ddg_col])
    if dtm_col is not None:
        require_columns(df, csv_path, [dtm_col])

    standardized = pd.DataFrame({
        'wt_seq': df['wt_seq'],
        'mut_seq': df['mut_seq'],
        'pH': df['pH'] if 'pH' in df.columns else 7.0,
        'temp': df['temp'] if 'temp' in df.columns else 25.0,
        'source': source_name,
        'ddG_target': df[ddg_col] if ddg_col is not None else np.nan,
        'dTm_target': df[dtm_col] if dtm_col is not None else np.nan,
    })

    standardized['ddG_mask'] = standardized['ddG_target'].notna().astype(float)
    standardized['dTm_mask'] = standardized['dTm_target'].notna().astype(float)
    standardized['ddG_weight'] = standardized['ddG_mask'] * float(ddg_weight)
    standardized['dTm_weight'] = standardized['dTm_mask'] * float(dtm_weight)
    standardized['ddG_is_pseudo'] = (standardized['ddG_mask'] * int(ddg_is_pseudo)).astype(int)
    standardized['dTm_is_pseudo'] = (standardized['dTm_mask'] * int(dtm_is_pseudo)).astype(int)

    standardized = standardized.dropna(subset=['wt_seq', 'mut_seq']).reset_index(drop=True)
    standardized = standardized[(standardized['ddG_mask'] > 0) | (standardized['dTm_mask'] > 0)].reset_index(drop=True)
    standardized['ddG_target'] = standardized['ddG_target'].fillna(0.0)
    standardized['dTm_target'] = standardized['dTm_target'].fillna(0.0)
    return standardized


def read_required_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f'Missing CSV: {path}')
    return pd.read_csv(path)


def first_valid(series: pd.Series):
    valid_values = series.dropna()
    if valid_values.empty:
        return np.nan
    return valid_values.iloc[0]


def resolve_dtm_to_ddg_scale(args) -> float:
    if args.dtm_to_ddg_scale > 0:
        return float(args.dtm_to_ddg_scale)
    return float(args.ddg_label_std) / float(args.dtm_label_std)


def build_match_key_frame(df: pd.DataFrame) -> pd.DataFrame:
    keyed = df.copy()
    if 'pH' not in keyed.columns:
        keyed['pH'] = 7.0
    if 'temp' not in keyed.columns:
        keyed['temp'] = 25.0
    keyed['pH'] = keyed['pH'].fillna(7.0)
    keyed['temp'] = keyed['temp'].fillna(25.0)
    return keyed


def count_mutations(wt_seq, mut_seq) -> int:
    if not isinstance(wt_seq, str) or not isinstance(mut_seq, str):
        return 0
    mismatch_count = sum(wt_aa != mut_aa for wt_aa, mut_aa in zip(wt_seq, mut_seq))
    return mismatch_count + abs(len(wt_seq) - len(mut_seq))


def mutation_count_series(df: pd.DataFrame) -> pd.Series:
    return df.apply(lambda row: count_mutations(row['wt_seq'], row['mut_seq']), axis=1).astype(int)


def mutation_type_weight_series(mutation_count: pd.Series, single_weight: float, multi_weight: float) -> pd.Series:
    values = np.where(mutation_count.eq(1), float(single_weight), float(multi_weight))
    return pd.Series(values, index=mutation_count.index, dtype=float)


def trusted_pseudo_pair(ddg_values: pd.Series, dtm_values: pd.Series, args) -> pd.Series:
    scale = resolve_dtm_to_ddg_scale(args)
    ddg_numeric = pd.to_numeric(ddg_values, errors='coerce')
    dtm_numeric = pd.to_numeric(dtm_values, errors='coerce')
    expected_ddg = dtm_numeric * scale
    finite = ddg_numeric.notna() & dtm_numeric.notna()
    same_sign = (ddg_numeric * dtm_numeric) > 0
    abs_diff = (ddg_numeric - expected_ddg).abs()
    tolerance = args.pseudo_consistency_abs_tol + args.pseudo_consistency_rel_tol * np.maximum(ddg_numeric.abs(), expected_ddg.abs())
    close_magnitude = abs_diff <= tolerance
    return finite & same_sign & close_magnitude


def build_cross_pseudo_training_dataframe(args) -> Tuple[pd.DataFrame, List[Dict]]:
    ddg_df = build_match_key_frame(read_required_csv(args.ddg_train_csv))
    dtm_df = build_match_key_frame(read_required_csv(args.dtm_train_csv))
    require_columns(ddg_df, args.ddg_train_csv, ['wt_seq', 'mut_seq', 'pH', args.ddg_true_col])
    require_columns(dtm_df, args.dtm_train_csv, ['wt_seq', 'mut_seq', 'pH', args.dtm_true_col])
    ddg_pseudo_col = normalize_optional_col(args.ddg_train_dtm_pseudo_col)
    dtm_pseudo_col = normalize_optional_col(args.dtm_train_ddg_pseudo_col)
    if ddg_pseudo_col is not None:
        require_columns(ddg_df, args.ddg_train_csv, [ddg_pseudo_col])
    if dtm_pseudo_col is not None:
        require_columns(dtm_df, args.dtm_train_csv, [dtm_pseudo_col])

    key_cols = ['wt_seq', 'mut_seq', 'pH']
    dtm_lookup_agg = {args.dtm_true_col: first_valid}
    if dtm_pseudo_col is not None:
        dtm_lookup_agg[dtm_pseudo_col] = first_valid
    dtm_lookup = dtm_df.groupby(key_cols, dropna=False, sort=False).agg(dtm_lookup_agg).reset_index()
    dtm_lookup = dtm_lookup.rename(columns={args.dtm_true_col: 'matched_true_dTm'})
    if dtm_pseudo_col is not None:
        dtm_lookup = dtm_lookup.rename(columns={dtm_pseudo_col: 'matched_pseudo_ddG'})
    else:
        dtm_lookup['matched_pseudo_ddG'] = np.nan

    ddg_key_frame = ddg_df[key_cols].drop_duplicates()
    dtm_with_ddg_key = dtm_df.merge(ddg_key_frame.assign(_has_ddg_key=1), on=key_cols, how='left')
    dtm_unmatched_df = dtm_with_ddg_key[dtm_with_ddg_key['_has_ddg_key'].isna()].drop(columns=['_has_ddg_key'])
    ddg_with_dtm = ddg_df.merge(dtm_lookup, on=key_cols, how='left')

    ddg_part = pd.DataFrame({
        'wt_seq': ddg_with_dtm['wt_seq'],
        'mut_seq': ddg_with_dtm['mut_seq'],
        'pH': ddg_with_dtm['pH'],
        'temp': ddg_with_dtm['temp'],
        'true_ddG': pd.to_numeric(ddg_with_dtm[args.ddg_true_col], errors='coerce'),
        'true_dTm': pd.to_numeric(ddg_with_dtm['matched_true_dTm'], errors='coerce'),
        'pseudo_ddG': np.nan,
        'pseudo_dTm': pd.to_numeric(ddg_with_dtm[ddg_pseudo_col], errors='coerce') if ddg_pseudo_col is not None else np.nan,
        'has_ddg_source': 1,
        'has_dtm_source': ddg_with_dtm['matched_true_dTm'].notna().astype(int),
    })
    dtm_part = pd.DataFrame({
        'wt_seq': dtm_unmatched_df['wt_seq'],
        'mut_seq': dtm_unmatched_df['mut_seq'],
        'pH': dtm_unmatched_df['pH'],
        'temp': dtm_unmatched_df['temp'],
        'true_ddG': np.nan,
        'true_dTm': pd.to_numeric(dtm_unmatched_df[args.dtm_true_col], errors='coerce'),
        'pseudo_ddG': pd.to_numeric(dtm_unmatched_df[dtm_pseudo_col], errors='coerce') if dtm_pseudo_col is not None else np.nan,
        'pseudo_dTm': np.nan,
        'has_ddg_source': 0,
        'has_dtm_source': 1,
    })

    merged = pd.concat([ddg_part, dtm_part], axis=0, ignore_index=True)
    train_df = pd.DataFrame({
        'wt_seq': merged['wt_seq'],
        'mut_seq': merged['mut_seq'],
        'pH': merged['pH'],
        'temp': merged['temp'].fillna(25.0),
        'source': 'train_cross_pseudo_row_level',
        'ddG_target': merged['true_ddG'],
        'dTm_target': merged['true_dTm'],
    })
    train_df['mutation_count'] = mutation_count_series(train_df)
    train_df['mutation_type'] = np.where(train_df['mutation_count'].eq(1), 'single', 'multi')
    train_df['ddG_is_pseudo'] = 0
    train_df['dTm_is_pseudo'] = 0
    true_ddg_type_weight = mutation_type_weight_series(train_df['mutation_count'], args.ddg_single_weight, args.ddg_multi_weight)
    true_dtm_type_weight = mutation_type_weight_series(train_df['mutation_count'], args.dtm_single_weight, args.dtm_multi_weight)
    pseudo_ddg_type_weight = mutation_type_weight_series(train_df['mutation_count'], args.pseudo_ddg_single_weight, args.pseudo_ddg_multi_weight)
    pseudo_dtm_type_weight = mutation_type_weight_series(train_df['mutation_count'], args.pseudo_dtm_single_weight, args.pseudo_dtm_multi_weight)
    train_df['ddG_weight'] = train_df['ddG_target'].notna().astype(float) * float(args.true_ddg_weight) * true_ddg_type_weight
    train_df['dTm_weight'] = train_df['dTm_target'].notna().astype(float) * float(args.true_dtm_weight) * true_dtm_type_weight

    has_true_ddg = train_df['ddG_target'].notna()
    has_true_dtm = train_df['dTm_target'].notna()
    pseudo_dtm_trusted = (~has_true_dtm) & has_true_ddg & trusted_pseudo_pair(merged['true_ddG'], merged['pseudo_dTm'], args)
    pseudo_ddg_trusted = (~has_true_ddg) & has_true_dtm & trusted_pseudo_pair(merged['pseudo_ddG'], merged['true_dTm'], args)

    effective_pseudo_dtm_weight = args.pseudo_label_weight * args.pseudo_dtm_weight * args.ddg_train_pseudo_dtm_weight
    effective_pseudo_ddg_weight = args.pseudo_label_weight * args.pseudo_ddg_weight * args.dtm_train_pseudo_ddg_weight
    train_df.loc[pseudo_dtm_trusted, 'dTm_target'] = merged.loc[pseudo_dtm_trusted, 'pseudo_dTm']
    train_df.loc[pseudo_dtm_trusted, 'dTm_weight'] = effective_pseudo_dtm_weight * pseudo_dtm_type_weight[pseudo_dtm_trusted]
    train_df.loc[pseudo_dtm_trusted, 'dTm_is_pseudo'] = 1
    train_df.loc[pseudo_ddg_trusted, 'ddG_target'] = merged.loc[pseudo_ddg_trusted, 'pseudo_ddG']
    train_df.loc[pseudo_ddg_trusted, 'ddG_weight'] = effective_pseudo_ddg_weight * pseudo_ddg_type_weight[pseudo_ddg_trusted]
    train_df.loc[pseudo_ddg_trusted, 'ddG_is_pseudo'] = 1

    train_df['ddG_mask'] = train_df['ddG_target'].notna().astype(float)
    train_df['dTm_mask'] = train_df['dTm_target'].notna().astype(float)
    both_true = has_true_ddg & has_true_dtm
    train_df.loc[both_true, 'source'] = 'train_matched_true_ddG_true_dTm'
    train_df.loc[has_true_ddg & ~has_true_dtm & ~pseudo_dtm_trusted, 'source'] = 'train_ddG_true'
    train_df.loc[has_true_dtm & ~has_true_ddg & ~pseudo_ddg_trusted, 'source'] = 'train_dTm_true'
    train_df.loc[pseudo_dtm_trusted, 'source'] = 'train_ddG_true_plus_trusted_dTm_pseudo'
    train_df.loc[pseudo_ddg_trusted, 'source'] = 'train_dTm_true_plus_trusted_ddG_pseudo'
    train_df = train_df[(train_df['ddG_mask'] > 0) | (train_df['dTm_mask'] > 0)].reset_index(drop=True)
    train_df['ddG_target'] = train_df['ddG_target'].fillna(0.0)
    train_df['dTm_target'] = train_df['dTm_target'].fillna(0.0)

    ddg_pseudo_candidates = (~has_true_dtm) & has_true_ddg & merged['pseudo_dTm'].notna()
    dtm_pseudo_candidates = (~has_true_ddg) & has_true_dtm & merged['pseudo_ddG'].notna()
    matched_true_keys = ddg_key_frame.merge(dtm_df[key_cols].drop_duplicates(), on=key_cols, how='inner')
    frame_info = [{
        'source': 'cross_pseudo_row_level_union',
        'ddg_train_csv': args.ddg_train_csv,
        'dtm_train_csv': args.dtm_train_csv,
        'samples': len(train_df),
        'unique_keys': len(train_df[key_cols].drop_duplicates()),
        'ddg_train_rows_preserved': len(ddg_df),
        'dtm_train_rows_total': len(dtm_df),
        'dtm_train_rows_without_ddg_key_added': len(dtm_unmatched_df),
        'matched_true_keys': len(matched_true_keys),
        'matched_true_ddG_rows_with_true_dTm': int(both_true.sum()),
        'ddg_train_pseudo_dtm_candidates': int(ddg_pseudo_candidates.sum()),
        'ddg_train_pseudo_dtm_trusted': int(pseudo_dtm_trusted.sum()),
        'ddg_train_pseudo_dtm_removed': int((ddg_pseudo_candidates & ~pseudo_dtm_trusted).sum()),
        'dtm_train_pseudo_ddg_candidates': int(dtm_pseudo_candidates.sum()),
        'dtm_train_pseudo_ddg_trusted': int(pseudo_ddg_trusted.sum()),
        'dtm_train_pseudo_ddg_removed': int((dtm_pseudo_candidates & ~pseudo_ddg_trusted).sum()),
        'single_mutation_samples': int(train_df['mutation_count'].eq(1).sum()),
        'multi_mutation_samples': int(train_df['mutation_count'].gt(1).sum()),
        'dtm_to_ddg_scale': resolve_dtm_to_ddg_scale(args),
        'pseudo_consistency_abs_tol': args.pseudo_consistency_abs_tol,
        'pseudo_consistency_rel_tol': args.pseudo_consistency_rel_tol,
        'effective_pseudo_dtm_base_weight': effective_pseudo_dtm_weight,
        'effective_pseudo_ddg_base_weight': effective_pseudo_ddg_weight,
        'ddG_weight_sum': float(train_df['ddG_weight'].sum()),
        'dTm_weight_sum': float(train_df['dTm_weight'].sum()),
        'ddG_single_weight_sum': float(train_df.loc[train_df['mutation_count'].eq(1), 'ddG_weight'].sum()),
        'ddG_multi_weight_sum': float(train_df.loc[train_df['mutation_count'].gt(1), 'ddG_weight'].sum()),
        'dTm_single_weight_sum': float(train_df.loc[train_df['mutation_count'].eq(1), 'dTm_weight'].sum()),
        'dTm_multi_weight_sum': float(train_df.loc[train_df['mutation_count'].gt(1), 'dTm_weight'].sum()),
        'loss_weight_policy': 'sample loss weight = true/pseudo task/source weight * task-specific single/multi multiplier; global lambda_ddg/lambda_dtm is applied after task losses.',
        'row_level_policy': 'Preserve every ddG train row, including different temperatures; attach true dTm labels by (wt_seq, mut_seq, pH) lookup when available; add only dTm train rows whose key is absent from ddG train.',
    }]
    return train_df, frame_info


def load_training_frames(args) -> Tuple[pd.DataFrame, List[Dict]]:
    train_df, frame_info = build_cross_pseudo_training_dataframe(args)
    if args.ddg_true_abs_filter > 0:
        keep = (train_df['ddG_mask'] == 0) | (train_df['ddG_target'].abs() < args.ddg_true_abs_filter) | (train_df['ddG_is_pseudo'] == 1)
        train_df = train_df[keep].reset_index(drop=True)
    if args.dtm_true_abs_filter > 0:
        keep = (train_df['dTm_mask'] == 0) | (train_df['dTm_target'].abs() < args.dtm_true_abs_filter) | (train_df['dTm_is_pseudo'] == 1)
        train_df = train_df[keep].reset_index(drop=True)

    ddg_effective, dtm_effective, effective_keep = effective_loss_masks(train_df, args)
    removed_sources = train_df.loc[~effective_keep, 'source'].value_counts().to_dict()
    before_effective_filter = len(train_df)
    train_df = train_df[effective_keep].reset_index(drop=True)
    if len(train_df) == 0:
        raise ValueError('No training samples remain after filtering rows with no effective loss labels.')
    frame_info.append({
        'source': 'effective_loss_filter',
        'samples_before_effective_filter': before_effective_filter,
        'samples_after_effective_filter': len(train_df),
        'removed_no_effective_loss_samples': before_effective_filter - len(train_df),
        'removed_no_effective_loss_sources': removed_sources,
        'effective_ddG_loss_samples': int(ddg_effective[effective_keep].sum()),
        'effective_dTm_loss_samples': int(dtm_effective[effective_keep].sum()),
        'filter_policy': 'Keep a row only if at least one task has mask > 0, sample weight > 0, and nonzero global task lambda.',
    })
    return train_df, frame_info


def effective_loss_masks(train_df: pd.DataFrame, args) -> Tuple[pd.Series, pd.Series, pd.Series]:
    ddg_task_enabled = float(args.lambda_ddg) != 0.0
    dtm_task_enabled = float(args.lambda_dtm) != 0.0
    ddg_effective = ddg_task_enabled & (train_df['ddG_mask'].astype(float) > 0) & (train_df['ddG_weight'].astype(float) > 0)
    dtm_effective = dtm_task_enabled & (train_df['dTm_mask'].astype(float) > 0) & (train_df['dTm_weight'].astype(float) > 0)
    return ddg_effective, dtm_effective, ddg_effective | dtm_effective


def load_eval_frames(eval_csvs: List[str], label_col: str, task_name: str) -> List[Tuple[str, str, pd.DataFrame]]:
    eval_frames = []
    for csv_path in eval_csvs:
        eval_df = read_required_csv(csv_path)
        if task_name == 'ddG':
            standardized = build_standardized_frame(eval_df, csv_path, f'eval_ddG:{make_dataset_name(csv_path)}', label_col, None, 1.0, 0.0, 0, 0)
        else:
            standardized = build_standardized_frame(eval_df, csv_path, f'eval_dTm:{make_dataset_name(csv_path)}', None, label_col, 0.0, 1.0, 0, 0)
        eval_frames.append((f'{task_name}_{make_dataset_name(csv_path)}', csv_path, standardized))
    return eval_frames


class Cross_Att(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, head: int = 1):
        super().__init__()
        self.head = head
        self.trans_q_list = nn.ModuleList([nn.Linear(in_dim, hidden_dim, bias=False) for _ in range(head)])
        self.trans_k_list = nn.ModuleList([nn.Linear(in_dim, hidden_dim, bias=False) for _ in range(head)])
        self.trans_v_list = nn.ModuleList([nn.Linear(in_dim, hidden_dim, bias=False) for _ in range(head)])
        self.concat_trans = nn.Linear(hidden_dim * head, hidden_dim, bias=False)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.layernorm = nn.LayerNorm(hidden_dim)

    def forward(self, mut_emd: torch.Tensor, nb_emd: torch.Tensor) -> torch.Tensor:
        mut_emd = mut_emd.unsqueeze(1)
        multi_output = []
        scale = torch.sqrt(torch.tensor(1280.0, device=mut_emd.device))
        for i in range(self.head):
            q = self.trans_q_list[i](nb_emd)
            k = self.trans_k_list[i](mut_emd)
            v = self.trans_v_list[i](nb_emd)
            att = torch.sum(torch.mul(q, k) / scale, dim=-1, keepdim=True)
            alpha = F.softmax(att, dim=1)
            multi_output.append(v * alpha)

        multi_output = torch.cat(multi_output, dim=-1)
        multi_output = self.concat_trans(multi_output)
        multi_output = self.layernorm(multi_output + nb_emd)
        multi_output = self.layernorm(self.ff(multi_output) + multi_output)
        return multi_output


class SharedESMEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_model = esm_model
        freeze_backbone_params(self.pre_model)

    def forward(self, token_ids1, token_mask1, token_ids2, token_mask2):
        outputs1 = self.pre_model(input_ids=token_ids1, attention_mask=token_mask1, output_hidden_states=True, output_attentions=True)
        attentions1 = torch.stack(outputs1.attentions, dim=1)
        contact1 = self.pre_model.contact_head(tokens=token_ids1, attentions=attentions1)
        mask_eye1 = ~torch.eye(contact1.size(1), device=contact1.device).bool()
        contact1 = contact1 * mask_eye1

        outputs2 = self.pre_model(input_ids=token_ids2, attention_mask=token_mask2, output_hidden_states=True, output_attentions=True)
        attentions2 = torch.stack(outputs2.attentions, dim=1)
        contact2 = self.pre_model.contact_head(tokens=token_ids2, attentions=attentions2)
        mask_eye2 = ~torch.eye(contact2.size(1), device=contact2.device).bool()
        contact2 = contact2 * mask_eye2

        return {
            'hidden1': outputs1.hidden_states[-1],
            'hidden2': outputs2.hidden_states[-1],
            'contact1': contact1,
            'contact2': contact2,
        }


class TaskSpecificMutationEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.const_cls1 = nn.Parameter(torch.ones((1, 1280)))
        self.const_cls2 = nn.Parameter(-1 * torch.ones((1, 1280)))
        self.corss_att = Cross_Att(1280, 1280, 1)
        self.trans_esm = nn.Sequential(nn.LayerNorm(1280 * 3), nn.Dropout(0.2))

    def aggregate_site_features(self, hidden_states: torch.Tensor, contact: torch.Tensor, pos: torch.Tensor):
        if pos.dim() == 1:
            pos = pos.unsqueeze(1)
        pos = pos.long()
        pos_mask = pos.ge(0)
        pos_idx = pos.clamp_min(0)
        batch_indices = torch.arange(contact.size(0), device=pos.device)
        top_k_neighbors = torch.topk(
            contact[batch_indices.unsqueeze(1), pos_idx],
            min(30, contact.size(1)),
            dim=-1,
        ).indices

        site_pos = hidden_states[batch_indices.unsqueeze(1), pos_idx + 1]
        site_nb = hidden_states[batch_indices.view(-1, 1, 1), top_k_neighbors + 1]
        batch_size, site_count, neighbor_count, hidden_dim = site_nb.size()
        site_nb = self.corss_att(
            site_pos.reshape(batch_size * site_count, hidden_dim),
            site_nb.reshape(batch_size * site_count, neighbor_count, hidden_dim),
        ).sum(1).view(batch_size, site_count, hidden_dim)

        mask = pos_mask.float().unsqueeze(-1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        site_pos = (site_pos * mask).sum(dim=1) / denom
        site_nb = (site_nb * mask).sum(dim=1) / denom
        return site_pos, site_nb

    def forward(self, esm_features: Dict[str, torch.Tensor], pos):
        outputs1_cls = esm_features['hidden1'][:, 0]
        outputs2_cls = esm_features['hidden2'][:, 0]
        outputs1_pos, outputs1_nb = self.aggregate_site_features(esm_features['hidden1'], esm_features['contact1'], pos)
        outputs2_pos, outputs2_nb = self.aggregate_site_features(esm_features['hidden2'], esm_features['contact2'], pos)

        cls_out = self.const_cls1 * outputs1_cls + self.const_cls2 * outputs2_cls
        pos_out = self.const_cls1 * outputs1_pos + self.const_cls2 * outputs2_pos
        nb_out = self.const_cls1 * outputs1_nb + self.const_cls2 * outputs2_nb
        return self.trans_esm(torch.cat([cls_out, pos_out, nb_out], axis=-1))


class JointStudentModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.sequence_encoder = SharedESMEncoder()
        self.ddG_sequence_encoder = TaskSpecificMutationEncoder()
        self.dTm_sequence_encoder = TaskSpecificMutationEncoder()
        self.ddG_env_encoder = nn.Linear(2, 2)
        self.dTm_env_encoder = nn.Linear(1, 1)

        self.ddG_head = nn.Sequential(nn.Linear(1280 * 3 + 2, 1))
        self.dTm_head = nn.Sequential(nn.Linear(1280 * 3 + 1, 1))

    def forward(self, token_ids1, token_mask1, token_ids2, token_mask2, pos, pH, Temp):
        esm_features = self.sequence_encoder(token_ids1, token_mask1, token_ids2, token_mask2)
        ddG_seq_features = self.ddG_sequence_encoder(esm_features, pos)
        dTm_seq_features = self.dTm_sequence_encoder(esm_features, pos)
        ddG_env = self.ddG_env_encoder(torch.cat([pH, Temp], axis=-1))
        dTm_env = self.dTm_env_encoder(pH)

        return {
            'ddG': self.ddG_head(torch.cat([ddG_seq_features, ddG_env], axis=-1)),
            'dTm': self.dTm_head(torch.cat([dTm_seq_features, dTm_env], axis=-1)),
        }


class JointProteinDataset(TensorDataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        tokens_wt = self.tokenizer.encode_plus(
            row['wt_seq'],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt',
        )
        tokens_mt = self.tokenizer.encode_plus(
            row['mut_seq'],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt',
        )

        pos = torch.from_numpy(np.array(np.where(np.array(list(row['wt_seq'])) != np.array(list(row['mut_seq'])))[0].tolist()))
        assert len(pos) > 0

        ph_value = row['pH'] if pd.notna(row['pH']) else 7.0
        temp_value = row['temp'] if pd.notna(row['temp']) else 25.0
        pH = torch.clamp(torch.tensor(float(ph_value)).float(), 0, 11)
        temperature = torch.clamp(torch.tensor(float(temp_value)).float() / 10, 0, 12)

        return (
            tokens_wt['input_ids'].squeeze(0),
            tokens_wt['attention_mask'].squeeze(0),
            tokens_mt['input_ids'].squeeze(0),
            tokens_mt['attention_mask'].squeeze(0),
            pos,
            torch.FloatTensor([pH]),
            torch.FloatTensor([temperature]),
            torch.FloatTensor([float(row['ddG_target'])]),
            torch.FloatTensor([float(row['dTm_target'])]),
            torch.FloatTensor([float(row['ddG_mask'])]),
            torch.FloatTensor([float(row['dTm_mask'])]),
            torch.FloatTensor([float(row['ddG_weight'])]),
            torch.FloatTensor([float(row['dTm_weight'])]),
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

    wt_input_ids = torch.nn.utils.rnn.pad_sequence(wt_input_ids, batch_first=True, padding_value=1)
    wt_attention_mask = torch.nn.utils.rnn.pad_sequence(wt_attention_mask, batch_first=True, padding_value=1)
    mut_input_ids = torch.nn.utils.rnn.pad_sequence(mut_input_ids, batch_first=True, padding_value=1)
    mut_attention_mask = torch.nn.utils.rnn.pad_sequence(mut_attention_mask, batch_first=True, padding_value=1)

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
    )


def task_loss(
    dir_pred: torch.Tensor,
    rev_pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    sample_weight: torch.Tensor,
    lambda_sym: float,
) -> Dict[str, torch.Tensor]:
    effective_weight = sample_weight * mask
    dir_loss = weighted_mse_or_zero(dir_pred, target, effective_weight)
    rev_loss = weighted_mse_or_zero(rev_pred, -target, effective_weight)
    supervised_loss = 0.5 * (dir_loss + rev_loss)
    symmetry_loss = weighted_mse_or_zero(dir_pred + rev_pred, torch.zeros_like(dir_pred), effective_weight)
    return {
        'loss': supervised_loss + lambda_sym * symmetry_loss,
        'supervised_loss': supervised_loss,
        'symmetry_loss': symmetry_loss,
    }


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
    ) = batch
    input_ids1 = input_ids1.to(device)
    input_mask1 = input_mask1.to(device)
    input_ids2 = input_ids2.to(device)
    input_mask2 = input_mask2.to(device)
    pos = pos.to(device)
    pH = pH.to(device)
    Temp = Temp.to(device)
    ddG_target = ddG_target.to(device)
    dTm_target = dTm_target.to(device)
    ddG_mask = ddG_mask.to(device)
    dTm_mask = dTm_mask.to(device)
    ddG_weight = ddG_weight.to(device)
    dTm_weight = dTm_weight.to(device)

    with get_autocast_context(device, args.precision):
        dir_outputs = model(input_ids1, input_mask1, input_ids2, input_mask2, pos=pos, pH=pH, Temp=Temp)
        rev_outputs = model(input_ids2, input_mask2, input_ids1, input_mask1, pos=pos, pH=pH, Temp=Temp)
        ddG_scaled_target = ddG_target / args.ddg_label_std
        dTm_scaled_target = dTm_target / args.dtm_label_std
        ddG_losses = task_loss(
            dir_outputs['ddG'],
            rev_outputs['ddG'],
            ddG_scaled_target,
            ddG_mask,
            ddG_weight,
            args.lambda_sym_ddg,
        )
        dTm_losses = task_loss(
            dir_outputs['dTm'],
            rev_outputs['dTm'],
            dTm_scaled_target,
            dTm_mask,
            dTm_weight,
            args.lambda_sym_dtm,
        )
        total_loss = args.lambda_ddg * ddG_losses['loss'] + args.lambda_dtm * dTm_losses['loss']

    return {
        'loss': total_loss,
        'ddG_supervised_loss': ddG_losses['supervised_loss'].detach(),
        'ddG_symmetry_loss': ddG_losses['symmetry_loss'].detach(),
        'dTm_supervised_loss': dTm_losses['supervised_loss'].detach(),
        'dTm_symmetry_loss': dTm_losses['symmetry_loss'].detach(),
        'ddG_dir_logits': dir_outputs['ddG'].detach(),
        'ddG_rev_logits': rev_outputs['ddG'].detach(),
        'dTm_dir_logits': dir_outputs['dTm'].detach(),
        'dTm_rev_logits': rev_outputs['dTm'].detach(),
        'ddG_target': ddG_target.detach(),
        'dTm_target': dTm_target.detach(),
        'ddG_mask': ddG_mask.detach(),
        'dTm_mask': dTm_mask.detach(),
    }


def train_epoch(model, training_loader, optimizer, scheduler, device: str, epoch: int, args, scaler):
    print(f'Train Epoch {epoch}')
    model.train()
    totals = {
        'loss': 0.0,
        'ddG_supervised_loss': 0.0,
        'ddG_symmetry_loss': 0.0,
        'dTm_supervised_loss': 0.0,
        'dTm_symmetry_loss': 0.0,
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
            optimizer.step()

        for key in totals:
            totals[key] += outputs[key].item()
        nb_tr_steps += 1
        del outputs

    scheduler.step()
    for key in totals:
        totals[key] = totals[key] / max(nb_tr_steps, 1)

    print(f"Training total loss: {totals['loss']}")
    print(f"Training ddG supervised/symmetry: {totals['ddG_supervised_loss']} / {totals['ddG_symmetry_loss']}")
    print(f"Training dTm supervised/symmetry: {totals['dTm_supervised_loss']} / {totals['dTm_symmetry_loss']}")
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
        'ddG_symmetry_loss': 0.0,
        'dTm_supervised_loss': 0.0,
        'dTm_symmetry_loss': 0.0,
    }
    nb_eval_steps = 0
    predictions = {
        'ddG': {'dir_labels': [], 'dir_predictions': [], 'rev_labels': [], 'rev_predictions': []},
        'dTm': {'dir_labels': [], 'dir_predictions': [], 'rev_labels': [], 'rev_predictions': []},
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
                outputs['ddG_dir_logits'] * args.ddg_label_std,
                outputs['ddG_mask'],
            )
            extend_masked(
                predictions['ddG']['rev_labels'],
                predictions['ddG']['rev_predictions'],
                -outputs['ddG_target'],
                outputs['ddG_rev_logits'] * args.ddg_label_std,
                outputs['ddG_mask'],
            )
            extend_masked(
                predictions['dTm']['dir_labels'],
                predictions['dTm']['dir_predictions'],
                outputs['dTm_target'],
                outputs['dTm_dir_logits'] * args.dtm_label_std,
                outputs['dTm_mask'],
            )
            extend_masked(
                predictions['dTm']['rev_labels'],
                predictions['dTm']['rev_predictions'],
                -outputs['dTm_target'],
                outputs['dTm_rev_logits'] * args.dtm_label_std,
                outputs['dTm_mask'],
            )
            del outputs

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


def print_task_metrics(eval_name: str, task_name: str, task_metrics: Dict[str, Dict[str, float]], count: int) -> None:
    if count == 0:
        return
    print(f'[{eval_name}] {task_name} Dir========')
    print(f"SCC {task_metrics['dir']['scc']:.4f}")
    print(f"PCC {task_metrics['dir']['pcc']:.4f}")
    print(f"RMSE {task_metrics['dir']['rmse']:.4f}")
    print(f"MAE {task_metrics['dir']['mae']:.4f}")
    print(f'[{eval_name}] {task_name} Rev========')
    print(f"SCC {task_metrics['rev']['scc']:.4f}")
    print(f"PCC {task_metrics['rev']['pcc']:.4f}")
    print(f"RMSE {task_metrics['rev']['rmse']:.4f}")
    print(f"MAE {task_metrics['rev']['mae']:.4f}")
    print(f'[{eval_name}] {task_name} Both========')
    print(f"SCC {task_metrics['all']['scc']:.4f}")
    print(f"PCC {task_metrics['all']['pcc']:.4f}")
    print(f"RMSE {task_metrics['all']['rmse']:.4f}")
    print(f"MAE {task_metrics['all']['mae']:.4f}")


def build_optimizer_and_scheduler(model, lr: float, steps_per_epoch: int, epochs: int):
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
    return optimizer, scheduler


def collect_metric_values(eval_results: List[Dict], task_name: str, metric_name: str) -> List[float]:
    values = []
    for result in eval_results:
        metric_value = result[f'{task_name}_metrics']['all'][metric_name]
        if not np.isnan(metric_value):
            values.append(float(metric_value))
    return values


def aggregate_selection_score(selection_metric: str, eval_results: List[Dict]) -> float:
    if selection_metric == 'valid_loss':
        return float(np.mean([result['losses']['loss'] for result in eval_results]))

    if selection_metric.startswith('ddG_all_'):
        metric_name = selection_metric.replace('ddG_all_', '')
        values = collect_metric_values(eval_results, 'ddG', metric_name)
        return float(np.mean(values)) if values else float('nan')

    if selection_metric.startswith('dTm_all_'):
        metric_name = selection_metric.replace('dTm_all_', '')
        values = collect_metric_values(eval_results, 'dTm', metric_name)
        return float(np.mean(values)) if values else float('nan')

    if selection_metric.startswith('mean_all_'):
        metric_name = selection_metric.replace('mean_all_', '')
        values = collect_metric_values(eval_results, 'ddG', metric_name) + collect_metric_values(eval_results, 'dTm', metric_name)
        return float(np.mean(values)) if values else float('nan')

    raise ValueError(f'Unsupported selection metric: {selection_metric}')


def metric_higher_is_better(selection_metric: str) -> bool:
    return selection_metric.endswith('_scc') or selection_metric.endswith('_pcc')


def parse_args():
    parser = argparse.ArgumentParser(description='Train a joint ddG+dTm Student from ddG+en_dTm and dTm+en_ddG train files.')
    parser.add_argument('--model-name-or-path', default='./weights/esm2_t33_650M_UR50D/', help='ESM2 pretrained model path')
    parser.add_argument('--ddg-train-csv', default='./dataset/multi_muts/processed/mmseqs25_split_ddG_single_guard/ddG_train_single_plus_multi_mmseqs25_dTm_pseudo.csv', help='ddG train CSV after adding dTm pseudo labels')
    parser.add_argument('--dtm-train-csv', default='./dataset/multi_muts/processed/mmseqs25_split_dTm_single_guard/dTm_train_single_plus_multi_mmseqs25_ddG_pseudo.csv', help='dTm train CSV after adding ddG pseudo labels')
    parser.add_argument('--ddg-eval-csv', nargs='+', default=['./dataset/Test_S461/S461.csv', './dataset/multi_muts/processed/mmseqs25_split_ddG_single_guard/multi_ddG_mmseqs25_test.csv'], help='ddG evaluation CSV(s) with true ddG labels')
    parser.add_argument('--dtm-eval-csv', nargs='+', default=['./dataset/Test_S571/S571.csv', './dataset/multi_muts/processed/mmseqs25_split_dTm_single_guard/multi_dTm_mmseqs25_test.csv'], help='dTm evaluation CSV(s) with true dTm labels')
    parser.add_argument('--ddg-true-col', default='ddG', help='True ddG column')
    parser.add_argument('--dtm-true-col', default='dTm', help='True dTm column')
    parser.add_argument('--ddg-train-dtm-pseudo-col', default='en_dTm', help='Pseudo dTm column in ddG train CSV; pass an empty string to disable')
    parser.add_argument('--dtm-train-ddg-pseudo-col', default='en_ddG', help='Pseudo ddG column in dTm train CSV; pass an empty string to disable')
    parser.add_argument('--max-length', type=int, default=1022, help='Tokenizer max length')
    parser.add_argument('--batch-size', type=int, default=1, help='Training batch size')
    parser.add_argument('--eval-batch-size', type=int, default=1, help='Evaluation batch size')
    parser.add_argument('--num-workers', type=int, default=0, help='DataLoader worker count')
    parser.add_argument('--epochs', type=int, default=2, help='Total training epochs')
    parser.add_argument('--unfreeze-epoch', type=int, default=2, help='Epoch to unfreeze the ESM backbone')
    parser.add_argument('--unfreeze-last-n-layers', type=int, default=0, help='Only unfreeze the last N ESM transformer layers; <=0 means unfreeze the full backbone')
    parser.add_argument('--final-lr-epoch', type=int, default=10, help='Epoch to switch to the final low learning rate')
    parser.add_argument('--lr-frozen', type=float, default=3e-4, help='Learning rate before backbone unfreezing')
    parser.add_argument('--lr-unfrozen', type=float, default=5e-6, help='Learning rate after backbone unfreezing')
    parser.add_argument('--lr-final', type=float, default=1e-6, help='Final stage learning rate')
    parser.add_argument('--lambda-ddg', type=float, default=1.0, help='Global ddG task loss weight')
    parser.add_argument('--lambda-dtm', type=float, default=1.0, help='Global dTm task loss weight')
    parser.add_argument('--lambda-sym-ddg', type=float, default=0.1, help='ddG reverse-direction symmetry loss weight')
    parser.add_argument('--lambda-sym-dtm', type=float, default=0.1, help='dTm reverse-direction symmetry loss weight')
    parser.add_argument('--true-ddg-weight', type=float, default=1.0, help='Sample weight for true ddG labels')
    parser.add_argument('--true-dtm-weight', type=float, default=1.0, help='Sample weight for true dTm labels')
    parser.add_argument('--ddg-single-weight', type=float, default=1.0, help='Mutation-type multiplier for true ddG labels on single-point mutations')
    parser.add_argument('--ddg-multi-weight', type=float, default=1.0, help='Mutation-type multiplier for true ddG labels on multi-point mutations')
    parser.add_argument('--dtm-single-weight', type=float, default=1.0, help='Mutation-type multiplier for true dTm labels on single-point mutations')
    parser.add_argument('--dtm-multi-weight', type=float, default=1.0, help='Mutation-type multiplier for true dTm labels on multi-point mutations')
    parser.add_argument('--pseudo-label-weight', type=float, default=1.0, help='Global multiplier for pseudo labels from train files')
    parser.add_argument('--pseudo-ddg-weight', type=float, default=1.0, help='Multiplier for pseudo ddG labels from dTm train')
    parser.add_argument('--pseudo-dtm-weight', type=float, default=1.0, help='Multiplier for pseudo dTm labels from ddG train')
    parser.add_argument('--ddg-train-pseudo-dtm-weight', type=float, default=1.0, help='Source-specific weight for trusted en_dTm labels from ddG train samples')
    parser.add_argument('--dtm-train-pseudo-ddg-weight', type=float, default=1.0, help='Source-specific weight for trusted en_ddG labels from dTm train samples')
    parser.add_argument('--pseudo-ddg-single-weight', type=float, default=1.0, help='Mutation-type multiplier for pseudo ddG labels on single-point mutations')
    parser.add_argument('--pseudo-ddg-multi-weight', type=float, default=1.0, help='Mutation-type multiplier for pseudo ddG labels on multi-point mutations')
    parser.add_argument('--pseudo-dtm-single-weight', type=float, default=1.0, help='Mutation-type multiplier for pseudo dTm labels on single-point mutations')
    parser.add_argument('--pseudo-dtm-multi-weight', type=float, default=1.0, help='Mutation-type multiplier for pseudo dTm labels on multi-point mutations')
    parser.add_argument('--ddg-label-std', type=float, default=2.15, help='Fixed ddG label std used to train in y/std space; predictions are multiplied back for evaluation')
    parser.add_argument('--dtm-label-std', type=float, default=8.31, help='Fixed dTm label std used to train in y/std space; predictions are multiplied back for evaluation')
    parser.add_argument('--dtm-to-ddg-scale', type=float, default=0.0, help='Scale in dTm * scale ~= ddG pseudo consistency check; <=0 computes ddg-label-std / dtm-label-std')
    parser.add_argument('--pseudo-consistency-abs-tol', type=float, default=0.5, help='Absolute tolerance for dTm * scale ~= ddG pseudo consistency check')
    parser.add_argument('--pseudo-consistency-rel-tol', type=float, default=0.25, help='Relative tolerance for dTm * scale ~= ddG pseudo consistency check')
    parser.add_argument('--ddg-true-abs-filter', type=float, default=0.0, help='Keep true ddG samples with |ddG| below this threshold; <=0 disables filtering')
    parser.add_argument('--dtm-true-abs-filter', type=float, default=0.0, help='Keep true dTm samples with |dTm| below this threshold; <=0 disables filtering')
    parser.add_argument('--precision', choices=['auto', 'fp32', 'fp16', 'bf16'], default='fp32', help='Mixed precision mode')
    parser.add_argument('--gradient-checkpointing', action='store_true', help='Enable gradient checkpointing on the ESM backbone')
    parser.add_argument('--select-metric', default='mean_all_scc', choices=['valid_loss', 'ddG_all_rmse', 'ddG_all_mae', 'ddG_all_pcc', 'ddG_all_scc', 'dTm_all_rmse', 'dTm_all_mae', 'dTm_all_pcc', 'dTm_all_scc', 'mean_all_rmse', 'mean_all_mae', 'mean_all_pcc', 'mean_all_scc'], help='Metric used to keep top checkpoints')
    parser.add_argument('--keep-topk', type=int, default=3, help='Number of best checkpoints to keep')
    parser.add_argument('--seed', type=int, default=77, help='Random seed')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', help='Training device')
    return parser.parse_args()


def main():
    args = parse_args()
    if args.ddg_label_std <= 0 or args.dtm_label_std <= 0:
        raise ValueError('--ddg-label-std and --dtm-label-std must both be positive.')
    nonnegative_weight_args = {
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
    negative_weight_args = {name: value for name, value in nonnegative_weight_args.items() if value < 0}
    if negative_weight_args:
        raise ValueError(f'Loss/sample weights must be non-negative: {negative_weight_args}')
    if args.pseudo_consistency_abs_tol < 0 or args.pseudo_consistency_rel_tol < 0:
        raise ValueError('--pseudo-consistency-abs-tol and --pseudo-consistency-rel-tol must be non-negative.')
    resolved_dtm_to_ddg_scale = resolve_dtm_to_ddg_scale(args)
    args.precision = resolve_precision(args.device, args.precision)
    validate_precision(args.device, args.precision)
    set_random_seed(args.seed)

    run_name, run_dir, console_log_path = setup_run_logging('joint_student_ddg_dtm_cross_pseudo')
    print(f'Run directory: {run_dir}')
    print(f'Console log: {console_log_path}')
    print('Model: shared ESM backbone; task-specific cross attention, sequence transforms, environment encoders, and prediction heads')
    print(f'Label scaling: ddG/std={args.ddg_label_std}, dTm/std={args.dtm_label_std}; metrics use original label scale')
    print(f'Pseudo consistency: dTm * {resolved_dtm_to_ddg_scale:.6f} ~= ddG, abs_tol={args.pseudo_consistency_abs_tol}, rel_tol={args.pseudo_consistency_rel_tol}')
    print(f'Precision mode: {args.precision}')
    print(f'Gradient checkpointing: {args.gradient_checkpointing}')

    train_df, train_frame_info = load_training_frames(args)
    source_counts = train_df['source'].value_counts().to_dict()
    ddg_effective, dtm_effective, effective_keep = effective_loss_masks(train_df, args)
    single_mutation = train_df['mutation_count'].eq(1)
    multi_mutation = train_df['mutation_count'].gt(1)
    print('Training frame summary:')
    for info in train_frame_info:
        print(f'  {json.dumps(info, ensure_ascii=False)}')
    print(f'Total training samples: {len(train_df)}')
    print(f'Training sources: {source_counts}')
    print(f'Mutation type samples: single={int(single_mutation.sum())}, multi={int(multi_mutation.sum())}')
    print(f'ddG labeled samples: {int(train_df["ddG_mask"].sum())}')
    print(f'dTm labeled samples: {int(train_df["dTm_mask"].sum())}')
    print(f'Samples with both labels: {int(((train_df["ddG_mask"] > 0) & (train_df["dTm_mask"] > 0)).sum())}')
    print(f'ddG effective loss samples: {int(ddg_effective.sum())}')
    print(f'dTm effective loss samples: {int(dtm_effective.sum())}')
    print(f'Samples with any effective loss: {int(effective_keep.sum())}')
    print(f'ddG effective loss by mutation type: single={int((ddg_effective & single_mutation).sum())}, multi={int((ddg_effective & multi_mutation).sum())}, weight_sum_single={float(train_df.loc[ddg_effective & single_mutation, "ddG_weight"].sum()):.6f}, weight_sum_multi={float(train_df.loc[ddg_effective & multi_mutation, "ddG_weight"].sum()):.6f}')
    print(f'dTm effective loss by mutation type: single={int((dtm_effective & single_mutation).sum())}, multi={int((dtm_effective & multi_mutation).sum())}, weight_sum_single={float(train_df.loc[dtm_effective & single_mutation, "dTm_weight"].sum()):.6f}, weight_sum_multi={float(train_df.loc[dtm_effective & multi_mutation, "dTm_weight"].sum()):.6f}')
    print(f'Effective pseudo dTm base weight [ddG train trusted, before single/multi multiplier]: {args.pseudo_label_weight * args.pseudo_dtm_weight * args.ddg_train_pseudo_dtm_weight}')
    print(f'Effective pseudo ddG base weight [dTm train trusted, before single/multi multiplier]: {args.pseudo_label_weight * args.pseudo_ddg_weight * args.dtm_train_pseudo_ddg_weight}')

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    global esm_model
    esm_model = AutoModel.from_pretrained(args.model_name_or_path)

    train_ds = JointProteinDataset(train_df, tokenizer=tokenizer, max_length=args.max_length)
    training_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=collate_fn, shuffle=True)

    model = JointStudentModel()
    device = args.device
    model.to(device)
    if args.gradient_checkpointing:
        maybe_enable_gradient_checkpointing(model)
    print(f'Initial trainable parameters: {count_trainable_parameters(model):,}')
    scaler = build_grad_scaler(device, args.precision)
    optimizer, scheduler = build_optimizer_and_scheduler(model, args.lr_frozen, len(training_loader), max(args.unfreeze_epoch, 1))

    config_path = os.path.join(run_dir, 'config.json')
    metrics_path = os.path.join(run_dir, 'metrics.csv')
    save_json(config_path, {
        'run_name': run_name,
        'console_log_path': console_log_path,
        'script': 'joint_student_ddg_dtm_cross_pseudo.py',
        'arch': 'joint_student_shared_esm_task_specific_mutation_encoders',
        'train_data_policy': 'Preserve every ddG train row, including different temperatures; attach true dTm labels by (wt_seq, mut_seq, pH) lookup when available; add only dTm train rows whose key is absent from ddG train; pseudo labels require sign and magnitude consistency.',
        'model_name_or_path': args.model_name_or_path,
        'ddg_train_csv': args.ddg_train_csv,
        'dtm_train_csv': args.dtm_train_csv,
        'train_frame_info': train_frame_info,
        'ddg_true_col': args.ddg_true_col,
        'dtm_true_col': args.dtm_true_col,
        'ddg_train_dtm_pseudo_col': args.ddg_train_dtm_pseudo_col,
        'dtm_train_ddg_pseudo_col': args.dtm_train_ddg_pseudo_col,
        'max_length': args.max_length,
        'batch_size': args.batch_size,
        'eval_batch_size': args.eval_batch_size,
        'num_workers': args.num_workers,
        'epochs': args.epochs,
        'unfreeze_epoch': args.unfreeze_epoch,
        'unfreeze_last_n_layers': args.unfreeze_last_n_layers,
        'final_lr_epoch': args.final_lr_epoch,
        'lr_frozen': args.lr_frozen,
        'lr_unfrozen': args.lr_unfrozen,
        'lr_final': args.lr_final,
        'lambda_ddg': args.lambda_ddg,
        'lambda_dtm': args.lambda_dtm,
        'lambda_sym_ddg': args.lambda_sym_ddg,
        'lambda_sym_dtm': args.lambda_sym_dtm,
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
        'effective_ddg_train_pseudo_dtm_base_weight': args.pseudo_label_weight * args.pseudo_dtm_weight * args.ddg_train_pseudo_dtm_weight,
        'effective_dtm_train_pseudo_ddg_base_weight': args.pseudo_label_weight * args.pseudo_ddg_weight * args.dtm_train_pseudo_ddg_weight,
        'loss_weight_policy': 'task loss is multiplied by lambda_ddg/lambda_dtm; per-sample label weight is true/pseudo task/source weight times single/multi mutation-type multiplier',
        'pseudo_filter': 'keep pseudo labels only when paired true/pseudo ddG and dTm have the same nonzero sign and satisfy dTm * scale ~= ddG',
        'dtm_to_ddg_scale_arg': args.dtm_to_ddg_scale,
        'resolved_dtm_to_ddg_scale': resolved_dtm_to_ddg_scale,
        'pseudo_consistency_abs_tol': args.pseudo_consistency_abs_tol,
        'pseudo_consistency_rel_tol': args.pseudo_consistency_rel_tol,
        'ddg_label_std': args.ddg_label_std,
        'dtm_label_std': args.dtm_label_std,
        'label_scaling': 'train_targets_divided_by_std_without_mean_centering; eval_predictions_multiplied_by_std',
        'precision': args.precision,
        'gradient_checkpointing': args.gradient_checkpointing,
        'train_only': True,
        'seed': args.seed,
        'device': device,
        'train_size': len(train_df),
        'single_mutation_count': int(single_mutation.sum()),
        'multi_mutation_count': int(multi_mutation.sum()),
        'ddG_label_count': int(train_df['ddG_mask'].sum()),
        'dTm_label_count': int(train_df['dTm_mask'].sum()),
        'ddG_effective_loss_count': int(ddg_effective.sum()),
        'dTm_effective_loss_count': int(dtm_effective.sum()),
        'any_effective_loss_count': int(effective_keep.sum()),
        'ddG_effective_single_count': int((ddg_effective & single_mutation).sum()),
        'ddG_effective_multi_count': int((ddg_effective & multi_mutation).sum()),
        'dTm_effective_single_count': int((dtm_effective & single_mutation).sum()),
        'dTm_effective_multi_count': int((dtm_effective & multi_mutation).sum()),
        'ddG_effective_single_weight_sum': float(train_df.loc[ddg_effective & single_mutation, 'ddG_weight'].sum()),
        'ddG_effective_multi_weight_sum': float(train_df.loc[ddg_effective & multi_mutation, 'ddG_weight'].sum()),
        'dTm_effective_single_weight_sum': float(train_df.loc[dtm_effective & single_mutation, 'dTm_weight'].sum()),
        'dTm_effective_multi_weight_sum': float(train_df.loc[dtm_effective & multi_mutation, 'dTm_weight'].sum()),
    })
    print(f'Metrics CSV: {metrics_path}')

    ensure_dir('./weights')
    for ep in range(args.epochs):
        if ep == args.unfreeze_epoch:
            if args.unfreeze_last_n_layers > 0:
                unfrozen_layers, total_layers = unfreeze_last_n_transformer_layers(model, args.unfreeze_last_n_layers)
                print(f'Unfreezing last {unfrozen_layers}/{total_layers} ESM transformer layers')
            else:
                print('Unfreezing full ESM backbone')
                for param in model.sequence_encoder.pre_model.parameters():
                    param.requires_grad = True
            print(f'Trainable parameters after unfreezing: {count_trainable_parameters(model):,}')
            remaining_epochs = max(args.epochs - args.unfreeze_epoch, 1)
            optimizer, scheduler = build_optimizer_and_scheduler(model, args.lr_unfrozen, len(training_loader), remaining_epochs)
            scaler = build_grad_scaler(device, args.precision)

        if ep == args.final_lr_epoch and args.final_lr_epoch > args.unfreeze_epoch:
            print('Switching to final low learning rate stage')
            remaining_epochs = max(args.epochs - args.final_lr_epoch, 1)
            optimizer, scheduler = build_optimizer_and_scheduler(model, args.lr_final, len(training_loader), remaining_epochs)
            scaler = build_grad_scaler(device, args.precision)

        train_losses = train_epoch(model, training_loader, optimizer, scheduler, device, ep, args, scaler)
        append_metrics(metrics_path, {
            'epoch': ep,
            'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'train_loss': train_losses['loss'],
            'train_ddG_supervised_loss': train_losses['ddG_supervised_loss'],
            'train_ddG_symmetry_loss': train_losses['ddG_symmetry_loss'],
            'train_dTm_supervised_loss': train_losses['dTm_supervised_loss'],
            'train_dTm_symmetry_loss': train_losses['dTm_symmetry_loss'],
            'learning_rate': float(optimizer.param_groups[0]['lr']),
        })

    final_checkpoint = './weights/joint_student_ddG_dTm_cross_pseudo_final.pt'
    print(f'Saving final checkpoint to {final_checkpoint}')
    torch.save(
        {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': args.epochs - 1,
            'arch': 'joint_student_shared_esm_task_specific_mutation_encoders',
            'train_data_policy': 'cross pseudo row-level ddG-preserving union',
            'ddg_label_std': args.ddg_label_std,
            'dtm_label_std': args.dtm_label_std,
            'label_scaling': 'outputs_are_in_target_divided_by_std_space',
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
            'resolved_dtm_to_ddg_scale': resolved_dtm_to_ddg_scale,
            'pseudo_consistency_abs_tol': args.pseudo_consistency_abs_tol,
            'pseudo_consistency_rel_tol': args.pseudo_consistency_rel_tol,
        },
        final_checkpoint,
    )


if __name__ == '__main__':
    main()
