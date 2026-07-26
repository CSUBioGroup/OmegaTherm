import argparse
from contextlib import nullcontext
import datetime
import json
import os
import random
import sys
import types
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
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


def setup_run_logging(run_prefix: str):
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    run_name = f'{run_prefix}_{timestamp}'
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


def save_epoch_predictions(path: str, dir_labels, dir_predictions, rev_labels, rev_predictions) -> None:
    dir_df = pd.DataFrame({
        'direction': ['dir'] * len(dir_labels),
        'label': dir_labels,
        'prediction': dir_predictions,
    })
    rev_df = pd.DataFrame({
        'direction': ['rev'] * len(rev_labels),
        'label': rev_labels,
        'prediction': rev_predictions,
    })
    pd.concat([dir_df, rev_df], axis=0, ignore_index=True).to_csv(path, index=False)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def require_columns(df: pd.DataFrame, csv_path: str, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f'{csv_path} is missing required columns: {missing}')


def safe_corr(labels: np.ndarray, predictions: np.ndarray, method: str) -> float:
    finite = np.isfinite(labels) & np.isfinite(predictions)
    labels = labels[finite]
    predictions = predictions[finite]
    if len(labels) < 2:
        return float('nan')
    if method == 'pearson':
        return float(np.corrcoef(labels, predictions)[0, 1])
    return float(pd.Series(labels).corr(pd.Series(predictions), method='spearman'))


def calc_regression_metrics(labels, predictions) -> Dict[str, float]:
    labels_np = np.asarray(labels, dtype=float)
    preds_np = np.asarray(predictions, dtype=float)
    finite = np.isfinite(labels_np) & np.isfinite(preds_np)
    labels_np = labels_np[finite]
    preds_np = preds_np[finite]
    if len(labels_np) == 0:
        return {'n': 0, 'rmse': float('nan'), 'mae': float('nan'), 'pcc': float('nan'), 'scc': float('nan')}
    return {
        'n': int(len(labels_np)),
        'rmse': float(np.sqrt(np.mean((labels_np - preds_np) ** 2))),
        'mae': float(np.mean(np.abs(labels_np - preds_np))),
        'pcc': safe_corr(labels_np, preds_np, 'pearson'),
        'scc': safe_corr(labels_np, preds_np, 'spearman'),
    }


def resolve_dtm_to_ddg_scale(dtm_to_ddg_scale: float, ddg_label_std: float, dtm_label_std: float) -> float:
    if dtm_to_ddg_scale > 0:
        return float(dtm_to_ddg_scale)
    return float(ddg_label_std) / float(dtm_label_std)


def trusted_pseudo_pair(
    ddg_values: pd.Series,
    dtm_values: pd.Series,
    dtm_to_ddg_scale: float,
    abs_tol: float,
    rel_tol: float,
    trust_mode: str,
) -> pd.Series:
    ddg_numeric = pd.to_numeric(ddg_values, errors='coerce')
    dtm_numeric = pd.to_numeric(dtm_values, errors='coerce')
    finite = ddg_numeric.notna() & dtm_numeric.notna()
    same_sign = (ddg_numeric * dtm_numeric) > 0
    if trust_mode == 'same_sign':
        return finite & same_sign

    expected_ddg = dtm_numeric * dtm_to_ddg_scale
    abs_diff = (ddg_numeric - expected_ddg).abs()
    tolerance = abs_tol + rel_tol * np.maximum(ddg_numeric.abs(), expected_ddg.abs())
    close_magnitude = abs_diff <= tolerance
    return finite & same_sign & close_magnitude


def count_mutations(wt_seq, mut_seq) -> int:
    if not isinstance(wt_seq, str) or not isinstance(mut_seq, str):
        return 0
    mismatch_count = sum(wt_aa != mut_aa for wt_aa, mut_aa in zip(wt_seq, mut_seq))
    return mismatch_count + abs(len(wt_seq) - len(mut_seq))


def architecture_prefix(source: str) -> str:
    marker = '\ndef train('
    if marker not in source:
        raise ValueError('Could not find "def train(" marker in architecture script.')
    prefix = source.split(marker, 1)[0]
    kept_lines = []
    for line in prefix.splitlines():
        stripped = line.strip()
        if stripped.startswith('from Bio') or stripped.startswith('import scipy') or stripped.startswith('from scipy'):
            continue
        kept_lines.append(line)
    return '\n'.join(kept_lines) + '\n'


def load_architecture(script_path: str, esm_model, tokenizer, model_name_or_path: str):
    with open(script_path, 'r', encoding='utf-8-sig') as fr:
        source = fr.read()
    namespace = {
        '__file__': os.path.abspath(script_path),
        '__name__': os.path.splitext(os.path.basename(script_path))[0] + '_pseudo_finetune_arch',
    }
    exec(compile(architecture_prefix(source), script_path, 'exec'), namespace)
    namespace['esm_model'] = esm_model
    namespace['tokenizer'] = tokenizer
    namespace['model_name_or_path'] = model_name_or_path
    return namespace


def patch_fullft_contacts(model, contact_source: str) -> None:
    if contact_source == 'cache':
        return

    original_get_esm_features = model.get_esm_features
    warned = {'value': False}

    def get_esm_features(self, token_ids, token_mask, sequences=None):
        if contact_source == 'auto':
            try:
                return original_get_esm_features(token_ids, token_mask, sequences)
            except RuntimeError as exc:
                if 'Missing frozen ESM contact cache' not in str(exc):
                    raise
                if not warned['value']:
                    print('FullFT contact cache missing; falling back to live ESM contact prediction.')
                    warned['value'] = True

        outputs = self.pre_model(
            input_ids=token_ids,
            attention_mask=token_mask,
            output_hidden_states=True,
            output_attentions=True,
        )
        attentions = torch.stack(outputs.attentions, dim=1)
        contact = self.pre_model.contact_head(tokens=token_ids, attentions=attentions)
        contact = contact * ~torch.eye(contact.size(1), device=contact.device).bool()
        seq_lens = torch.clamp(token_mask.long().sum(dim=1) - 2, min=0)
        return outputs.hidden_states[-1], contact, seq_lens

    model.get_esm_features = types.MethodType(get_esm_features, model)


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ('model_state_dict', 'state_dict'):
            if key in checkpoint:
                return checkpoint[key]
    return checkpoint


def strip_module_prefix_if_present(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if state_dict and all(key.startswith('module.') for key in state_dict):
        return {key[len('module.'):]: value for key, value in state_dict.items()}
    return state_dict


def load_pretrained_checkpoint(model, checkpoint_path: str, strict_load: bool) -> None:
    if not checkpoint_path:
        raise ValueError('--pretrained-checkpoint is required.')
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = strip_module_prefix_if_present(extract_state_dict(checkpoint))
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=strict_load)
    if missing_keys or unexpected_keys:
        print(f'Loaded {checkpoint_path} with missing_keys={missing_keys}, unexpected_keys={unexpected_keys}')


def configure_finetune_scope(model, finetune_scope: str) -> None:
    for param in model.parameters():
        param.requires_grad = False
    if finetune_scope == 'head':
        modules = [model.trans_env, model.scorer]
    elif finetune_scope == 'post_esm':
        modules = [model.local_encoder, model.trans_env, model.scorer]
    elif finetune_scope == 'full':
        modules = [model]
    else:
        raise ValueError(f'Unsupported finetune scope: {finetune_scope}')
    for module in modules:
        for param in module.parameters():
            param.requires_grad = True


def trainable_parameter_count(model) -> int:
    return int(sum(param.numel() for param in model.parameters() if param.requires_grad))


def get_autocast_context(device: str, use_bf16: bool):
    if str(device).startswith('cuda') and use_bf16:
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    return nullcontext()


def prepare_training_frame(
    csv_path: str,
    task: str,
    true_col: str,
    pseudo_col: str,
    companion_col: str,
    target_label_col: str,
    default_temp: float,
    dtm_to_ddg_scale: float,
    abs_tol: float,
    rel_tol: float,
    trust_mode: str,
    true_label_weight: float,
    pseudo_label_weight: float,
    pseudo_task_weight: float,
    pseudo_source_weight: float,
    true_single_weight: float,
    true_multi_weight: float,
    pseudo_single_weight: float,
    pseudo_multi_weight: float,
) -> Tuple[pd.DataFrame, Dict]:
    df = pd.read_csv(csv_path)
    require_columns(df, csv_path, ['wt_seq', 'mut_seq', 'pH'])
    has_true_col = true_col in df.columns
    has_pseudo_col = pseudo_col in df.columns
    if not has_true_col and not has_pseudo_col:
        raise ValueError(f'{csv_path} must contain at least one of {true_col!r} or {pseudo_col!r}.')
    if 'temp' not in df.columns:
        df['temp'] = default_temp
    df['pH'] = pd.to_numeric(df['pH'], errors='coerce').fillna(7.0)
    df['temp'] = pd.to_numeric(df['temp'], errors='coerce').fillna(default_temp)
    true_values = pd.to_numeric(df[true_col], errors='coerce') if has_true_col else pd.Series(np.nan, index=df.index)
    pseudo_values = pd.to_numeric(df[pseudo_col], errors='coerce') if has_pseudo_col else pd.Series(np.nan, index=df.index)
    companion_values = pd.to_numeric(df[companion_col], errors='coerce') if companion_col in df.columns else pd.Series(np.nan, index=df.index)
    use_true = true_values.notna()
    pseudo_candidate = (~use_true) & pseudo_values.notna()
    if task == 'ddG':
        pseudo_trusted = pseudo_candidate & trusted_pseudo_pair(
            pseudo_values,
            companion_values,
            dtm_to_ddg_scale,
            abs_tol,
            rel_tol,
            trust_mode,
        )
    elif task == 'dTm':
        pseudo_trusted = pseudo_candidate & trusted_pseudo_pair(
            companion_values,
            pseudo_values,
            dtm_to_ddg_scale,
            abs_tol,
            rel_tol,
            trust_mode,
        )
    else:
        raise ValueError(f'Unsupported task: {task}')
    use_pseudo = pseudo_trusted
    keep = use_true | use_pseudo
    df = df.loc[keep].copy().reset_index(drop=True)
    df[target_label_col] = true_values.loc[keep].where(use_true.loc[keep], pseudo_values.loc[keep]).astype(float).reset_index(drop=True)
    df['label_source'] = np.where(use_true.loc[keep].to_numpy(), true_col, pseudo_col)
    df['is_pseudo_label'] = (df['label_source'] == pseudo_col).astype(int)
    df['mutation_count'] = df.apply(lambda row: count_mutations(row['wt_seq'], row['mut_seq']), axis=1).astype(int)
    df['mutation_type'] = np.where(df['mutation_count'].eq(1), 'single', 'multi')
    true_type_weight = np.where(df['mutation_count'].eq(1), float(true_single_weight), float(true_multi_weight))
    pseudo_type_weight = np.where(df['mutation_count'].eq(1), float(pseudo_single_weight), float(pseudo_multi_weight))
    df['sample_weight'] = np.where(
        df['is_pseudo_label'].eq(1),
        float(pseudo_label_weight) * float(pseudo_task_weight) * float(pseudo_source_weight) * pseudo_type_weight,
        float(true_label_weight) * true_type_weight,
    ).astype(float)
    return df, {
        'path': csv_path,
        'rows_total': int(len(use_true)),
        'rows_used': int(keep.sum()),
        'true_label_rows': int((use_true & keep).sum()),
        'pseudo_label_candidates': int(pseudo_candidate.sum()),
        'pseudo_label_rows': int((use_pseudo & keep).sum()),
        'pseudo_label_removed_by_trust_filter': int((pseudo_candidate & ~pseudo_trusted).sum()),
        'dropped_no_label_rows': int((~keep).sum()),
        'true_col': true_col if has_true_col else '',
        'pseudo_col': pseudo_col if has_pseudo_col else '',
        'companion_col': companion_col if companion_col in df.columns else '',
        'pseudo_trust_mode': trust_mode,
        'dtm_to_ddg_scale': dtm_to_ddg_scale,
        'pseudo_consistency_abs_tol': abs_tol,
        'pseudo_consistency_rel_tol': rel_tol,
        'true_label_weight': true_label_weight,
        'pseudo_label_weight': pseudo_label_weight,
        'pseudo_task_weight': pseudo_task_weight,
        'pseudo_source_weight': pseudo_source_weight,
        'true_single_weight': true_single_weight,
        'true_multi_weight': true_multi_weight,
        'pseudo_single_weight': pseudo_single_weight,
        'pseudo_multi_weight': pseudo_multi_weight,
        'sample_weight_sum': float(df['sample_weight'].sum()),
        'true_sample_weight_sum': float(df.loc[df['is_pseudo_label'].eq(0), 'sample_weight'].sum()),
        'pseudo_sample_weight_sum': float(df.loc[df['is_pseudo_label'].eq(1), 'sample_weight'].sum()),
    }


def prepare_eval_frame(csv_path: str, label_col: str, default_temp: float) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    require_columns(df, csv_path, ['wt_seq', 'mut_seq', 'pH', label_col])
    if 'temp' not in df.columns:
        df['temp'] = default_temp
    df['pH'] = pd.to_numeric(df['pH'], errors='coerce').fillna(7.0)
    df['temp'] = pd.to_numeric(df['temp'], errors='coerce').fillna(default_temp)
    df[label_col] = pd.to_numeric(df[label_col], errors='coerce')
    df = df.dropna(subset=['wt_seq', 'mut_seq', label_col]).reset_index(drop=True)
    df['sample_weight'] = 1.0
    return df


class FullFTPseudoDataset(TensorDataset):
    def __init__(self, df: pd.DataFrame, tokenizer, label_col: str, max_length: int = 1022):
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
        pH = torch.clamp(torch.tensor(float(row['pH'])).float(), 0, 11)
        temp = torch.clamp(torch.tensor(float(row['temp'])).float() / 10, 0, 12)
        sample_weight = row['sample_weight'] if 'sample_weight' in row and pd.notna(row['sample_weight']) else 1.0
        return (
            wt_ids,
            wt_mask,
            mut_ids,
            mut_mask,
            pos,
            torch.FloatTensor([pH]),
            torch.FloatTensor([temp]),
            torch.FloatTensor([float(row[self.label_col])]),
            torch.FloatTensor([float(sample_weight)]),
            wt_seq,
            mut_seq,
        )

    def __len__(self) -> int:
        return len(self.df)


def collate_fullft_pseudo(batch):
    wt_input_ids = [item[0] for item in batch]
    wt_attention_mask = [item[1] for item in batch]
    mut_input_ids = [item[2] for item in batch]
    mut_attention_mask = [item[3] for item in batch]
    pos = torch.nn.utils.rnn.pad_sequence([item[4] for item in batch], batch_first=True, padding_value=-1)
    pH = torch.stack([item[5] for item in batch])
    temp = torch.stack([item[6] for item in batch])
    labels = torch.stack([item[7] for item in batch])
    sample_weight = torch.stack([item[8] for item in batch])
    wt_sequences = [item[9] for item in batch]
    mut_sequences = [item[10] for item in batch]
    wt_input_ids = torch.nn.utils.rnn.pad_sequence(wt_input_ids, batch_first=True, padding_value=1)
    wt_attention_mask = torch.nn.utils.rnn.pad_sequence(wt_attention_mask, batch_first=True, padding_value=0)
    mut_input_ids = torch.nn.utils.rnn.pad_sequence(mut_input_ids, batch_first=True, padding_value=1)
    mut_attention_mask = torch.nn.utils.rnn.pad_sequence(mut_attention_mask, batch_first=True, padding_value=0)
    return wt_input_ids, wt_attention_mask, mut_input_ids, mut_attention_mask, pos, pH, temp, labels, sample_weight, wt_sequences, mut_sequences


def make_loader(namespace: Dict, df: pd.DataFrame, label_col: str, batch_size: int, num_workers: int, shuffle: bool):
    dataset = FullFTPseudoDataset(df.reset_index(drop=True), tokenizer=namespace['tokenizer'], label_col=label_col)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collate_fullft_pseudo,
        shuffle=shuffle,
    )


def weighted_smooth_l1_loss(pred: torch.Tensor, target: torch.Tensor, sample_weight: torch.Tensor) -> torch.Tensor:
    active_count = sample_weight.gt(0).float().sum()
    if float(active_count.detach().cpu()) <= 0.0:
        return pred.sum() * 0.0
    loss = torch.nn.functional.smooth_l1_loss(pred, target, reduction='none')
    return (loss * sample_weight).sum() / torch.clamp(active_count, min=1e-8)


def train_one_epoch(model, loader, optimizer, device: str, use_bf16: bool, max_grad_norm: float, epoch: int) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    steps = 0
    for batch in tqdm(loader, total=len(loader), leave=False, desc=f'train epoch {epoch}'):
        input_ids1, input_mask1, input_ids2, input_mask2, pos, pH, temp, labels, sample_weight, wt_sequences, mut_sequences = batch
        input_ids1 = input_ids1.to(device)
        input_mask1 = input_mask1.to(device)
        input_ids2 = input_ids2.to(device)
        input_mask2 = input_mask2.to(device)
        pos = pos.to(device)
        pH = pH.to(device)
        temp = temp.to(device)
        labels = labels.to(device)
        sample_weight = sample_weight.to(device)

        optimizer.zero_grad(set_to_none=True)
        with get_autocast_context(device, use_bf16):
            logits = model(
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
            loss = weighted_smooth_l1_loss(logits, labels, sample_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            parameters=[param for param in model.parameters() if param.requires_grad],
            max_norm=max_grad_norm,
        )
        optimizer.step()
        total_loss += float(loss.item())
        steps += 1
    return {'train_loss': total_loss / max(steps, 1)}


def evaluate(model, loader, device: str, use_bf16: bool) -> Dict:
    model.eval()
    eval_loss = 0.0
    steps = 0
    dir_labels, dir_predictions = [], []
    rev_labels, rev_predictions = [], []

    with torch.no_grad():
        for reverse in (False, True):
            for batch in tqdm(loader, total=len(loader), leave=False, desc='eval rev' if reverse else 'eval dir'):
                input_ids1, input_mask1, input_ids2, input_mask2, pos, pH, temp, labels, sample_weight, wt_sequences, mut_sequences = batch
                input_ids1 = input_ids1.to(device)
                input_mask1 = input_mask1.to(device)
                input_ids2 = input_ids2.to(device)
                input_mask2 = input_mask2.to(device)
                pos = pos.to(device)
                pH = pH.to(device)
                temp = temp.to(device)
                labels = labels.to(device)
                sample_weight = sample_weight.to(device)

                if reverse:
                    model_inputs = (input_ids2, input_mask2, input_ids1, input_mask1)
                    seqs1, seqs2 = mut_sequences, wt_sequences
                    target = -labels
                else:
                    model_inputs = (input_ids1, input_mask1, input_ids2, input_mask2)
                    seqs1, seqs2 = wt_sequences, mut_sequences
                    target = labels

                with get_autocast_context(device, use_bf16):
                    logits = model(*model_inputs, pos=pos, pH=pH, Temp=temp, seqs1=seqs1, seqs2=seqs2)
                    loss = weighted_smooth_l1_loss(logits, target, sample_weight)

                eval_loss += float(loss.item())
                steps += 1
                if reverse:
                    rev_labels.extend(target.detach().cpu().view(-1).tolist())
                    rev_predictions.extend(logits.detach().cpu().view(-1).tolist())
                else:
                    dir_labels.extend(target.detach().cpu().view(-1).tolist())
                    dir_predictions.extend(logits.detach().cpu().view(-1).tolist())

    labels_all = dir_labels + rev_labels
    predictions_all = dir_predictions + rev_predictions
    return {
        'valid_loss': eval_loss / max(steps, 1),
        'dir_labels': dir_labels,
        'dir_predictions': dir_predictions,
        'rev_labels': rev_labels,
        'rev_predictions': rev_predictions,
        'dir_metrics': calc_regression_metrics(dir_labels, dir_predictions),
        'rev_metrics': calc_regression_metrics(rev_labels, rev_predictions),
        'all_metrics': calc_regression_metrics(labels_all, predictions_all),
    }


def metric_value(eval_result: Dict, selection_metric: str) -> float:
    if selection_metric.startswith('dir_'):
        return float(eval_result['dir_metrics'][selection_metric.replace('dir_', '')])
    if selection_metric.startswith('rev_'):
        return float(eval_result['rev_metrics'][selection_metric.replace('rev_', '')])
    if selection_metric.startswith('all_'):
        return float(eval_result['all_metrics'][selection_metric.replace('all_', '')])
    raise ValueError(f'Unsupported selection metric: {selection_metric}')


def higher_is_better(selection_metric: str) -> bool:
    return selection_metric.endswith('_scc') or selection_metric.endswith('_pcc')


def save_checkpoint(model, optimizer, path: str, config: Dict) -> None:
    ensure_dir(os.path.dirname(path))
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config,
    }, path)


def build_parser(task_defaults: Dict) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=task_defaults['description'])
    parser.add_argument('--model-name-or-path', default='./weights/esm2_t33_650M_UR50D/')
    parser.add_argument('--pretrained-checkpoint', default=task_defaults.get('pretrained_checkpoint', ''), help='Trained FullFT checkpoint to load before pseudo fine-tuning')
    parser.add_argument('--train-csv', nargs='+', default=task_defaults['train_csv'], help='Train CSV(s); true labels are used first, pseudo labels fill missing target labels')
    parser.add_argument('--true-col', default=task_defaults['target_col'], help='True target-label column in train CSV(s)')
    parser.add_argument('--pseudo-col', default=task_defaults['pseudo_col'], help='Pseudo target-label column in train CSV(s)')
    parser.add_argument('--companion-col', default=task_defaults['companion_col'], help='Opposite-task true-label column used to trust-filter pseudo labels')
    parser.add_argument('--pseudo-trust-mode', choices=['same_sign', 'same_sign_and_magnitude'], default='same_sign_and_magnitude')
    parser.add_argument('--true-label-weight', '--true-ddg-weight', '--true-dtm-weight', dest='true_label_weight', type=float, default=task_defaults.get('true_label_weight', 1.0), help='Base loss weight for true target labels')
    parser.add_argument('--pseudo-label-weight', type=float, default=task_defaults.get('pseudo_label_weight', 1.0), help='Global base loss weight for pseudo target labels')
    parser.add_argument('--pseudo-task-weight', '--pseudo-ddg-weight', '--pseudo-dtm-weight', dest='pseudo_task_weight', type=float, default=task_defaults.get('pseudo_task_weight', 1.0), help='Target-task multiplier for pseudo labels')
    parser.add_argument('--pseudo-source-weight', '--ddg-train-pseudo-dtm-weight', '--dtm-train-pseudo-ddg-weight', dest='pseudo_source_weight', type=float, default=task_defaults.get('pseudo_source_weight', 1.0), help='Source-specific multiplier for cross-task pseudo labels in this script')
    parser.add_argument('--true-single-weight', type=float, default=task_defaults.get('true_single_weight', 1.0), help='Single-mutation multiplier for true labels')
    parser.add_argument('--true-multi-weight', type=float, default=task_defaults.get('true_multi_weight', 1.0), help='Multi-mutation multiplier for true labels')
    parser.add_argument('--pseudo-single-weight', type=float, default=task_defaults.get('pseudo_single_weight', 1.0), help='Single-mutation multiplier for pseudo labels')
    parser.add_argument('--pseudo-multi-weight', type=float, default=task_defaults.get('pseudo_multi_weight', 1.0), help='Multi-mutation multiplier for pseudo labels')
    parser.add_argument('--ddg-label-std', type=float, default=2.15)
    parser.add_argument('--dtm-label-std', type=float, default=8.31)
    parser.add_argument('--dtm-to-ddg-scale', type=float, default=0.0, help='Scale in dTm * scale ~= ddG; <=0 uses ddg-label-std / dtm-label-std')
    parser.add_argument('--pseudo-consistency-abs-tol', type=float, default=0.5)
    parser.add_argument('--pseudo-consistency-rel-tol', type=float, default=0.25)
    parser.add_argument('--eval-csv', nargs='+', default=task_defaults['eval_csv'], help='True-label evaluation CSV(s)')
    parser.add_argument('--epochs', type=int, default=task_defaults.get('epochs', 3))
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--eval-batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--lr', type=float, default=task_defaults['lr'])
    parser.add_argument('--weight-decay', type=float, default=0.0)
    parser.add_argument('--max-grad-norm', type=float, default=0.1)
    parser.add_argument('--finetune-scope', choices=['head', 'post_esm', 'full'], default='full')
    parser.add_argument('--fullft-contact-source', choices=['auto', 'cache', 'live'], default='auto')
    parser.add_argument('--selection-metric', default=task_defaults['selection_metric'], choices=['dir_scc', 'dir_pcc', 'all_scc', 'all_pcc', 'dir_rmse', 'all_rmse'])
    parser.add_argument('--keep-topk', type=int, default=3)
    parser.add_argument('--checkpoint-dir', default='./weights')
    parser.add_argument('--output-prefix', default=task_defaults['output_prefix'])
    parser.add_argument('--seed', type=int, default=77)
    parser.add_argument('--bf16', action='store_true', help='Use bf16 autocast on CUDA')
    parser.add_argument('--gradient-checkpointing', action='store_true', default=True)
    parser.add_argument('--no-gradient-checkpointing', dest='gradient_checkpointing', action='store_false')
    parser.set_defaults(strict_load=True)
    parser.add_argument('--strict-load', dest='strict_load', action='store_true')
    parser.add_argument('--non-strict-load', dest='strict_load', action='store_false')
    return parser


def run(task_defaults: Dict) -> None:
    parser = build_parser(task_defaults)
    args = parser.parse_args()
    if args.epochs <= 0:
        raise ValueError('--epochs must be positive.')
    if args.lr <= 0:
        raise ValueError('--lr must be positive.')
    if args.pseudo_consistency_abs_tol < 0 or args.pseudo_consistency_rel_tol < 0:
        raise ValueError('--pseudo-consistency-abs-tol and --pseudo-consistency-rel-tol must be non-negative.')
    weight_args = {
        'true_label_weight': args.true_label_weight,
        'pseudo_label_weight': args.pseudo_label_weight,
        'pseudo_task_weight': args.pseudo_task_weight,
        'pseudo_source_weight': args.pseudo_source_weight,
        'true_single_weight': args.true_single_weight,
        'true_multi_weight': args.true_multi_weight,
        'pseudo_single_weight': args.pseudo_single_weight,
        'pseudo_multi_weight': args.pseudo_multi_weight,
    }
    negative_weight_args = {name: value for name, value in weight_args.items() if value < 0}
    if negative_weight_args:
        raise ValueError(f'Loss/sample weights must be non-negative: {negative_weight_args}')
    resolved_dtm_to_ddg_scale = resolve_dtm_to_ddg_scale(args.dtm_to_ddg_scale, args.ddg_label_std, args.dtm_label_std)

    set_random_seed(args.seed)
    run_name, run_dir, console_log_path = setup_run_logging(task_defaults['run_prefix'])
    metrics_path = os.path.join(run_dir, 'metrics.csv')
    config_path = os.path.join(run_dir, 'config.json')

    print(f'Run directory: {run_dir}')
    print(f'Console log: {console_log_path}')
    print(f'Metrics CSV: {metrics_path}')
    print(f'Loading architecture: {task_defaults["architecture_script"]}')
    print(f'Loading pretrained checkpoint: {args.pretrained_checkpoint}')
    print(f'Train CSVs: {args.train_csv}; true_col={args.true_col}; pseudo_col={args.pseudo_col}; companion_col={args.companion_col}')
    print(
        f'Pseudo trust filter: {args.pseudo_trust_mode}, '
        f'dTm_to_ddG_scale={resolved_dtm_to_ddg_scale:.6f}, '
        f'abs_tol={args.pseudo_consistency_abs_tol}, rel_tol={args.pseudo_consistency_rel_tol}'
    )
    print(
        'Loss weights: '
        f'true={args.true_label_weight}, pseudo_global={args.pseudo_label_weight}, '
        f'pseudo_task={args.pseudo_task_weight}, '
        f'pseudo_source={args.pseudo_source_weight}, '
        f'true_single/multi={args.true_single_weight}/{args.true_multi_weight}, '
        f'pseudo_single/multi={args.pseudo_single_weight}/{args.pseudo_multi_weight}'
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    esm_model = AutoModel.from_pretrained(args.model_name_or_path)
    if args.gradient_checkpointing:
        try:
            esm_model.gradient_checkpointing_enable()
        except AttributeError:
            pass
    esm_model.to(args.device)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    architecture_path = os.path.join(script_dir, task_defaults['architecture_script'])
    namespace = load_architecture(architecture_path, esm_model, tokenizer, args.model_name_or_path)
    model = namespace['ESM_FTModel']()
    patch_fullft_contacts(model, args.fullft_contact_source)
    load_pretrained_checkpoint(model, args.pretrained_checkpoint, args.strict_load)
    configure_finetune_scope(model, args.finetune_scope)
    model.to(args.device)

    train_parts = []
    train_csv_info = []
    for train_csv in args.train_csv:
        part, info = prepare_training_frame(
            train_csv,
            task_defaults['task'],
            args.true_col,
            args.pseudo_col,
            args.companion_col,
            task_defaults['target_col'],
            task_defaults['default_temp'],
            resolved_dtm_to_ddg_scale,
            args.pseudo_consistency_abs_tol,
            args.pseudo_consistency_rel_tol,
            args.pseudo_trust_mode,
            args.true_label_weight,
            args.pseudo_label_weight,
            args.pseudo_task_weight,
            args.pseudo_source_weight,
            args.true_single_weight,
            args.true_multi_weight,
            args.pseudo_single_weight,
            args.pseudo_multi_weight,
        )
        train_parts.append(part)
        train_csv_info.append(info)
        print(
            f'Train samples from {train_csv}: used={info["rows_used"]}, '
            f'true={info["true_label_rows"]}, pseudo={info["pseudo_label_rows"]}/'
            f'{info["pseudo_label_candidates"]} candidates, '
            f'filtered_pseudo={info["pseudo_label_removed_by_trust_filter"]}, '
            f'dropped={info["dropped_no_label_rows"]}'
        )
    train_df = pd.concat(train_parts, axis=0, ignore_index=True)
    print(
        f'Total train samples: {len(train_df)}, '
        f'true_weight_sum={float(train_df.loc[train_df["is_pseudo_label"].eq(0), "sample_weight"].sum()):.6f}, '
        f'pseudo_weight_sum={float(train_df.loc[train_df["is_pseudo_label"].eq(1), "sample_weight"].sum()):.6f}'
    )
    train_loader = make_loader(namespace, train_df, task_defaults['target_col'], args.batch_size, args.num_workers, shuffle=True)

    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
    use_bf16 = bool(args.bf16 and str(args.device).startswith('cuda'))

    config = {
        'script': task_defaults['script_name'],
        'run_name': run_name,
        'console_log_path': console_log_path,
        'architecture_script': task_defaults['architecture_script'],
        'task': task_defaults['task'],
        'model_name_or_path': args.model_name_or_path,
        'pretrained_checkpoint': args.pretrained_checkpoint,
        'strict_load': args.strict_load,
        'train_csv': args.train_csv,
        'train_csv_info': train_csv_info,
        'true_col': args.true_col,
        'pseudo_col': args.pseudo_col,
        'companion_col': args.companion_col,
        'target_col': task_defaults['target_col'],
        'train_data_policy': 'Concatenate train CSVs; use true target labels first, and use pseudo target labels only where true labels are missing and pass the opposite-task trust filter.',
        'loss_weight_policy': 'sample_weight = true/pseudo base weight * source weight for pseudo labels * single/multi mutation multiplier; weighted smooth_l1_loss uses sum(loss * sample_weight) / count(sample_weight > 0).',
        'true_label_weight': args.true_label_weight,
        'pseudo_label_weight': args.pseudo_label_weight,
        'pseudo_task_weight': args.pseudo_task_weight,
        'pseudo_source_weight': args.pseudo_source_weight,
        'true_single_weight': args.true_single_weight,
        'true_multi_weight': args.true_multi_weight,
        'pseudo_single_weight': args.pseudo_single_weight,
        'pseudo_multi_weight': args.pseudo_multi_weight,
        'pseudo_trust_mode': args.pseudo_trust_mode,
        'ddg_label_std': args.ddg_label_std,
        'dtm_label_std': args.dtm_label_std,
        'dtm_to_ddg_scale': resolved_dtm_to_ddg_scale,
        'pseudo_consistency_abs_tol': args.pseudo_consistency_abs_tol,
        'pseudo_consistency_rel_tol': args.pseudo_consistency_rel_tol,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'num_workers': args.num_workers,
        'device': args.device,
        'lr': args.lr,
        'weight_decay': args.weight_decay,
        'max_grad_norm': args.max_grad_norm,
        'finetune_scope': args.finetune_scope,
        'fullft_contact_source': args.fullft_contact_source,
        'gradient_checkpointing': args.gradient_checkpointing,
        'use_bf16': use_bf16,
        'checkpoint_dir': args.checkpoint_dir,
        'output_prefix': args.output_prefix,
        'seed': args.seed,
        'train_size': len(train_df),
        'trainable_parameters': trainable_parameter_count(model),
        'loss': 'smooth_l1_loss',
        'scheduler': 'StepLR(step_size=1,gamma=0.8)',
    }
    save_json(config_path, config)

    print(f'Train samples: {len(train_df)}')
    print(f'Trainable parameters: {config["trainable_parameters"]}')
    print(f'use_bf16 = {use_bf16}')

    for epoch in range(args.epochs):
        train_result = train_one_epoch(model, train_loader, optimizer, args.device, use_bf16, args.max_grad_norm, epoch)
        row = {
            'epoch': epoch,
            'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'learning_rate': float(optimizer.param_groups[0]['lr']),
            'train_loss': train_result['train_loss'],
        }
        append_metrics(metrics_path, row)
        print(f'Epoch {epoch}: train_loss={train_result["train_loss"]:.6f}')
        scheduler.step()

    final_checkpoint = os.path.join(args.checkpoint_dir, f'{args.output_prefix}_final.pt')
    save_checkpoint(model, optimizer, final_checkpoint, {**config, 'epoch': args.epochs - 1})
    print(f'Saved final checkpoint: {final_checkpoint}')
