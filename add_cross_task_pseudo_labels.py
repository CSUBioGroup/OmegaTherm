import argparse
from contextlib import nullcontext
import os
import random
import types
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer


DEFAULT_DDG_TRAIN = './dataset/multi_muts/processed/mmseqs25_split_ddG_single_guard/ddG_train_single_plus_multi_mmseqs25.csv'
DEFAULT_DTM_TRAIN = './dataset/multi_muts/processed/mmseqs25_split_dTm_single_guard/dTm_train_single_plus_multi_mmseqs25.csv'


SERIES = {
    'ddG': [
        {
            'name': 'ddG_light_plm',
            'script': 'ddG_light_plm.py',
            'patterns': [
                'single_ddG_light_plm_NB30_final.pt',
                'single_ddG_light_plm_NB30_{i}_topk30.pt',
                'single_ddG_light_plm_NB30_{i}_top30.pt',
                'ddG_light_plm_NB30_{i}_topk30.pt',
                'ddG_light_plm_NB30_{i}_top30.pt',
            ],
            'max_length': 600,
            'needs_temp': True,
            'kind': 'nb_dir',
        },
        {
            'name': 'ddG_LocalTransformer_AntiSym_rank_FullFT',
            'script': 'ddG_LocalTransformer_AntiSym_rank_FullFT.py',
            'patterns': [
                'single_ddG_LocalTransformer_AntiSym_rank_FullFT_final.pt',
                'single_ddG_LocalTransformer_AntiSym_rank_FullFT_{i}_topk20.pt',
                'single_ddG_LocalTransformer_AntiSym_rank_FullFT_{i}_top20.pt',
            ],
            'max_length': 600,
            'needs_temp': True,
            'kind': 'fullft',
        },
    ],
    'dTm': [
        {
            'name': 'dTm_light_plm',
            'script': 'dTm_light_plm.py',
            'patterns': [
                'dTm_light_plm_NB30_final.pt',
                'dTm_light_plm_NB30_{i}_topk30.pt',
                'dTm_light_plm_NB30_{i}_top30.pt',
                'single_dTm_light_plm_NB30_{i}_topk30.pt',
                'single_dTm_light_plm_NB30_{i}_top30.pt',
            ],
            'max_length': 1022,
            'needs_temp': False,
            'kind': 'nb_dir',
        },
        {
            'name': 'dTm_LocalTransformer_AntiSym_rank_FullFT',
            'script': 'dTm_LocalTransformer_AntiSym_rank_FullFT.py',
            'patterns': [
                'single_dTm_LocalTransformer_AntiSym_rank_FullFT_final.pt',
                'single_dTm_LocalTransformer_AntiSym_rank_FullFT_{i}_topk20.pt',
                'single_dTm_LocalTransformer_AntiSym_rank_FullFT_{i}_top20.pt',
            ],
            'max_length': 600,
            'needs_temp': True,
            'kind': 'fullft',
        },
    ],
}


EXPLICIT_WEIGHT_ARG = {
    ('ddG', 'ddG_light_plm'): 'ddg_light_plm_weights',
    ('ddG', 'ddG_LocalTransformer_AntiSym_rank_FullFT'): 'ddg_fullft_weights',
    ('dTm', 'dTm_light_plm'): 'dtm_light_plm_weights',
    ('dTm', 'dTm_LocalTransformer_AntiSym_rank_FullFT'): 'dtm_fullft_weights',
}


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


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


def require_columns(df: pd.DataFrame, csv_path: str, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f'{csv_path} is missing required columns: {missing}')


def prepare_frame(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    require_columns(df, csv_path, ['wt_seq', 'mut_seq'])
    if 'pH' not in df.columns:
        df['pH'] = 7.0
    if 'temp' not in df.columns:
        df['temp'] = 25.0
    df['pH'] = pd.to_numeric(df['pH'], errors='coerce').fillna(7.0)
    df['temp'] = pd.to_numeric(df['temp'], errors='coerce').fillna(25.0)
    df['wt_seq'] = df['wt_seq'].astype(str)
    df['mut_seq'] = df['mut_seq'].astype(str)
    return df.reset_index(drop=True)


class PseudoProteinDataset(TensorDataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.token_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        unique_sequences = pd.concat([self.df['wt_seq'], self.df['mut_seq']]).unique()
        for sequence in unique_sequences:
            tokens = self.tokenizer.encode_plus(
                str(sequence),
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors='pt',
            )
            self.token_cache[str(sequence)] = (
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
        return (
            int(idx),
            wt_ids,
            wt_mask,
            mut_ids,
            mut_mask,
            pos,
            torch.FloatTensor([pH]),
            torch.FloatTensor([temp]),
            wt_seq,
            mut_seq,
        )

    def __len__(self) -> int:
        return len(self.df)


def collate_pseudo(batch, pad_token_id: int, attention_mask_padding_value: int):
    row_indices = torch.tensor([item[0] for item in batch], dtype=torch.long)
    wt_ids = torch.nn.utils.rnn.pad_sequence([item[1] for item in batch], batch_first=True, padding_value=pad_token_id)
    wt_mask = torch.nn.utils.rnn.pad_sequence([item[2] for item in batch], batch_first=True, padding_value=attention_mask_padding_value)
    mut_ids = torch.nn.utils.rnn.pad_sequence([item[3] for item in batch], batch_first=True, padding_value=pad_token_id)
    mut_mask = torch.nn.utils.rnn.pad_sequence([item[4] for item in batch], batch_first=True, padding_value=attention_mask_padding_value)
    pos = torch.nn.utils.rnn.pad_sequence([item[5] for item in batch], batch_first=True, padding_value=-1)
    pH = torch.stack([item[6] for item in batch])
    temp = torch.stack([item[7] for item in batch])
    wt_seqs = [item[8] for item in batch]
    mut_seqs = [item[9] for item in batch]
    return row_indices, wt_ids, wt_mask, mut_ids, mut_mask, pos, pH, temp, wt_seqs, mut_seqs


def make_loader(df: pd.DataFrame, tokenizer, max_length: int, batch_size: int, num_workers: int, attention_mask_padding_value: int):
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1

    def collate(batch):
        return collate_pseudo(batch, pad_token_id, attention_mask_padding_value)

    return DataLoader(
        PseudoProteinDataset(df, tokenizer, max_length),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate,
    )


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ['model_state_dict', 'state_dict']:
            if key in checkpoint:
                return checkpoint[key]
    return checkpoint


def strip_module_prefix_if_present(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if state_dict and all(key.startswith('module.') for key in state_dict):
        return {key[len('module.'):]: value for key, value in state_dict.items()}
    return state_dict


def load_checkpoint_state(model: torch.nn.Module, checkpoint_path: str, strict_load: bool) -> None:
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = strip_module_prefix_if_present(extract_state_dict(checkpoint))
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=strict_load)
    if missing_keys or unexpected_keys:
        print(f'Loaded {checkpoint_path} with missing_keys={missing_keys}, unexpected_keys={unexpected_keys}')


def resolve_weight_paths(
    weights_dir: str,
    patterns: Sequence[str],
    explicit_paths: Optional[List[str]],
    checkpoint_count: int,
    series_name: str,
) -> List[str]:
    if explicit_paths:
        paths = explicit_paths
    else:
        paths = []
        for i in range(checkpoint_count):
            selected = None
            for pattern in patterns:
                candidate = pattern.format(i=i)
                if not os.path.isabs(candidate):
                    candidate = os.path.join(weights_dir, candidate)
                if os.path.exists(candidate):
                    selected = candidate
                    break
            if selected is None:
                selected = os.path.join(weights_dir, patterns[0].format(i=i))
            paths.append(selected)

    missing = [path for path in paths if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(f'Missing checkpoint(s) for {series_name}: {missing}')
    return paths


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
        '__name__': os.path.splitext(os.path.basename(script_path))[0] + '_pseudo_arch',
    }
    exec(compile(architecture_prefix(source), script_path, 'exec'), namespace)
    namespace['esm_model'] = esm_model
    namespace['tokenizer'] = tokenizer
    namespace['model_name_or_path'] = model_name_or_path
    return namespace


def patch_fullft_contacts(model, contact_source: str):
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


def build_model(spec: Dict, script_dir: str, esm_model, tokenizer, model_name_or_path: str, fullft_contact_source: str):
    script_path = os.path.join(script_dir, spec['script'])
    namespace = load_architecture(script_path, esm_model, tokenizer, model_name_or_path)
    model = namespace['ESM_FTModel']()
    if spec['kind'] == 'fullft':
        patch_fullft_contacts(model, fullft_contact_source)
    return model


def predict_model(model, loader: DataLoader, spec: Dict, device: str, precision: str) -> np.ndarray:
    predictions = np.full(len(loader.dataset), np.nan, dtype=float)
    model.to(device)
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, total=len(loader), leave=False, desc=f"predict {spec['name']}"):
            row_indices, wt_ids, wt_mask, mut_ids, mut_mask, pos, pH, temp, wt_seqs, mut_seqs = batch
            wt_ids = wt_ids.to(device)
            wt_mask = wt_mask.to(device)
            mut_ids = mut_ids.to(device)
            mut_mask = mut_mask.to(device)
            pos = pos.to(device)
            pH = pH.to(device)
            temp = temp.to(device)
            with get_autocast_context(device, precision):
                if spec['kind'] == 'fullft':
                    logits = model(wt_ids, wt_mask, mut_ids, mut_mask, pos=pos, pH=pH, Temp=temp, seqs1=wt_seqs, seqs2=mut_seqs)
                elif spec['needs_temp']:
                    logits = model(wt_ids, wt_mask, mut_ids, mut_mask, pos=pos, pH=pH, Temp=temp)
                else:
                    logits = model(wt_ids, wt_mask, mut_ids, mut_mask, pos=pos, pH=pH)
            predictions[row_indices.numpy()] = logits.detach().cpu().view(-1).numpy()
    return predictions


def add_task_pseudo_labels(
    df: pd.DataFrame,
    task: str,
    args,
    tokenizer,
    esm_model,
    script_dir: str,
) -> pd.DataFrame:
    output_df = df.copy()
    member_predictions = []

    for spec in SERIES[task]:
        explicit_arg = EXPLICIT_WEIGHT_ARG[(task, spec['name'])]
        explicit_paths = getattr(args, explicit_arg)
        paths = resolve_weight_paths(
            args.weights_dir,
            spec['patterns'],
            explicit_paths,
            args.checkpoint_count,
            spec['name'],
        )
        loader = make_loader(
            df,
            tokenizer,
            spec['max_length'],
            args.batch_size,
            args.num_workers,
            attention_mask_padding_value=0,
        )
        for ckpt_idx, checkpoint_path in enumerate(paths):
            print(f'[{task}:{spec["name"]}] loading checkpoint {ckpt_idx}: {checkpoint_path}')
            model = build_model(spec, script_dir, esm_model, tokenizer, args.model_name_or_path, args.fullft_contact_source)
            load_checkpoint_state(model, checkpoint_path, strict_load=args.strict_load)
            preds = predict_model(model, loader, spec, args.device, args.precision)
            col = f'{task}_pseudo_{spec["name"]}_ckpt{ckpt_idx}_dir'
            output_df[col] = preds
            output_df[f'{col[:-4]}_rev'] = -preds
            member_predictions.append(preds)
            del model
            if str(args.device).startswith('cuda'):
                torch.cuda.empty_cache()

    if not member_predictions:
        raise ValueError(f'No {task} checkpoints were evaluated.')
    expected_member_count = len(SERIES[task]) * args.checkpoint_count
    if len(member_predictions) != expected_member_count:
        raise ValueError(f'{task} pseudo label needs exactly {expected_member_count} model predictions, got {len(member_predictions)}.')

    stack = np.vstack(member_predictions).T
    pseudo = np.mean(stack, axis=1)
    output_df[f'en_{task}'] = pseudo
    output_df[f'en_{task}_rev'] = -pseudo
    output_df[f'en_{task}_model_count'] = np.isfinite(stack).sum(axis=1)
    return output_df


def output_path_for(input_path: str, suffix: str) -> str:
    root, ext = os.path.splitext(input_path)
    return f'{root}{suffix}{ext or ".csv"}'


def parse_args():
    parser = argparse.ArgumentParser(description='Add cross-task ddG/dTm pseudo labels to mmseqs25 train CSVs.')
    parser.add_argument('--model-name-or-path', default='./weights/esm2_t33_650M_UR50D/', help='ESM2 pretrained model path')
    parser.add_argument('--weights-dir', default='./weights', help='Directory containing model checkpoints')
    parser.add_argument('--ddg-train-csv', default=DEFAULT_DDG_TRAIN, help='CSV that receives dTm pseudo labels')
    parser.add_argument('--dtm-train-csv', default=DEFAULT_DTM_TRAIN, help='CSV that receives ddG pseudo labels')
    parser.add_argument('--checkpoint-count', type=int, default=1, help='Number of checkpoints per model architecture')
    parser.add_argument('--ddg-light-plm-weights', nargs='*', default=None, help='Explicit ddG light PLM checkpoint paths')
    parser.add_argument('--ddg-fullft-weights', nargs='*', default=None, help='Explicit ddG LocalTransformer FullFT checkpoint paths')
    parser.add_argument('--dtm-light-plm-weights', nargs='*', default=None, help='Explicit dTm light PLM checkpoint paths')
    parser.add_argument('--dtm-fullft-weights', nargs='*', default=None, help='Explicit dTm LocalTransformer FullFT checkpoint paths')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--precision', choices=['auto', 'fp32', 'fp16', 'bf16'], default='fp32')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=77)
    parser.add_argument('--fullft-contact-source', choices=['auto', 'cache', 'live'], default='auto', help='How FullFT models obtain contact maps')
    parser.set_defaults(strict_load=True)
    parser.add_argument('--strict-load', dest='strict_load', action='store_true', help='Use strict checkpoint loading')
    parser.add_argument('--non-strict-load', dest='strict_load', action='store_false', help='Allow missing/unexpected checkpoint keys and print them')
    return parser.parse_args()


def main():
    args = parse_args()
    args.precision = resolve_precision(args.device, args.precision)
    set_random_seed(args.seed)
    script_dir = os.path.dirname(os.path.abspath(__file__))

    print(f'Device: {args.device}, precision: {args.precision}')
    print(f'Weights dir: {args.weights_dir}')
    print('Pseudo fusion: mean of light PLM + LocalTransformer FullFT forward predictions; reverse columns are negative forward predictions.')

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    esm_model = AutoModel.from_pretrained(args.model_name_or_path)
    esm_model.to(args.device)
    esm_model.eval()

    ddg_train_df = prepare_frame(args.ddg_train_csv)
    print(f'Adding dTm pseudo labels to {args.ddg_train_csv} ({len(ddg_train_df)} rows)')
    ddg_with_dtm = add_task_pseudo_labels(ddg_train_df, 'dTm', args, tokenizer, esm_model, script_dir)
    ddg_output_path = output_path_for(args.ddg_train_csv, '_dTm_pseudo')
    ddg_with_dtm.to_csv(ddg_output_path, index=False)
    print(f'Saved: {ddg_output_path}')

    dtm_train_df = prepare_frame(args.dtm_train_csv)
    print(f'Adding ddG pseudo labels to {args.dtm_train_csv} ({len(dtm_train_df)} rows)')
    dtm_with_ddg = add_task_pseudo_labels(dtm_train_df, 'ddG', args, tokenizer, esm_model, script_dir)
    dtm_output_path = output_path_for(args.dtm_train_csv, '_ddG_pseudo')
    dtm_with_ddg.to_csv(dtm_output_path, index=False)
    print(f'Saved: {dtm_output_path}')


if __name__ == '__main__':
    main()
