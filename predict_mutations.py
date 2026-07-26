import argparse
import os
import re
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from evaluate_fullft_localtransformer_models import (
    FullFTEvalDataset,
    build_joint_model,
    build_single_fullft_model,
    collate_eval,
    load_checkpoint_state,
    move_eval_batch,
    predict_joint_model,
)


MUTATION_RE = re.compile(r'([A-Za-z])(\d+)([A-Za-z])')


def get_autocast_context(device: str, precision: str):
    if not str(device).startswith('cuda'):
        return nullcontext()
    if precision == 'fp16':
        return torch.autocast(device_type='cuda', dtype=torch.float16)
    if precision == 'bf16':
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    return nullcontext()


def resolve_precision(device: str, precision: str) -> str:
    if precision != 'auto':
        return precision
    if str(device).startswith('cuda'):
        return 'bf16' if hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported() else 'fp16'
    return 'fp32'


def split_mutations(value: str):
    return [part for part in re.split(r'[;,\s]+', str(value).strip()) if part]


def apply_mutations(sequence: str, mutation_text: str) -> str:
    residues = list(str(sequence).strip())
    for mutation in split_mutations(mutation_text):
        match = MUTATION_RE.fullmatch(mutation)
        if match is None:
            raise ValueError(f'Unsupported mutation format: {mutation!r}; expected forms like A12V or A12V;G34D.')
        wt_aa, pos_text, mut_aa = match.groups()
        pos = int(pos_text) - 1
        if pos < 0 or pos >= len(residues):
            raise ValueError(f'Mutation {mutation!r} is outside sequence length {len(residues)}.')
        if residues[pos].upper() != wt_aa.upper():
            raise ValueError(f'Mutation {mutation!r} expects wild-type {wt_aa}, but sequence has {residues[pos]} at position {pos + 1}.')
        residues[pos] = mut_aa.upper()
    return ''.join(residues)


def prepare_input(path: str, default_ph: float, default_temp: float) -> pd.DataFrame:
    df = pd.read_csv(path)
    if 'wt_seq' not in df.columns:
        if 'sequence' not in df.columns:
            raise ValueError('Input CSV must contain wt_seq/mut_seq or sequence/mutation columns.')
        df['wt_seq'] = df['sequence']
    if 'mut_seq' not in df.columns:
        mutation_col = 'mutation' if 'mutation' in df.columns else 'mutations' if 'mutations' in df.columns else ''
        if not mutation_col:
            raise ValueError('Input CSV without mut_seq must contain mutation or mutations column.')
        df['mut_seq'] = [apply_mutations(seq, mut) for seq, mut in zip(df['wt_seq'], df[mutation_col])]
    if 'pH' not in df.columns:
        df['pH'] = default_ph
    if 'temp' not in df.columns:
        df['temp'] = default_temp
    df['pH'] = pd.to_numeric(df['pH'], errors='coerce').fillna(default_ph)
    df['temp'] = pd.to_numeric(df['temp'], errors='coerce').fillna(default_temp)
    df['label_dummy'] = 0.0
    return df.reset_index(drop=True)


def make_loader(df: pd.DataFrame, tokenizer, max_length: int, batch_size: int, num_workers: int):
    dataset = FullFTEvalDataset(df, tokenizer, 'label_dummy', max_length)
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, collate_fn=collate_eval, shuffle=False)


def predict_single_task(task: str, checkpoint_path: str, loader, tokenizer, args):
    if not checkpoint_path:
        return None
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)
    model = build_single_fullft_model(task, tokenizer, args)
    load_checkpoint_state(model, checkpoint_path, strict=not args.non_strict_load, device=args.device)
    model.to(args.device)
    model.eval()
    preds = np.full(len(loader.dataset), np.nan, dtype=float)
    with torch.no_grad():
        for batch in tqdm(loader, total=len(loader), leave=False, desc=f'predict {task} fullft'):
            row_indices, input_ids1, input_mask1, input_ids2, input_mask2, pos, pH, temp, _labels, wt_sequences, mut_sequences = move_eval_batch(batch, args.device)
            with get_autocast_context(args.device, args.precision):
                logits = model(input_ids1, input_mask1, input_ids2, input_mask2, pos=pos, pH=pH, Temp=temp, seqs1=wt_sequences, seqs2=mut_sequences)
            preds[row_indices.cpu().numpy()] = logits.detach().cpu().view(-1).numpy()
    return preds


def predict_joint(checkpoint_path: str, loader, tokenizer, args):
    if not checkpoint_path:
        return None, None
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)
    model = build_joint_model(tokenizer, args)
    load_checkpoint_state(model, checkpoint_path, strict=not args.non_strict_load, device=args.device)
    ddg_df = predict_joint_model(model, loader, 'ddG', args.device, args.precision)
    dtm_df = predict_joint_model(model, loader, 'dTm', args.device, args.precision)
    ddg_preds = ddg_df['dir_pred'].to_numpy(dtype=float)
    dtm_preds = dtm_df['dir_pred'].to_numpy(dtype=float)
    return ddg_preds, dtm_preds


def mean_available(*arrays):
    usable = [array for array in arrays if array is not None]
    if not usable:
        return None
    return np.nanmean(np.vstack(usable), axis=0)


def parse_args():
    parser = argparse.ArgumentParser(description='Predict ddG and dTm for new protein mutations.')
    parser.add_argument('--input-csv', required=True, help='CSV with wt_seq/mut_seq or sequence/mutation columns')
    parser.add_argument('--output-csv', default='', help='Default: input stem + _predictions.csv')
    parser.add_argument('--model-name-or-path', default='./weights/esm2_t33_650M_UR50D/')
    parser.add_argument('--ddg-fullft-weights', default='./weights/single_ddG_LocalTransformer_AntiSym_rank_FullFT_pseudo_finetune_final.pt')
    parser.add_argument('--dtm-fullft-weights', default='./weights/single_dTm_LocalTransformer_AntiSym_rank_FullFT_pseudo_finetune_final.pt')
    parser.add_argument('--joint-weights', default='./weights/joint_fullft_localtransformer_cross_pseudo_final.pt')
    parser.add_argument('--ddg-arch-script', default='ddG_LocalTransformer_AntiSym_rank_FullFT.py')
    parser.add_argument('--dtm-arch-script', default='dTm_LocalTransformer_AntiSym_rank_FullFT.py')
    parser.add_argument('--max-length', type=int, default=1022)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--default-ph', type=float, default=7.0)
    parser.add_argument('--default-temp', type=float, default=25.0)
    parser.add_argument('--ddg-label-std', type=float, default=2.15)
    parser.add_argument('--dtm-label-std', type=float, default=8.31)
    parser.add_argument('--precision', choices=['auto', 'fp32', 'fp16', 'bf16'], default='fp32')
    parser.add_argument('--fullft-contact-source', choices=['auto', 'cache', 'live'], default='auto')
    parser.add_argument('--non-strict-load', action='store_true')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()


def main():
    args = parse_args()
    args.precision = resolve_precision(args.device, args.precision)
    output_csv = args.output_csv
    if not output_csv:
        root, ext = os.path.splitext(args.input_csv)
        output_csv = f'{root}_predictions{ext or ".csv"}'

    df = prepare_input(args.input_csv, args.default_ph, args.default_temp)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    loader = make_loader(df, tokenizer, args.max_length, args.batch_size, args.num_workers)

    ddg_fullft = predict_single_task('ddG', args.ddg_fullft_weights, loader, tokenizer, args)
    dtm_fullft = predict_single_task('dTm', args.dtm_fullft_weights, loader, tokenizer, args)
    ddg_joint, dtm_joint = predict_joint(args.joint_weights, loader, tokenizer, args)

    output_df = df.drop(columns=['label_dummy']).copy()
    if ddg_fullft is not None:
        output_df['ddG_fullft'] = ddg_fullft
    if dtm_fullft is not None:
        output_df['dTm_fullft'] = dtm_fullft
    if ddg_joint is not None:
        output_df['ddG_joint'] = ddg_joint
    if dtm_joint is not None:
        output_df['dTm_joint'] = dtm_joint
    ddg_mean = mean_available(ddg_fullft, ddg_joint)
    dtm_mean = mean_available(dtm_fullft, dtm_joint)
    if ddg_mean is not None:
        output_df['ddG_pred'] = ddg_mean
    if dtm_mean is not None:
        output_df['dTm_pred'] = dtm_mean
    output_df.to_csv(output_csv, index=False)
    print(f'Saved predictions: {output_csv}')


if __name__ == '__main__':
    main()
