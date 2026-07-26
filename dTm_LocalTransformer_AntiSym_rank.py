import random
from tqdm.auto import tqdm, trange

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset
import torch.nn.functional as F

import numpy as np
import pandas as pd

import datetime
import hashlib
import json
import os
import scipy
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy import stats
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup, set_seed, AutoModel
from tqdm.auto import tqdm

import pickle as pkl
from Bio import PDB
from Bio.PDB import PDBIO, Select


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
ESM_CACHE_ROOT = os.path.join(PROJECT_DIR, '.cache', 'esm2_nb_features')
ESM_CACHE_MAX_BATCH_TOKEN_SQ = 720000
ESM_CACHE_PACK_VERSION = 1
ESM_CACHE_LOAD_WORKERS = 8
AA_VOCAB = 'ACDEFGHIKLMNPQRSTVWY'
AA_TO_INDEX = {aa: idx for idx, aa in enumerate(AA_VOCAB)}
AA_TRANSITION_DIM = len(AA_VOCAB) * len(AA_VOCAB)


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


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def setup_run_logging(script_name):
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    run_name = f"{script_name}_{timestamp}"
    run_dir = os.path.join('.', 'logs', run_name)
    ensure_dir(run_dir)

    console_log_path = os.path.join(run_dir, 'console.log')
    console_log = open(console_log_path, 'a', encoding='utf-8', buffering=1)
    sys.stdout = TeeStream(sys.stdout, console_log)
    sys.stderr = TeeStream(sys.stderr, console_log)
    return run_name, run_dir, console_log_path


def save_json(path, payload):
    with open(path, 'w', encoding='utf-8') as fw:
        json.dump(payload, fw, ensure_ascii=False, indent=2)


def append_metrics(path, metrics):
    metrics_df = pd.DataFrame([metrics])
    if os.path.exists(path):
        metrics_df.to_csv(path, mode='a', header=False, index=False)
    else:
        metrics_df.to_csv(path, index=False)


def save_epoch_predictions(path, dir_labels, dir_predictions, rev_labels, rev_predictions):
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


def calc_regression_metrics(labels, predictions):
    labels = np.array(labels)
    predictions = np.array(predictions)
    return {
        'rmse': float(np.sqrt(np.mean((labels - predictions) ** 2))),
        'mae': float(np.mean(np.abs(labels - predictions))),
        'pcc': float(stats.pearsonr(labels, predictions)[0]),
        'scc': float(stats.spearmanr(labels, predictions)[0]),
    }


def set_random_seed(seed):
    """Set random seeds."""
    random.seed(seed)  
    np.random.seed(seed)  
    torch.manual_seed(seed)  
    torch.cuda.manual_seed(seed)  
    torch.cuda.manual_seed_all(seed)  

def read_pkl(file_path):
    with open(file_path,'rb') as fr:
        return pkl.load(fr)

def save_pkl(file_path, val):
    fw = open(file_path, 'wb')
    pkl.dump(val, fw)
    fw.close()

def parse_modres(pdb_file):
    modres_dict = {}
    
    with open(pdb_file) as f:
        for line in f:
            if line.startswith("MODRES"):
                _, pdb_id, res_name, chain_id, res_num, std_res_name, *_ = line.split()
                modres_dict[(chain_id, int(res_num))] = std_res_name
    
    return modres_dict


class Cross_Att(nn.Module):
    def __init__(self, in_dim, hidden_dim, head=1):
        super(Cross_Att, self).__init__()
        self.head = head
        self.scale = hidden_dim ** 0.5

        self.trans_q_list = nn.ModuleList([nn.Linear(in_dim, hidden_dim, bias=False) for _ in range(head)])
        self.trans_k_list = nn.ModuleList([nn.Linear(in_dim, hidden_dim, bias=False) for _ in range(head)])
        self.trans_v_list = nn.ModuleList([nn.Linear(in_dim, hidden_dim, bias=False) for _ in range(head)])

        self.concat_trans = nn.Linear((hidden_dim)*head, in_dim, bias=False)
        self.dropout = nn.Dropout(0.1)

        self.ff = nn.Sequential(
            nn.Linear(in_dim, hidden_dim*2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim*2, in_dim)
        )
        self.layernorm = nn.LayerNorm(in_dim)

    def forward(self, mut_emd, nb_emd, nb_mask=None):
        mut_emd = mut_emd.unsqueeze(1)
        if nb_mask is not None:
            nb_mask = nb_mask.bool()
        # print(mut_emd.size(), nb_emd.size())
        multi_output = []
        for i in range(self.head):
            q = self.trans_q_list[i](nb_emd)
            k = self.trans_k_list[i](mut_emd)
            v = self.trans_v_list[i](nb_emd)
            # print(f'q-{q.size()}, k-{k.size()}, v-{v.size()}')
            # print(f'q*k-{(torch.mul(q, k)/torch.sqrt(torch.tensor(1280.0))).size()}')
            att = torch.sum(torch.mul(q, k)/self.scale, dim=-1, keepdim=True)
            if nb_mask is not None:
                expanded_nb_mask = nb_mask.unsqueeze(-1)
                att = att.masked_fill(~expanded_nb_mask, torch.finfo(att.dtype).min)
            alpha = F.softmax(att, dim=1)
            if nb_mask is not None:
                alpha = alpha.masked_fill(~expanded_nb_mask, 0.0)
            # print(alpha)
            tp = v*alpha
            # print(f'v-{v.size()}, alpha-{alpha.size()}, tp-{tp.size()}')
            
            multi_output.append(tp)

        multi_output = torch.cat(multi_output, dim=-1)
        # print('mt', multi_output.size())
        multi_output = self.dropout(self.concat_trans(multi_output))
        multi_output = self.layernorm(multi_output + nb_emd)
        multi_output = self.layernorm(self.ff(multi_output)+multi_output)
        # print('mt', multi_output.size())
        if nb_mask is not None:
            multi_output = multi_output * nb_mask.unsqueeze(-1).to(multi_output.dtype)
        return multi_output


class MutationLocalTransformer(nn.Module):
    def __init__(
        self,
        esm_dim=1280,
        d_model=512,
        n_heads=8,
        n_layers=2,
        dropout=0.1,
        max_rel_pos=32,
        aa_vocab_size=20,
    ):
        super(MutationLocalTransformer, self).__init__()
        self.token_proj = nn.Sequential(
            nn.LayerNorm(esm_dim * 4),
            nn.Linear(esm_dim * 4, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.type_emb = nn.Embedding(4, d_model)
        self.relpos_emb = nn.Embedding(2 * max_rel_pos + 1, d_model)
        self.aa_pair_emb = nn.Embedding(aa_vocab_size * aa_vocab_size, d_model)

        self.local_cls = nn.Parameter(torch.zeros(1, 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

    def forward(self, pair_tokens, type_ids, rel_pos_ids, token_mask, aa_pair_ids):
        x = self.token_proj(pair_tokens)
        x = x + self.type_emb(type_ids)
        x = x + self.relpos_emb(rel_pos_ids)

        aa_cls = self.aa_pair_emb(aa_pair_ids).unsqueeze(1)
        cls = self.local_cls.expand(x.size(0), -1, -1) + aa_cls

        x = torch.cat([cls, x], dim=1)

        cls_mask = torch.ones(x.size(0), 1, device=x.device, dtype=token_mask.dtype)
        full_mask = torch.cat([cls_mask, token_mask], dim=1)
        key_padding_mask = ~full_mask.bool()

        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        return x[:, 0]


class ESM_FTModel(nn.Module):
    def __init__(self):
        super(ESM_FTModel, self).__init__()
        self.pre_model = esm_model
        for param in self.pre_model.parameters():
            param.requires_grad = False
        self.pre_model.eval()
        self.esm_cache = {}
        self.max_esm_memory_cache_items = None
        cache_source = str(globals().get('model_name_or_path', 'esm2'))
        cache_model_key = hashlib.sha256(cache_source.encode('utf-8')).hexdigest()[:16]
        self.esm_cache_dir = os.path.join(ESM_CACHE_ROOT, cache_model_key)
        ensure_dir(self.esm_cache_dir)

        self.model_type = 'AntiSym mutation-local Transformer'
        self.local_window = 2
        self.local_topk = 20
        self.local_max_tokens = 48
        self.local_d_model = 512
        self.local_n_heads = 8
        self.local_n_layers = 2
        self.local_dropout = 0.1
        self.local_token_warning_count = 0

        self.local_encoder = MutationLocalTransformer(
            esm_dim=1280,
            d_model=self.local_d_model,
            n_heads=self.local_n_heads,
            n_layers=self.local_n_layers,
            dropout=self.local_dropout,
            max_rel_pos=32,
        )
        self.trans_env = nn.Linear(2, 2)
        self.scorer = nn.Sequential(
            nn.LayerNorm(self.local_d_model + 2),
            nn.Dropout(0.1),
            nn.Linear(self.local_d_model + 2, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def train(self, mode=True):
        super().train(mode)
        self.pre_model.eval()
        for param in self.pre_model.parameters():
            param.requires_grad = False
        return self

    def remember_esm_cache(self, cache_key, cached):
        self.esm_cache[cache_key] = cached
        if self.max_esm_memory_cache_items is not None and len(self.esm_cache) > self.max_esm_memory_cache_items:
            self.esm_cache.pop(next(iter(self.esm_cache)))

    def load_sequence_cache(self, sequence):
        cache_key = self.sequence_cache_key(sequence)
        cached = self.esm_cache.get(cache_key)
        if cached is not None:
            return cached

        cache_path = self.cache_path_for_key(cache_key)
        if not os.path.exists(cache_path):
            return None

        payload = torch.load(cache_path, map_location='cpu')
        cached = (payload['hidden'], payload['contact'])
        self.remember_esm_cache(cache_key, cached)
        return cached

    def sequence_cache_key(self, sequence):
        return 'seq_' + hashlib.sha256(str(sequence).encode('utf-8')).hexdigest()

    def token_cache_key(self, token_tuple):
        return 'tok_' + hashlib.sha256(repr(token_tuple).encode('utf-8')).hexdigest()

    def cache_path_for_key(self, cache_key):
        return os.path.join(self.esm_cache_dir, cache_key + '.pt')

    def legacy_token_cache_paths(self, token_tuple):
        bare_cache_name = hashlib.sha256(repr(token_tuple).encode('utf-8')).hexdigest() + '.pt'
        return (
            self.cache_path_for_key(self.token_cache_key(token_tuple)),
            os.path.join(self.esm_cache_dir, bare_cache_name),
        )

    def has_sequence_cache(self, sequence):
        return os.path.exists(self.cache_path_for_key(self.sequence_cache_key(sequence)))

    def cache_sequences_batch(self, token_ids, token_mask, sequences):
        pending_indices = []
        pending_keys = []

        for item_idx, sequence in enumerate(sequences):
            cache_key = self.sequence_cache_key(sequence)
            if self.esm_cache.get(cache_key) is not None:
                continue
            if self.load_sequence_cache(sequence) is not None:
                continue
            pending_indices.append(item_idx)
            pending_keys.append(cache_key)

        if not pending_indices:
            return

        model_device = next(self.pre_model.parameters()).device
        pending_ids = token_ids[pending_indices].to(model_device)
        pending_mask = token_mask[pending_indices].to(model_device)
        with torch.no_grad():
            outputs = self.pre_model(
                input_ids=pending_ids,
                attention_mask=pending_mask,
                output_hidden_states=True,
                output_attentions=True,
            )
            attentions = torch.stack(outputs.attentions, dim=1)
            contact_batch = self.pre_model.contact_head(tokens=pending_ids, attentions=attentions)
            hidden_batch = outputs.hidden_states[-1]

        for batch_idx, cache_key in enumerate(pending_keys):
            token_len = int(pending_mask[batch_idx].sum().item())
            residue_len = max(token_len - 2, 0)
            hidden = hidden_batch[batch_idx, :token_len].detach().cpu()
            contact = contact_batch[batch_idx, :residue_len, :residue_len]
            if contact.numel() > 0:
                mask_eye = ~torch.eye(contact.size(0), device=contact.device).bool()
                contact = contact * mask_eye
            cached = (hidden, contact.detach().cpu())
            tmp_path = self.cache_path_for_key(cache_key) + f'.{os.getpid()}.tmp'
            torch.save({'hidden': cached[0], 'contact': cached[1]}, tmp_path)
            os.replace(tmp_path, self.cache_path_for_key(cache_key))
            self.remember_esm_cache(cache_key, cached)

    def get_esm_features(self, token_ids, token_mask, sequences=None):
        hidden_items = []
        contact_items = []
        device = token_ids.device

        for item_idx, (single_ids, single_mask) in enumerate(zip(token_ids, token_mask)):
            if sequences is None:
                valid_ids = single_ids[single_mask.bool()]
                token_tuple = tuple(valid_ids.detach().cpu().tolist())
                cache_key = self.token_cache_key(token_tuple)
            else:
                cache_key = self.sequence_cache_key(sequences[item_idx])
            cached = self.esm_cache.get(cache_key)
            cache_path = self.cache_path_for_key(cache_key)
            if cached is None:
                if sequences is not None:
                    valid_ids = single_ids[single_mask.bool()]
                    token_tuple = tuple(valid_ids.detach().cpu().tolist())
                legacy_cache_paths = self.legacy_token_cache_paths(token_tuple)
                lock_path = cache_path + '.lock'
                while cached is None:
                    for existing_path in (cache_path, *legacy_cache_paths):
                        if os.path.exists(existing_path):
                            payload = torch.load(existing_path, map_location='cpu')
                            cached = (payload['hidden'], payload['contact'])
                            if existing_path != cache_path and not os.path.exists(cache_path):
                                tmp_path = cache_path + f'.{os.getpid()}.tmp'
                                torch.save(payload, tmp_path)
                                os.replace(tmp_path, cache_path)
                            self.remember_esm_cache(cache_key, cached)
                            break
                    if cached is not None:
                        break
                    try:
                        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    except FileExistsError:
                        if os.path.exists(lock_path) and time.time() - os.path.getmtime(lock_path) > 3600:
                            try:
                                os.remove(lock_path)
                            except OSError:
                                pass
                        time.sleep(1.0)
                        continue

                    try:
                        os.write(lock_fd, str(os.getpid()).encode('utf-8'))
                        for existing_path in (cache_path, *legacy_cache_paths):
                            if os.path.exists(existing_path):
                                payload = torch.load(existing_path, map_location='cpu')
                                cached = (payload['hidden'], payload['contact'])
                                if existing_path != cache_path and not os.path.exists(cache_path):
                                    tmp_path = cache_path + f'.{os.getpid()}.tmp'
                                    torch.save(payload, tmp_path)
                                    os.replace(tmp_path, cache_path)
                                break
                        if cached is None:
                            model_device = next(self.pre_model.parameters()).device
                            model_ids = valid_ids.unsqueeze(0).to(model_device)
                            model_mask = torch.ones_like(model_ids)
                            with torch.no_grad():
                                outputs = self.pre_model(
                                    input_ids=model_ids,
                                    attention_mask=model_mask,
                                    output_hidden_states=True,
                                    output_attentions=True,
                                )
                                attentions = torch.stack(outputs.attentions, dim=1)
                                contact = self.pre_model.contact_head(tokens=model_ids, attentions=attentions)[0]
                                mask_eye = ~torch.eye(contact.size(0), device=contact.device).bool()
                                contact = contact * mask_eye
                                hidden = outputs.hidden_states[-1][0]
                            cached = (hidden.detach().cpu(), contact.detach().cpu())
                            tmp_path = cache_path + f'.{os.getpid()}.tmp'
                            torch.save({'hidden': cached[0], 'contact': cached[1]}, tmp_path)
                            os.replace(tmp_path, cache_path)
                        self.remember_esm_cache(cache_key, cached)
                    finally:
                        os.close(lock_fd)
                        try:
                            os.remove(lock_path)
                        except OSError:
                            pass

            hidden_items.append(cached[0].to(device=device))
            contact_items.append(cached[1].to(device=device))

        max_token_len = max(item.size(0) for item in hidden_items)
        max_contact_len = max(item.size(0) for item in contact_items)
        hidden_dim = hidden_items[0].size(-1)
        hidden_states = hidden_items[0].new_zeros((len(hidden_items), max_token_len, hidden_dim))
        contact = contact_items[0].new_zeros((len(contact_items), max_contact_len, max_contact_len))
        seq_lens = torch.empty(len(contact_items), dtype=torch.long, device=device)

        for idx, (hidden_item, contact_item) in enumerate(zip(hidden_items, contact_items)):
            hidden_states[idx, :hidden_item.size(0)] = hidden_item
            contact[idx, :contact_item.size(0), :contact_item.size(1)] = contact_item
            seq_lens[idx] = contact_item.size(0)

        return hidden_states, contact, seq_lens

    def warn_local_token(self, message):
        if self.local_token_warning_count < 20:
            print(f'Warning: {message}')
        elif self.local_token_warning_count == 20:
            print('Warning: additional local token construction warnings suppressed.')
        self.local_token_warning_count += 1

    def build_local_pair_tokens(
        self,
        hidden1, contact1, seq_lens1,
        hidden2, contact2, seq_lens2,
        pos,
        seqs1=None,
        seqs2=None,
        window=8,
        topk=30,
        max_tokens=64,
    ):
        if pos.dim() == 1:
            pos = pos.unsqueeze(1)
        pos = pos.long()
        batch_size = hidden1.size(0)
        pair_dim = hidden1.size(-1) * 4
        pair_tokens = hidden1.new_zeros((batch_size, max_tokens, pair_dim))
        type_ids = torch.zeros(batch_size, max_tokens, dtype=torch.long, device=hidden1.device)
        rel_pos_ids = torch.full((batch_size, max_tokens), 32, dtype=torch.long, device=hidden1.device)
        token_mask = hidden1.new_zeros((batch_size, max_tokens))
        aa_pair_ids = torch.zeros(batch_size, dtype=torch.long, device=hidden1.device)
        pos_rows = pos.detach().cpu().tolist()

        for batch_idx, pos_row in enumerate(pos_rows):
            seq_len = min(
                int(seq_lens1[batch_idx].item()),
                int(seq_lens2[batch_idx].item()),
                hidden1.size(1) - 1,
                hidden2.size(1) - 1,
            )
            raw_mut_positions = [int(raw_pos) for raw_pos in pos_row if int(raw_pos) >= 0]
            valid_mut_positions = [raw_pos for raw_pos in raw_mut_positions if raw_pos < seq_len]

            if not valid_mut_positions and seq_len > 0:
                if raw_mut_positions:
                    fallback_pos = min(max(raw_mut_positions[0], 0), seq_len - 1)
                    self.warn_local_token(
                        f'mutation position {raw_mut_positions[0]} was outside length {seq_len}; clamped to {fallback_pos}.'
                    )
                else:
                    fallback_pos = 0
                    self.warn_local_token('no valid mutation position found; using residue 0 as local fallback.')
                valid_mut_positions = [fallback_pos]

            if seqs1 is not None and seqs2 is not None:
                from_seq = str(seqs1[batch_idx])
                to_seq = str(seqs2[batch_idx])
                for aa_pos in raw_mut_positions:
                    if aa_pos < 0 or aa_pos >= len(from_seq) or aa_pos >= len(to_seq):
                        continue
                    from_idx = AA_TO_INDEX.get(from_seq[aa_pos])
                    to_idx = AA_TO_INDEX.get(to_seq[aa_pos])
                    if from_idx is not None and to_idx is not None:
                        aa_pair_ids[batch_idx] = from_idx * len(AA_VOCAB) + to_idx
                        break

            if seq_len <= 0:
                self.warn_local_token('empty ESM residue length; local transformer will use CLS only.')
                continue

            mutation_set = set(valid_mut_positions)
            window_set = set()
            contact_set = set()
            for mut_pos in valid_mut_positions:
                left = max(0, mut_pos - window)
                right = min(seq_len, mut_pos + window + 1)
                window_set.update(range(left, right))

                contact_scores = torch.maximum(
                    contact1[batch_idx, mut_pos, :seq_len],
                    contact2[batch_idx, mut_pos, :seq_len],
                )
                neighbor_count = min(topk, seq_len)
                if neighbor_count > 0:
                    contact_neighbors = torch.topk(contact_scores, neighbor_count, dim=-1).indices
                    contact_set.update(int(idx) for idx in contact_neighbors.detach().cpu().tolist())

            candidates = mutation_set | window_set | contact_set
            if not candidates:
                fallback_pos = min(max(valid_mut_positions[0], 0), seq_len - 1)
                candidates = {fallback_pos}
                mutation_set.add(fallback_pos)
                self.warn_local_token(f'local token set was empty; using residue {fallback_pos} as fallback.')

            def nearest_signed_distance(residue_idx):
                return min((residue_idx - mut_pos for mut_pos in valid_mut_positions), key=lambda dist: abs(dist))

            def residue_priority(residue_idx):
                if residue_idx in mutation_set:
                    priority = 0
                elif residue_idx in window_set and residue_idx in contact_set:
                    priority = 1
                elif residue_idx in window_set:
                    priority = 2
                else:
                    priority = 3
                return priority, abs(nearest_signed_distance(residue_idx)), residue_idx

            selected_residues = sorted(candidates, key=residue_priority)[:max_tokens]
            truncated_mutations = mutation_set - set(selected_residues)
            if truncated_mutations:
                self.warn_local_token(
                    f'{len(truncated_mutations)} mutation sites were truncated by max_tokens={max_tokens}.'
                )

            for token_idx, residue_idx in enumerate(selected_residues):
                h1 = hidden1[batch_idx, residue_idx + 1]
                h2 = hidden2[batch_idx, residue_idx + 1]
                pair_tokens[batch_idx, token_idx] = torch.cat([h1, h2, h2 - h1, h1 * h2], dim=-1)

                if residue_idx in mutation_set:
                    token_type = 0
                elif residue_idx in window_set and residue_idx in contact_set:
                    token_type = 3
                elif residue_idx in window_set:
                    token_type = 1
                else:
                    token_type = 2
                type_ids[batch_idx, token_idx] = token_type

                rel_pos = max(-32, min(32, nearest_signed_distance(residue_idx)))
                rel_pos_ids[batch_idx, token_idx] = rel_pos + 32
                token_mask[batch_idx, token_idx] = 1.0

        return pair_tokens, type_ids, rel_pos_ids, token_mask, aa_pair_ids

    def score_local_pair(
        self,
        hidden1, contact1, seq_lens1,
        hidden2, contact2, seq_lens2,
        pos,
        pH,
        Temp,
        seqs1=None,
        seqs2=None,
    ):
        pair_tokens, type_ids, rel_pos_ids, token_mask, aa_pair_ids = self.build_local_pair_tokens(
            hidden1, contact1, seq_lens1,
            hidden2, contact2, seq_lens2,
            pos,
            seqs1=seqs1,
            seqs2=seqs2,
            window=self.local_window,
            topk=self.local_topk,
            max_tokens=self.local_max_tokens,
        )

        local_rep = self.local_encoder(
            pair_tokens,
            type_ids,
            rel_pos_ids,
            token_mask,
            aa_pair_ids,
        )

        envs = self.trans_env(torch.cat([pH, Temp], axis=-1))
        return self.scorer(torch.cat([local_rep, envs], dim=-1))

    def forward(self, token_ids1, token_mask1, token_ids2, token_mask2, pos, pH, Temp, seqs1=None, seqs2=None):
        # print(token_ids1.size(), token_mask1.size(), token_ids2.size(), token_mask2.size(), pos.size())
        hidden1, contact1, seq_lens1 = self.get_esm_features(token_ids1, token_mask1, seqs1)
        hidden2, contact2, seq_lens2 = self.get_esm_features(token_ids2, token_mask2, seqs2)

        score_forward = self.score_local_pair(
            hidden1, contact1, seq_lens1,
            hidden2, contact2, seq_lens2,
            pos,
            pH,
            Temp,
            seqs1=seqs1,
            seqs2=seqs2,
        )
        score_reverse = self.score_local_pair(
            hidden2, contact2, seq_lens2,
            hidden1, contact1, seq_lens1,
            pos,
            pH,
            Temp,
            seqs1=seqs2,
            seqs2=seqs1,
        )
        logits = (score_forward - score_reverse) / 2.0
        
        return logits


def cal_dis(coord1, coord2):
    x_12 = coord1[0]-coord2[0]
    y_12 = coord1[1]-coord2[1]
    z_12 = coord1[2]-coord2[2]
    return np.sqrt(x_12*x_12+y_12*y_12+z_12*z_12)

    
class ProteinDataset(TensorDataset):
    def __init__(self, df):
        self.df = df
        # self.df = pd.DataFrame({'wt_seq': df['wt_seq'].tolist()+df['mut_seq'].tolist(), 
        #                         'mut_seq': df['mut_seq'].tolist()+df['wt_seq'].tolist(), 
        #                         'dTm': df['dTm'].tolist()+(-df['dTm']).tolist()})
        self.tokenizer = tokenizer
        self.token_cache = {}
        unique_sequences = pd.concat([self.df['wt_seq'].astype(str), self.df['mut_seq'].astype(str)]).unique()
        for sequence in unique_sequences:
            tokens = self.tokenizer.encode_plus(
                sequence,
                padding=True,
                truncation=True,
                max_length=1022, #1022, 600
                return_tensors='pt')
            self.token_cache[sequence] = (
                tokens['input_ids'].squeeze(0),
                tokens['attention_mask'].squeeze(0),
            )

    def __getitem__(self, idx):
        wt_seq = str(self.df.iloc[idx]['wt_seq'])
        mut_seq = str(self.df.iloc[idx]['mut_seq'])
        tokens_wt_ids, tokens_wt_mask = self.token_cache[wt_seq]
        tokens_mt_ids, tokens_mt_mask = self.token_cache[mut_seq]
        
        pos = torch.from_numpy(np.array(np.where(np.array(list(wt_seq))!=np.array(list(mut_seq)))[0].tolist()))
        
        assert len(pos)>0
        
        pH = torch.tensor(self.df.iloc[idx]["pH"]).float()
        pH = torch.clamp(pH, 0, 11)
        temperature = torch.tensor(self.df.iloc[idx]["temp"]).float() / 10 if "temp" in self.df.columns else torch.tensor(0.0)
        temperature = torch.clamp(temperature, 0, 12)
        
        return tokens_wt_ids, tokens_wt_mask, tokens_mt_ids, tokens_mt_mask, pos, torch.FloatTensor([pH]), torch.FloatTensor([temperature]), torch.FloatTensor([self.df.iloc[idx]['dTm']]), wt_seq, mut_seq

    def __len__(self):
        return len(self.df)

def collate_fn(batch):
    wt_input_ids = [item[0] for item in batch]
    wt_attention_mask = [item[1] for item in batch]
    
    mut_input_ids = [item[2] for item in batch]
    mut_attention_mask = [item[3] for item in batch]
    
    pos = torch.nn.utils.rnn.pad_sequence([item[4] for item in batch], batch_first=True, padding_value=-1)
    pH = torch.stack([item[5] for item in batch])
    Temp = torch.stack([item[6] for item in batch])
    
    label = torch.stack([item[7] for item in batch])
    wt_sequences = [item[8] for item in batch]
    mut_sequences = [item[9] for item in batch]

    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1
    wt_input_ids = torch.nn.utils.rnn.pad_sequence(wt_input_ids, batch_first=True, padding_value=pad_token_id)
    wt_attention_mask = torch.nn.utils.rnn.pad_sequence(wt_attention_mask, batch_first=True, padding_value=0)

    mut_input_ids = torch.nn.utils.rnn.pad_sequence(mut_input_ids, batch_first=True, padding_value=pad_token_id)
    mut_attention_mask = torch.nn.utils.rnn.pad_sequence(mut_attention_mask, batch_first=True, padding_value=0)
    
    return wt_input_ids, wt_attention_mask, mut_input_ids, mut_attention_mask, pos, pH, Temp, label, wt_sequences, mut_sequences


def iter_esm_cache_batches(sequences, batch_size):
    batch = []
    max_token_len = 0
    for sequence in sequences:
        token_len = min(len(str(sequence)), 1022) + 2
        next_max_token_len = max(max_token_len, token_len)
        if batch and (
            len(batch) >= batch_size
            or (len(batch) + 1) * next_max_token_len * next_max_token_len > ESM_CACHE_MAX_BATCH_TOKEN_SQ
        ):
            yield batch
            batch = []
            max_token_len = 0
        batch.append(sequence)
        max_token_len = max(max_token_len, token_len)
    if batch:
        yield batch


def esm_cache_pack_path(model, sequences):
    cache_keys = sorted(model.sequence_cache_key(sequence) for sequence in sequences)
    digest = hashlib.sha256('\n'.join(cache_keys).encode('utf-8')).hexdigest()[:16]
    return os.path.join(model.esm_cache_dir, f'seq_pack_v{ESM_CACHE_PACK_VERSION}_{digest}.pt'), cache_keys


def load_esm_cache_pack(model, pack_path, expected_cache_keys):
    if not os.path.exists(pack_path):
        return False
    payload = torch.load(pack_path, map_location='cpu')
    items = payload.get('items', {})
    if payload.get('version') != ESM_CACHE_PACK_VERSION:
        return False
    if set(payload.get('cache_keys', [])) != set(expected_cache_keys):
        return False
    if any(cache_key not in items for cache_key in expected_cache_keys):
        return False
    model.esm_cache = {cache_key: items[cache_key] for cache_key in expected_cache_keys}
    return True


def load_all_sequence_caches(model, sequences):
    todo = [
        (model.sequence_cache_key(sequence), model.cache_path_for_key(model.sequence_cache_key(sequence)))
        for sequence in sequences
        if model.sequence_cache_key(sequence) not in model.esm_cache
    ]
    if not todo:
        return

    def load_one(cache_key_and_path):
        cache_key, cache_path = cache_key_and_path
        payload = torch.load(cache_path, map_location='cpu')
        return cache_key, (payload['hidden'], payload['contact'])

    max_workers = max(1, min(ESM_CACHE_LOAD_WORKERS, len(todo)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(load_one, item) for item in todo]
        for future in tqdm(as_completed(futures), total=len(futures), leave=False, desc='ESM cache load all'):
            cache_key, cached = future.result()
            model.remember_esm_cache(cache_key, cached)


def save_esm_cache_pack(model, pack_path, cache_keys):
    items = {cache_key: model.esm_cache[cache_key] for cache_key in cache_keys}
    tmp_path = pack_path + f'.{os.getpid()}.tmp'
    torch.save({
        'version': ESM_CACHE_PACK_VERSION,
        'cache_keys': cache_keys,
        'items': items,
    }, tmp_path)
    os.replace(tmp_path, pack_path)


def prewarm_esm_cache(model, datasets, device, batch_size):
    print(f'ESM cache directory: {model.esm_cache_dir}')
    unique_sequences = []
    seen_sequences = set()
    for dataset in datasets:
        for seq_column in ('wt_seq', 'mut_seq'):
            for sequence in dataset.df[seq_column].astype(str).tolist():
                if sequence not in seen_sequences:
                    seen_sequences.add(sequence)
                    unique_sequences.append(sequence)

    model.max_esm_memory_cache_items = len(unique_sequences)
    pack_path, cache_keys = esm_cache_pack_path(model, unique_sequences)
    print(f'ESM packed cache: {pack_path}')
    print(f'ESM cache sequences: total={len(unique_sequences)}')
    print(f'ESM in-memory cache limit: {model.max_esm_memory_cache_items}')

    if load_esm_cache_pack(model, pack_path, cache_keys):
        print(f'ESM packed cache loaded: {len(model.esm_cache)}')
        return pack_path

    missing_sequences = [sequence for sequence in unique_sequences if not model.has_sequence_cache(sequence)]
    missing_sequences.sort(key=lambda sequence: len(str(sequence)))
    print(f'ESM individual cache missing: {len(missing_sequences)}')

    model.eval()
    with torch.no_grad():
        cache_batches = list(iter_esm_cache_batches(missing_sequences, batch_size))
        for batch_sequences in tqdm(cache_batches, leave=False, desc='ESM cache generate'):
            tokens = tokenizer(
                batch_sequences,
                padding=True,
                truncation=True,
                max_length=1022,
                return_tensors='pt',
            )
            model.cache_sequences_batch(
                tokens['input_ids'].to(device),
                tokens['attention_mask'].to(device),
                batch_sequences,
            )

    load_all_sequence_caches(model, unique_sequences)
    save_esm_cache_pack(model, pack_path, cache_keys)
    print(f'ESM in-memory cache loaded: {len(model.esm_cache)}')
    print(f'ESM packed cache saved: {pack_path}')
    return pack_path


def offload_frozen_esm_backbone(model):
    model.pre_model.to('cpu')
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print('Frozen ESM backbone offloaded to CPU after cache warmup.')


def pairwise_ranking_loss(preds, labels, label_margin=0.5, temperature=1.0):
    preds = preds.view(-1)
    labels = labels.view(-1)

    pred_diff = preds.unsqueeze(1) - preds.unsqueeze(0)
    label_diff = labels.unsqueeze(1) - labels.unsqueeze(0)

    pair_mask = label_diff.abs() > label_margin
    upper_mask = torch.triu(
        torch.ones_like(pair_mask, dtype=torch.bool),
        diagonal=1,
    )
    pair_mask = pair_mask & upper_mask

    if pair_mask.sum() == 0:
        return preds.new_tensor(0.0)

    target_sign = torch.sign(label_diff[pair_mask])
    selected_pred_diff = pred_diff[pair_mask]
    return F.softplus(-target_sign * selected_pred_diff / temperature).mean()
    
    
def train(epoch):
    print(f'Train Epoch {epoch}')
    tr_loss = 0
    tr_huber_loss = 0
    tr_ranking_loss = 0
    nb_tr_examples, nb_tr_steps = 0, 0
    model.train()
    
    for idx, batch in tqdm(enumerate(training_loader), leave=False, total=len(training_loader), desc='Train'):
    # for idx, batch in enumerate(training_loader):
        input_ids1, input_mask1, input_ids2, input_mask2, pos, pH, Temp, labels, wt_sequences, mut_sequences = batch
        input_ids1 = input_ids1.to(device)    
        input_mask1 = input_mask1.to(device)
        
        input_ids2 = input_ids2.to(device)    
        input_mask2 = input_mask2.to(device)
        
        labels = labels.to(device)
        pos = pos.to(device)
        pH = pH.to(device)
        Temp = Temp.to(device)
        logits = model(input_ids1, input_mask1, input_ids2, input_mask2, pos = pos, pH = pH, Temp = Temp, seqs1 = wt_sequences, seqs2 = mut_sequences)
        huber_loss = torch.nn.functional.smooth_l1_loss(logits, labels)
        ranking_loss = pairwise_ranking_loss(
            logits,
            labels,
            label_margin=ranking_label_margin,
            temperature=ranking_temperature,
        )
        loss = huber_loss + ranking_loss_weight * ranking_loss
        
        tr_loss += loss.item()
        tr_huber_loss += huber_loss.item()
        tr_ranking_loss += ranking_loss.item()

        nb_tr_steps += 1
        nb_tr_examples += labels.size(0)*1

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            parameters=[p for p in model.parameters() if p.requires_grad], max_norm=max_grad_norm
        )
        optimizer.step()
        scheduler.step()

    epoch_loss = tr_loss / nb_tr_steps
    epoch_huber_loss = tr_huber_loss / nb_tr_steps
    epoch_ranking_loss = tr_ranking_loss / nb_tr_steps
    print(f"Training loss epoch: {epoch_loss}")
    print(f"Training huber loss epoch: {epoch_huber_loss}")
    print(f"Training ranking loss epoch: {epoch_ranking_loss}")
    return epoch_loss, epoch_huber_loss, epoch_ranking_loss

def valid(model, testing_loader):
    model.eval()
    
    eval_loss = 0
    nb_eval_examples, nb_eval_steps = 0, 0
    dir_eval_preds, dir_eval_labels = [], []
    rev_eval_preds, rev_eval_labels = [], []
    
    with torch.no_grad():
        # for idx, batch in tqdm(enumerate(testing_loader), leave=False, total=len(testing_loader), desc='Train'):
        for idx, batch in enumerate(testing_loader):
            input_ids1, input_mask1, input_ids2, input_mask2, pos, pH, Temp, labels, wt_sequences, mut_sequences = batch
            input_ids1 = input_ids1.to(device)    
            input_mask1 = input_mask1.to(device)

            input_ids2 = input_ids2.to(device)    
            input_mask2 = input_mask2.to(device)
            
            labels = labels.to(device)
            pos = pos.to(device)
            pH = pH.to(device)
            Temp = Temp.to(device)
            logits = model(input_ids1, input_mask1, input_ids2, input_mask2, pos = pos, pH = pH, Temp = Temp, seqs1 = wt_sequences, seqs2 = mut_sequences)       
            loss = torch.nn.functional.smooth_l1_loss(logits, labels)
            eval_loss += loss.item()

            nb_eval_steps += 1
            nb_eval_examples += labels.size(0)

            dir_eval_labels.extend(labels.cpu().detach())
            dir_eval_preds.extend(logits.cpu().detach())
        
        # for idx, batch in tqdm(enumerate(testing_loader), leave=False, total=len(testing_loader), desc='Rev'):
        for idx, batch in enumerate(testing_loader):
            input_ids1, input_mask1, input_ids2, input_mask2, pos, pH, Temp, labels, wt_sequences, mut_sequences = batch
            input_ids1 = input_ids1.to(device)    
            input_mask1 = input_mask1.to(device)

            input_ids2 = input_ids2.to(device)    
            input_mask2 = input_mask2.to(device)
            
            labels = labels.to(device)
            labels = -labels
            pos = pos.to(device)
            pH = pH.to(device)
            Temp = Temp.to(device)
            logits = model(input_ids2, input_mask2, input_ids1, input_mask1, pos = pos, pH = pH, Temp = Temp, seqs1 = mut_sequences, seqs2 = wt_sequences)       
            loss = torch.nn.functional.smooth_l1_loss(logits, labels)
            eval_loss += loss.item()

            nb_eval_steps += 1
            nb_eval_examples += labels.size(0)

            rev_eval_labels.extend(labels.cpu().detach())
            rev_eval_preds.extend(logits.cpu().detach())
    
    dir_labels = [id.item() for id in dir_eval_labels]
    dir_predictions = [id.item() for id in dir_eval_preds]
    
    rev_labels = [id.item() for id in rev_eval_labels]
    rev_predictions = [id.item() for id in rev_eval_preds]
    
    eval_loss = eval_loss / nb_eval_steps
    print(f"Validation Loss: {eval_loss}")

    return eval_loss, dir_labels, dir_predictions, rev_labels, rev_predictions

set_random_seed(77)
RUN_NAME, RUN_DIR, CONSOLE_LOG_PATH = setup_run_logging('dTm_LocalTransformer_AntiSym_rank')
model_name_or_path = './weights/esm2_t33_650M_UR50D/'
tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
esm_model = AutoModel.from_pretrained(model_name_or_path)

model = ESM_FTModel()
print(model)
print(f'model_type = {model.model_type}')
print(f'window = {model.local_window}')
print(f'topk = {model.local_topk}')
print(f'max_tokens = {model.local_max_tokens}')
print(f'd_model = {model.local_d_model}')
print(f'n_layers = {model.local_n_layers}')
print(f'n_heads = {model.local_n_heads}')
print(f'dropout = {model.local_dropout}')

EPOCHS = 8
device = 'cuda' if torch.cuda.is_available() else 'cpu'
train_csv = './dataset/multi_muts/processed/mmseqs25_split_dTm_single_guard/dTm_train_single_plus_multi_mmseqs25.csv'
full_df = pd.read_csv(train_csv)

train_df = full_df
train_ds = ProteinDataset(train_df)
model.to(device)

lr = 3e-4
weight_decay = 1e-4
max_grad_norm = 1.0
ranking_loss_weight = 0.1
ranking_label_margin = 0.5
ranking_temperature = 1.0
print(f'ranking_loss_weight = {ranking_loss_weight}')
print(f'ranking_label_margin = {ranking_label_margin}')
print(f'ranking_temperature = {ranking_temperature}')
optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=lr,
    weight_decay=weight_decay
)

training_loader = DataLoader(train_ds, batch_size=128, num_workers=0, collate_fn=collate_fn, shuffle=True)
TRAIN_PASSES_PER_EPOCH = 1
total_training_steps = len(training_loader) * TRAIN_PASSES_PER_EPOCH * EPOCHS
warmup_steps = max(1, int(0.1 * total_training_steps))
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_training_steps,
)
esm_cache_pack_file = prewarm_esm_cache(model, [train_ds], device, batch_size=5000)
offload_frozen_esm_backbone(model)

CONFIG_PATH = os.path.join(RUN_DIR, 'config.json')
METRICS_PATH = os.path.join(RUN_DIR, 'metrics.csv')
config = {
    'run_name': RUN_NAME,
    'console_log_path': CONSOLE_LOG_PATH,
    'script': 'dTm_LocalTransformer_AntiSym_rank.py',
    'model_type': model.model_type,
    'window': model.local_window,
    'topk': model.local_topk,
    'max_tokens': model.local_max_tokens,
    'd_model': model.local_d_model,
    'n_layers': model.local_n_layers,
    'n_heads': model.local_n_heads,
    'dropout': model.local_dropout,
    'model_name_or_path': model_name_or_path,
    'esm_cache_dir': model.esm_cache_dir,
    'esm_cache_pack_file': esm_cache_pack_file,
    'seed': 77,
    'epochs': EPOCHS,
    'device': device,
    'train_csv': train_csv,
    'batch_size': 128,
    'initial_lr': lr,
    'weight_decay': weight_decay,
    'max_grad_norm': max_grad_norm,
    'loss': 'smooth_l1_loss + ranking_loss_weight * pairwise_ranking_loss',
    'ranking_loss_weight': ranking_loss_weight,
    'ranking_label_margin': ranking_label_margin,
    'ranking_temperature': ranking_temperature,
    'warmup_steps': warmup_steps,
    'total_training_steps': total_training_steps,
    'train_only': True,
    'steps_per_epoch': len(training_loader),
    'train_size': len(train_df),
}
save_json(CONFIG_PATH, config)
print(f'Run directory: {RUN_DIR}')
print(f'Console log: {CONSOLE_LOG_PATH}')
print(f'Metrics CSV: {METRICS_PATH}')

for epoch in range(EPOCHS):
    train_loss, train_huber_loss, train_ranking_loss = train(epoch)
    append_metrics(METRICS_PATH, {
        'epoch': epoch,
        'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'train_loss': train_loss,
        'train_huber_loss': train_huber_loss,
        'train_ranking_loss': train_ranking_loss,
        'learning_rate': float(optimizer.param_groups[0]['lr']),
    })
    print()

os.makedirs('./weights', exist_ok=True)
final_checkpoint = './weights/single_dTm_LocalTransformer_AntiSym_rank_final.pt'
torch.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'epoch': EPOCHS - 1,
    'config': config,
}, final_checkpoint)
print(f'Saved final checkpoint: {final_checkpoint}')
