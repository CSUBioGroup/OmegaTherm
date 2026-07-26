import random
from collections import Counter
from tqdm.auto import tqdm, trange

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset
import torch.nn.functional as F

import numpy as np
import pandas as pd

import datetime
import json
import os
import scipy
import sys
from scipy import stats
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup, set_seed, AutoModel
from tqdm.auto import tqdm

import pickle as pkl
from Bio import PDB
from Bio.PDB import PDBIO, Select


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

        self.trans_q_list = nn.ModuleList([nn.Linear(in_dim, hidden_dim, bias=False) for _ in range(head)])
        self.trans_k_list = nn.ModuleList([nn.Linear(in_dim, hidden_dim, bias=False) for _ in range(head)])
        self.trans_v_list = nn.ModuleList([nn.Linear(in_dim, hidden_dim, bias=False) for _ in range(head)])

        self.concat_trans = nn.Linear((hidden_dim)*head, hidden_dim, bias=False)

        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim*2),
            nn.ReLU(),
            nn.Linear(hidden_dim*2, hidden_dim)
        )
        self.layernorm = nn.LayerNorm(hidden_dim)

    def forward(self, mut_emd, nb_emd):
        mut_emd = mut_emd.unsqueeze(1)
        # print(mut_emd.size(), nb_emd.size())
        multi_output = []
        for i in range(self.head):
            q = self.trans_q_list[i](nb_emd)
            k = self.trans_k_list[i](mut_emd)
            v = self.trans_v_list[i](nb_emd)
            # print(f'q-{q.size()}, k-{k.size()}, v-{v.size()}')
            # print(f'q*k-{(torch.mul(q, k)/torch.sqrt(torch.tensor(1280.0))).size()}')
            att = torch.sum(torch.mul(q, k)/torch.sqrt(torch.tensor(1280.0)), dim=-1, keepdim=True)
            alpha = F.softmax(att, dim=1)
            # print(alpha)
            tp = v*alpha
            # print(f'v-{v.size()}, alpha-{alpha.size()}, tp-{tp.size()}')
            
            multi_output.append(tp)

        multi_output = torch.cat(multi_output, dim=-1)
        # print('mt', multi_output.size())
        multi_output = self.concat_trans(multi_output)
        multi_output = self.layernorm(multi_output + nb_emd)
        multi_output = self.layernorm(self.ff(multi_output)+multi_output)
        # print('mt', multi_output.size())
        return multi_output

class ESM_FTModel(nn.Module):
    def __init__(self):
        super(ESM_FTModel, self).__init__()
        self.pre_model = esm_model
        for param in self.pre_model.parameters():
            param.requires_grad = False
        
        self.const_cls1 = torch.nn.Parameter(torch.ones((1,1280)))
        self.const_cls2 = torch.nn.Parameter(-1 * torch.ones((1,1280)))
        self.corss_att = Cross_Att(1280, 1280, 1)
        
        self.trans_esm = nn.Sequential(nn.LayerNorm(1280*3), nn.Dropout(0.2))
        # self.trans_esm = nn.Sequential(nn.Linear(1280*3, 1280*3), nn.ReLU(), nn.Linear(1280*3, 1280*3), nn.LayerNorm(1280*3), nn.Dropout(0.2))
        self.trans_env = nn.Linear(2, 2)
        self.classifier = nn.Sequential(nn.Linear(1280*3+2, 1))

    def aggregate_site_features(self, hidden_states, contact, pos):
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

    def forward(self, token_ids1, token_mask1, token_ids2, token_mask2, pos, pH, Temp):
        # print(token_ids1.size(), token_mask1.size(), token_ids2.size(), token_mask2.size(), pos.size())
        outputs1 = self.pre_model(input_ids=token_ids1, attention_mask=token_mask1, output_hidden_states = True, output_attentions=True)
        attentions1 = torch.stack(outputs1.attentions, dim=1)
        contact1 = self.pre_model.contact_head(tokens=token_ids1, attentions=attentions1)
        mask_eye1 = ~torch.eye(contact1.size(1), device=pos.device).bool()
        contact1 = contact1*mask_eye1
        
        outputs2 = self.pre_model(input_ids=token_ids2, attention_mask=token_mask2, output_hidden_states = True, output_attentions=True)
        attentions2 = torch.stack(outputs2.attentions, dim=1)
        contact2 = self.pre_model.contact_head(tokens=token_ids2, attentions=attentions2)
        mask_eye2 = ~torch.eye(contact2.size(1), device=pos.device).bool()
        contact2 = contact2*mask_eye2
        
        outputs1_cls = outputs1.hidden_states[-1][:, 0] # [2, 1280]
        outputs2_cls = outputs2.hidden_states[-1][:, 0]
        outputs1_pos, outputs1_nb = self.aggregate_site_features(outputs1.hidden_states[-1], contact1, pos)
        outputs2_pos, outputs2_nb = self.aggregate_site_features(outputs2.hidden_states[-1], contact2, pos)
        
        # Pos_Cat_Cls
        cls_out = self.const_cls1 * outputs1_cls + self.const_cls2 * outputs2_cls
        pos_out = self.const_cls1 * outputs1_pos + self.const_cls2 * outputs2_pos
        nb_out = self.const_cls1 * outputs1_nb + self.const_cls2 * outputs2_nb
        
        outputs = self.trans_esm(torch.cat([cls_out, pos_out, nb_out], axis = -1))
        envs = self.trans_env(torch.cat([pH, Temp], axis=-1))
        logits = self.classifier(torch.cat([outputs, envs], axis=-1))
        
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
        #                         'ddG': df['ddG'].tolist()+(-df['ddG']).tolist()})
        self.tokenizer = tokenizer

    def __getitem__(self, idx):
        tokens_wt = self.tokenizer.encode_plus(
            self.df.iloc[idx]['wt_seq'],
            padding=True,
            truncation=True,
            max_length=600, #1022, 600
            return_tensors='pt')
        tokens_wt_ids = tokens_wt['input_ids'].squeeze(0)
        tokens_wt_mask = tokens_wt['attention_mask'].squeeze(0)
        
        
        tokens_mt = self.tokenizer.encode_plus(
            self.df.iloc[idx]['mut_seq'],
            padding=True,
            truncation=True,
            max_length=600, #1022, 600
            return_tensors='pt')
        tokens_mt_ids = tokens_mt['input_ids'].squeeze(0)
        tokens_mt_mask = tokens_mt['attention_mask'].squeeze(0)
        
        pos = torch.from_numpy(np.array(np.where(np.array(list(self.df.iloc[idx]['wt_seq']))!=np.array(list(self.df.iloc[idx]['mut_seq'])))[0].tolist()))
        
        assert len(pos)>0
        
        pH = torch.tensor(self.df.iloc[idx]["pH"]).float()
        pH = torch.clamp(pH, 0, 11)
        temperature = torch.tensor(self.df.iloc[idx]["temp"]).float() / 10
        temperature = torch.clamp(temperature, 0, 12)
        
        return tokens_wt_ids, tokens_wt_mask, tokens_mt_ids, tokens_mt_mask, pos, torch.FloatTensor([pH]), torch.FloatTensor([temperature]), torch.FloatTensor([self.df.iloc[idx]['ddG']])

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

    wt_input_ids = torch.nn.utils.rnn.pad_sequence(wt_input_ids, batch_first=True, padding_value=1)
    wt_attention_mask = torch.nn.utils.rnn.pad_sequence(wt_attention_mask, batch_first=True, padding_value=1)

    mut_input_ids = torch.nn.utils.rnn.pad_sequence(mut_input_ids, batch_first=True, padding_value=1)
    mut_attention_mask = torch.nn.utils.rnn.pad_sequence(mut_attention_mask, batch_first=True, padding_value=1)
    
    return wt_input_ids, wt_attention_mask, mut_input_ids, mut_attention_mask, pos, pH, Temp, label
    
    
def train(epoch):
    print(f'Train Epoch {epoch}')
    tr_loss = 0
    nb_tr_examples, nb_tr_steps = 0, 0
    model.train()
    
    for idx, batch in tqdm(enumerate(training_loader), leave=False, total=len(training_loader), desc='light PLM'):
    # for idx, batch in enumerate(training_loader):
        input_ids1, input_mask1, input_ids2, input_mask2, pos, pH, Temp, labels = batch
        input_ids1 = input_ids1.to(device)    
        input_mask1 = input_mask1.to(device)
        
        input_ids2 = input_ids2.to(device)    
        input_mask2 = input_mask2.to(device)
        
        labels = labels.to(device)
        pos = pos.to(device)
        pH = pH.to(device)
        Temp = Temp.to(device)
        logits = model(input_ids1, input_mask1, input_ids2, input_mask2, pos = pos, pH = pH, Temp = Temp)
        loss = torch.nn.functional.mse_loss(logits, labels)
        # rev_logits = model(input_ids2, input_mask2, input_ids1, input_mask1, pos = pos, pH = pH, Temp = Temp)
        # print(logits.size(), rev_logits.size()) 
        # print(labels)
        # print(labels.size(), (-labels).size())
        # print(torch.cat([logits, rev_logits]).size())
        # print(torch.cat([labels, -labels]).size())
        # loss = torch.nn.functional.mse_loss(torch.cat([logits, rev_logits]), torch.cat([labels, -labels]))
        
        tr_loss += loss.item()

        nb_tr_steps += 1
        nb_tr_examples += labels.size(0)*1

        torch.nn.utils.clip_grad_norm_(
            parameters=model.parameters(), max_norm=0.1
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    scheduler.step()

    epoch_loss = tr_loss / nb_tr_steps
    print(f"Training loss epoch: {epoch_loss}")
    return epoch_loss

def valid(model, testing_loader):
    model.eval()
    
    eval_loss = 0
    nb_eval_examples, nb_eval_steps = 0, 0
    dir_eval_preds, dir_eval_labels = [], []
    rev_eval_preds, rev_eval_labels = [], []
    
    with torch.no_grad():
        # for idx, batch in tqdm(enumerate(testing_loader), leave=False, total=len(testing_loader), desc='light PLM'):
        for idx, batch in enumerate(testing_loader):
            input_ids1, input_mask1, input_ids2, input_mask2, pos, pH, Temp, labels = batch
            input_ids1 = input_ids1.to(device)    
            input_mask1 = input_mask1.to(device)

            input_ids2 = input_ids2.to(device)    
            input_mask2 = input_mask2.to(device)
            
            labels = labels.to(device)
            pos = pos.to(device)
            pH = pH.to(device)
            Temp = Temp.to(device)
            logits = model(input_ids1, input_mask1, input_ids2, input_mask2, pos = pos, pH = pH, Temp = Temp)       
            loss = torch.nn.functional.mse_loss(logits, labels)
            eval_loss += loss.item()

            nb_eval_steps += 1
            nb_eval_examples += labels.size(0)

            dir_eval_labels.extend(labels.cpu().detach())
            dir_eval_preds.extend(logits.cpu().detach())
        
        # for idx, batch in tqdm(enumerate(testing_loader), leave=False, total=len(testing_loader), desc='Rev'):
        for idx, batch in enumerate(testing_loader):
            input_ids1, input_mask1, input_ids2, input_mask2, pos, pH, Temp, labels = batch
            input_ids1 = input_ids1.to(device)    
            input_mask1 = input_mask1.to(device)

            input_ids2 = input_ids2.to(device)    
            input_mask2 = input_mask2.to(device)
            
            labels = labels.to(device)
            labels = -labels
            pos = pos.to(device)
            pH = pH.to(device)
            Temp = Temp.to(device)
            logits = model(input_ids2, input_mask2, input_ids1, input_mask1, pos = pos, pH = pH, Temp = Temp)       
            loss = torch.nn.functional.mse_loss(logits, labels)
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
RUN_NAME, RUN_DIR, CONSOLE_LOG_PATH = setup_run_logging('ddG_light_plm')
model_name_or_path = './weights/esm2_t33_650M_UR50D/'
tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
esm_model = AutoModel.from_pretrained(model_name_or_path)

model = ESM_FTModel()
# for param in model.pre_model.encoder.layer[-2].parameters():
#     param.requires_grad = True
# model.load_state_dict(checkpoint['model_state_dict'], strict=False)

print(model)

EPOCHS = 8
device = 'cuda' if torch.cuda.is_available() else 'cpu'
train_csv = './dataset/Train_ddG/S8754.csv'
full_df = pd.read_csv(train_csv)

all_preds = {}
all_true = {}

train_df = full_df
train_ds = ProteinDataset(train_df)
model.to(device) 

# lr = (3e-4)/1
# optimizer = torch.optim.AdamW(params=model.parameters(), lr=lr)
# scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, steps_per_epoch=len(training_loader), epochs=2*2)

lr = (3e-4)/1
optimizer = torch.optim.AdamW(params=model.parameters(), lr=lr)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
training_loader = DataLoader(train_ds, batch_size=1, num_workers = 0, collate_fn=collate_fn, shuffle = True)

CONFIG_PATH = os.path.join(RUN_DIR, 'config.json')
METRICS_PATH = os.path.join(RUN_DIR, 'metrics.csv')
config = {
    'run_name': RUN_NAME,
    'console_log_path': CONSOLE_LOG_PATH,
    'script': 'ddG_light_plm.py',
    'model_name_or_path': model_name_or_path,
    'seed': 77,
    'epochs': EPOCHS,
    'device': device,
    'train_csv': train_csv,
    'batch_size': 1,
    'initial_lr': lr,
    'train_only': True,
    'steps_per_epoch': len(training_loader),
    'train_size': len(train_df),
}
save_json(CONFIG_PATH, config)
print(f'Run directory: {RUN_DIR}')
print(f'Console log: {CONSOLE_LOG_PATH}')
print(f'Metrics CSV: {METRICS_PATH}')

for epoch in range(EPOCHS):
    if epoch==2:
        for param in model.pre_model.parameters():
            param.requires_grad = True
        # lr = (1e-5)/1
        lr = 5e-6
        optimizer = torch.optim.AdamW(params=model.parameters(), lr=lr)
        # scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, steps_per_epoch=len(training_loader), epochs=(EPOCHS-2)*2)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
    
    if epoch==8:
        lr = 1e-6
        optimizer = torch.optim.AdamW(params=model.parameters(), lr=lr)
        # scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, steps_per_epoch=len(training_loader), epochs=(EPOCHS)*2)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
    
    train_loss = train(epoch)
    time2 = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f'Epoch {epoch} {time2}')
    append_metrics(METRICS_PATH, {
        'epoch': epoch,
        'timestamp': time2,
        'train_loss': train_loss,
        'learning_rate': float(optimizer.param_groups[0]['lr']),
    })
    print()

os.makedirs('./weights', exist_ok=True)
final_checkpoint = './weights/single_ddG_light_plm_NB30_final.pt'
torch.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'epoch': EPOCHS - 1,
    'config': config,
}, final_checkpoint)
print(f'Saved final checkpoint: {final_checkpoint}')
