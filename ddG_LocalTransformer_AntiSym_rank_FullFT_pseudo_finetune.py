from fullft_pseudo_finetune_common import run


TASK_DEFAULTS = {
    'description': 'Fine-tune ddG LocalTransformer FullFT checkpoints on true ddG plus en_ddG pseudo labels.',
    'script_name': 'ddG_LocalTransformer_AntiSym_rank_FullFT_pseudo_finetune.py',
    'run_prefix': 'ddG_LocalTransformer_AntiSym_rank_FullFT_pseudo_finetune',
    'architecture_script': 'ddG_LocalTransformer_AntiSym_rank_FullFT.py',
    'pretrained_checkpoint': './weights/single_ddG_LocalTransformer_AntiSym_rank_FullFT_final.pt',
    'task': 'ddG',
    'target_col': 'ddG',
    'pseudo_col': 'en_ddG',
    'companion_col': 'dTm',
    'train_csv': [
        './dataset/multi_muts/processed/mmseqs25_split_ddG_single_guard/ddG_train_single_plus_multi_mmseqs25_dTm_pseudo.csv',
        './dataset/multi_muts/processed/mmseqs25_split_dTm_single_guard/dTm_train_single_plus_multi_mmseqs25_ddG_pseudo.csv',
    ],
    'eval_csv': [
        './dataset/Test_S461/S461.csv',
        './dataset/multi_muts/processed/mmseqs25_split_ddG_single_guard/multi_ddG_mmseqs25_test.csv',
    ],
    'default_temp': 25.0,
    'lr': 5e-6,
    'epochs': 2,
    'selection_metric': 'all_scc',
    'output_prefix': 'single_ddG_LocalTransformer_AntiSym_rank_FullFT_pseudo_finetune',
    # 'pseudo_single_weight': 0.2,
    # 'pseudo_multi_weight':0.1
}


if __name__ == '__main__':
    run(TASK_DEFAULTS)
