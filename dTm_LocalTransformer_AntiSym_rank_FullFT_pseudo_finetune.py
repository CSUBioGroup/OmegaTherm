from fullft_pseudo_finetune_common import run


TASK_DEFAULTS = {
    'description': 'Fine-tune dTm LocalTransformer FullFT checkpoints on true dTm plus en_dTm pseudo labels.',
    'script_name': 'dTm_LocalTransformer_AntiSym_rank_FullFT_pseudo_finetune.py',
    'run_prefix': 'dTm_LocalTransformer_AntiSym_rank_FullFT_pseudo_finetune',
    'architecture_script': 'dTm_LocalTransformer_AntiSym_rank_FullFT.py',
    'pretrained_checkpoint': './weights/single_dTm_LocalTransformer_AntiSym_rank_FullFT_final.pt',
    'task': 'dTm',
    'target_col': 'dTm',
    'pseudo_col': 'en_dTm',
    'companion_col': 'ddG',
    'train_csv': [
        './dataset/multi_muts/processed/mmseqs25_split_dTm_single_guard/dTm_train_single_plus_multi_mmseqs25_ddG_pseudo.csv',
        './dataset/multi_muts/processed/mmseqs25_split_ddG_single_guard/ddG_train_single_plus_multi_mmseqs25_dTm_pseudo.csv',
    ],
    'eval_csv': [
        './dataset/Test_S571/S571.csv',
        './dataset/multi_muts/processed/mmseqs25_split_dTm_single_guard/multi_dTm_mmseqs25_test.csv',
    ],
    'default_temp': 25.0,
    'lr': 1e-5,
    'epochs': 2,
    'selection_metric': 'dir_scc',
    'output_prefix': 'single_dTm_LocalTransformer_AntiSym_rank_FullFT_pseudo_finetune',
    # 'pseudo_single_weight': 0.2,
    # 'pseudo_multi_weight':0.1
}


if __name__ == '__main__':
    run(TASK_DEFAULTS)
