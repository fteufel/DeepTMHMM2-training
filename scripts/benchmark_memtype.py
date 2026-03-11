"""
Benchmark membrane type prediction performance.

Uses validation set to find classification thresholds, then 
evaluates performance on the test set.
"""
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from deeptmhmm2.utils.dataset import parse_threeline_fasta
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef

MODEL_DIR = None # set this to the model checkpoints to evaluate

PREDS = [
    f'{MODEL_DIR}/t1v0/last_preds/test_preds.csv',
    f'{MODEL_DIR}/t2v1/last_preds/test_preds.csv',
    f'{MODEL_DIR}/t3v2/last_preds/test_preds.csv',
    f'{MODEL_DIR}/t4v3/last_preds/test_preds.csv',
    f'{MODEL_DIR}/t0v4/last_preds/test_preds.csv',
]

VAL_PREDS = [
    f'{MODEL_DIR}/v0t1/last_preds/val_preds.csv',
    f'{MODEL_DIR}/v1t2/last_preds/val_preds.csv',
    f'{MODEL_DIR}/v2t3/last_preds/val_preds.csv',
    f'{MODEL_DIR}/v3t4/last_preds/val_preds.csv',
    f'{MODEL_DIR}/v4t0/last_preds/val_preds.csv'
]
FIND_OPTIMIZED_THRESHOLDS = True


DEEPTM_FOLD_TABLE = 'data/split_reduced/all_split.csv'
DEEPTM_ALPHA = 'data/split_reduced/fasta/alpha.3line.fasta'
DEEPTM_BETA = 'data/split_reduced/fasta/beta.3line.fasta'
DEEPTM_SP = 'data/split_reduced/fasta/sp.3line.fasta'
DEEPTM_TP = 'data/split_reduced/fasta/tp.3line.fasta'
DEEPTM_SOLUBLE = 'data/split_reduced/fasta/soluble.3line.fasta'

def find_best_threshold(y_true, y_logit, num_steps=100):
    best_mcc = -1
    best_threshold = 0.5
    thresholds = np.linspace(0, 1, num_steps)
    for t in thresholds:
        y_pred = (y_logit >= t).astype(int)
        mcc = matthews_corrcoef(y_true, y_pred)
        if mcc > best_mcc:
            best_mcc = mcc
            best_threshold = t
    return best_threshold, best_mcc

def mcc_with_delta_se(y_true, y_pred):
    """
    Binary MCC with delta-method standard error.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    n = len(y_true)
    if n == 0:
        return 0.0, 0.0

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))

    # Proportions
    p = np.array([tp, fp, fn, tn], dtype=float) / n
    p_tp, p_fp, p_fn, p_tn = p

    # MCC value
    num = p_tp * p_tn - p_fp * p_fn
    denom_sq = (p_tp + p_fp) * (p_tp + p_fn) * (p_tn + p_fp) * (p_tn + p_fn)
    if denom_sq == 0:
        return 0.0, 0.0
    
    denom = np.sqrt(denom_sq)
    mcc = num / denom

    # ---- Gradient via delta method (symbolic differentiation) ----
    A = (p_tp + p_fp)
    B = (p_tp + p_fn)
    C = (p_tn + p_fp)
    D = (p_tn + p_fn)

    dnum_dp = np.array([p_tn, -p_fn, -p_fp, p_tp])

    d_denom_sq_dp = np.array([
        (B*C*D) + (A*C*D),      # d/d p_tp
        (B*C*D) + (A*B*D),      # d/d p_fp
        (A*C*D) + (A*B*C),      # d/d p_fn
        (A*B*D) + (A*B*C),      # d/d p_tn
    ])
    
    dden_dp = (0.5 / denom) * d_denom_sq_dp
    
    g = (dnum_dp * denom - num * dden_dp) / denom_sq

    # Multinomial covariance
    Sigma = np.diag(p) - np.outer(p, p)

    # Variance of MCC
    var_mcc = (g @ Sigma @ g) / n
    se = np.sqrt(max(var_mcc, 0.0))

    return mcc, se

def benchmark(deeptm_preds, out_dir):

    #
    # 1. load the deeptm dataset and preds
    #
    all_identifiers = []
    all_sequences = []
    all_labels = []
    for filename in [DEEPTM_ALPHA, DEEPTM_BETA, DEEPTM_SP, DEEPTM_TP, DEEPTM_SOLUBLE]:
        identifiers, sequences, labels = parse_threeline_fasta(filename)
        for i, s, l in zip(identifiers, sequences, labels):
            assert len(s) == len(l), f'Length mismatch in {i}'
        all_identifiers.extend(identifiers)
        all_sequences.extend(sequences)
        all_labels.extend(labels)

    # build a dataframe
    df = pd.DataFrame({'identifier': all_identifiers, 'sequence': all_sequences, 'label': all_labels})
    df['ID'] = df['identifier'].str.split('|').str[0].str[1:] # cut ">"
    df['protein_type'] = df['identifier'].str.split('|').str[1]
    df['membrane_type'] = df['identifier'].str.split('|').str[2]

    print(f'Loaded {len(df)} sequences.')
    # merge with the split file
    split_df = pd.read_csv(DEEPTM_FOLD_TABLE)
    df_benchmark = df.merge(split_df, right_on='AC', left_on='ID', how='inner')

    #
    # 2. load the DeepTM predictions and add them to the dataframe
    #
    all_folds = []
    for filename in deeptm_preds:
        df_fold = pd.read_csv(filename, index_col=0)
        all_folds.append(df_fold)

    df_pred = pd.concat(all_folds, axis=0)
    df_pred['AC'] = df_pred.index

    # Load validation predictions and merge
    all_val_folds = []
    for filename in VAL_PREDS:
        df_val_fold = pd.read_csv(filename, index_col=0)
        all_val_folds.append(df_val_fold)
    df_val_pred = pd.concat(all_val_folds, axis=0)
    df_val_pred['AC'] = df_val_pred.index
    # Merge validation preds, add _logit_val columns
    for col in df_val_pred.columns:
        if col.endswith('_logit'):
            df_val_pred[col.replace('_logit', '_logit_val')] = df_val_pred[col]
    df_benchmark = df_benchmark.merge(
        df_val_pred[[c for c in df_val_pred.columns if c.endswith('_logit_val')] + ['AC']],
        left_on='ID', right_on='AC', how='left'
    )

    df_benchmark = df_benchmark.merge(df_pred, left_on='ID', right_on='AC', how='left')

    # drop soluble/tp/sp proteins
    df_benchmark = df_benchmark.loc[~df_benchmark['protein_type'].isin(['I', 'S', 'T'])]
    
    all_label_names = [x.removesuffix('_logit') for x in df_benchmark.columns if x.endswith('_logit')]

    # Find optimal thresholds using validation set
    thresholds = {}
    for label in all_label_names:
        val_logits = df_benchmark[label + '_logit_val'].values
        val_true = df_benchmark[label + '_true'].values
        best_threshold, _ = find_best_threshold(val_true, val_logits)
        thresholds[label] = best_threshold

    if not FIND_OPTIMIZED_THRESHOLDS:
        # Prepare per-class thresholds (default 0.5) --- IGNORE ---
        thresholds = {label: 0.5 for label in all_label_names}

    # compare logit and true column for each label value, compute AUC, AUPRC and MCC
    metrics = {}
    n_total = len(df_benchmark)
    for label in all_label_names:

        if df_benchmark[label + '_true'].sum() == 0:
            print(f'No true labels for {label}, skipping.')
            continue
        
        y_true = df_benchmark[label + '_true'].values
        y_logit = df_benchmark[label + '_logit'].values
        
        metrics[f'{label}_true_count'] = df_benchmark[label + '_true'].sum()
        metrics[f'{label}_auroc'] = roc_auc_score(
            y_true, 
            y_logit
        )

        metrics[f'{label}_auprc'] = average_precision_score(
            y_true, 
            y_logit
        )
        
        p = df_benchmark[label + '_true'].mean()
        metrics[f'{label}_frac_positive'] = p

        # Compute MCC using optimized threshold
        pred_binary = (y_logit >= thresholds[label]).astype(int)
        mcc, mcc_err = mcc_with_delta_se(y_true, pred_binary)
        metrics[f'{label}_mcc'] = mcc
        metrics[f'{label}_mcc_err'] = mcc_err


    # print the metrics
    print('Metrics:')

    print('AUROC')
    for k, v in metrics.items():
        if '_auroc' in k and not '_err' in k:
            print(f'{k}: {v:.4f}')

    print('AUPRC')
    for k, v in metrics.items():
        if '_auprc' in k and not '_err' in k:
            print(f'{k}: {v:.4f}')

    print('Fraction positive')
    for k, v in metrics.items():
        if '_frac_positive' in k and not '_err' in k:
            print(f'{k}: {v:.4f}')

    print('MCC')
    for k, v in metrics.items():
        if '_mcc' in k and not '_err' in k:
            label = k.removesuffix('_mcc')
            err = metrics.get(f'{k}_err', 0)
            print(f'{k}: {v:.4f}\tError: {err:.4f}\tThreshold: {thresholds[label]:.4f}\tTrue Count: {metrics[f"{label}_true_count"]}')


    for k, v in metrics.items():
        if '_mcc' in k and not '_err' in k:
            label = k.removesuffix('_mcc')
            err = metrics.get(f'{k}_err', 0)
            print(f'{k},{v:.4f},{err:.4f},{thresholds[label]:.4f},{metrics[f"{label}_true_count"]}')

    return metrics


if __name__ == '__main__':
    metrics = benchmark(PREDS, 'figures')
