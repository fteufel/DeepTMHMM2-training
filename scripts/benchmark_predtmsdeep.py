"""
Computes benchmark performance:

- cross-validation
- subset vs. PredTMSDeep
- subset vs. DeepTMHMM 1
- subset vs. SignalP 6.0

DeepTMHMM 2 is abbreviated as DeepTM in the code.
"""
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from deeptmhmm2.utils.dataset import parse_threeline_fasta
from deeptmhmm2.utils.metrics import have_equal_topology_with_unknowns
from deeptmhmm2.utils.pred_utils import count_segments
import ast
import os




base_path = 'deeptm_runs/'
DEEPTM_PREDS = [
    # NOTE uncomment and set base_path to run any trained model
    # base_path + f't1v0/last_preds/test.preds',
    # base_path + f't2v1/last_preds/test.preds',
    # base_path + f't3v2/last_preds/test.preds',
    # base_path + f't4v3/last_preds/test.preds',
    # base_path + f't0v4/last_preds/test.preds'
    # NOTE these are the cv checkpoints of the final models
    'data/benchmark_methods/deeptmhmm2/topology/t0v4_test_preds.3line',
    'data/benchmark_methods/deeptmhmm2/topology/t1v0_test_preds.3line',
    'data/benchmark_methods/deeptmhmm2/topology/t2v1_test_preds.3line',
    'data/benchmark_methods/deeptmhmm2/topology/t3v2_test_preds.3line',
    'data/benchmark_methods/deeptmhmm2/topology/t4v3_test_preds.3line',    
]


# "blind" post-processing rules to suppress overly long predictions
# for sorting signals that don't have a length cap in the state space.
APPLY_DEEPTM_POSTPROCESSING = True 


DEEPTM_FOLD_TABLE = 'data/split_reduced/all_split.csv'
DEEPTM_ALPHA = 'data/split_reduced/fasta/alpha.3line.fasta'
DEEPTM_BETA = 'data/split_reduced/fasta/beta.3line.fasta'
DEEPTM_SP = 'data/split_reduced/fasta/sp.3line.fasta'
DEEPTM_TP = 'data/split_reduced/fasta/tp.3line.fasta'
DEEPTM_SOLUBLE = 'data/split_reduced/fasta/soluble.3line.fasta'

# PREDTMSDEEP_PREDS = [
#     'data/benchmark_methods/predtmsdeep/cv_1.4lines',
#     'data/benchmark_methods/predtmsdeep/cv_2.4lines',
#     'data/benchmark_methods/predtmsdeep/cv_3.4lines',
#     'data/benchmark_methods/predtmsdeep/cv_4.4lines',
#     'data/benchmark_methods/predtmsdeep/cv_5.4lines',
# ]
PREDTMSDEEP_PREDS= ['data/benchmark_methods/predtmsdeep/predtms-deep.top.crossval_subset']

DEEPTMHMM_PREDS = 'data/benchmark_methods/DeepTMHMM.crossval.top'

SIDE_LABEL_MAPPING = {
  'A': 'a',
  'a': 'b',
  'C': 'a',
  'c': 'b',
  'D': 'b',
  'd': 'a',
  'E': 'a',
  'e': 'b',
  'G': 'a',
  'g': 'b',
  'H': 'a',
  'h': 'b',
  'J': 'a',
  'j': 'b',
  'K': 'a',
  'k': 'b',
  'L': 'a',
  'l': 'b',
  'N': 'a',
  'n': 'b',
  'P': 'a',
  'p': 'b',
  'Q': 'a',
  'q': 'b',
  'T': 'a',
  't': 'b',
  'V': 'a',
  'v': 'b',
  'W': 'a',
  'w': 'b',
  'X': 'b',
  'x': 'a',
  'Y': 'b',
  'y': 'a',
  'Z': 'a',
  'z': 'b',
  '1': 'a',
  '2': 'b',
  '3': 'a',
  '4': 'b',
  '5': 'a',
  '6': 'b',
  '7': 'a',
  '8': 'b',
  ';': 'a',
  '?': 'b',
}

def f1_with_delta_se_from_vectors(y_true, y_pred):
    """
    Binary F1 (positive class = 1) with delta-method standard error.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    n = len(y_true)

    # Confusion matrix counts
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))

    # Proportions
    p = np.array([tp, fp, fn, tn], dtype=float) / n
    p_tp, p_fp, p_fn, p_tn = p

    # F1
    denom = 2 * tp + fp + fn
    f1 = 0.0 if denom == 0 else 2 * tp / denom

    # Delta-method gradient
    D = 2 * p_tp + p_fp + p_fn
    if D == 0:
        return f1, 0.0

    g = np.array([
        2 * (p_fp + p_fn) / D**2,   # dF1 / d p_TP
        -2 * p_tp / D**2,           # dF1 / d p_FP
        -2 * p_tp / D**2,           # dF1 / d p_FN
        0.0                         # dF1 / d p_TN
    ])

    # Multinomial covariance
    Sigma = np.diag(p) - np.outer(p, p)

    # Delta-method variance
    var_f1 = (g @ Sigma @ g) / n
    se = np.sqrt(max(var_f1, 0.0))

    return f1, se


def f1_with_delta_se_from_cm(tp, fp, fn, tn, n):
    """
    Compute F1 and standard error from confusion matrix components using delta method.
    """
    # Proportions
    p = np.array([tp, fp, fn, tn], dtype=float) / n
    p_tp, p_fp, p_fn, p_tn = p

    # F1
    denom = 2 * tp + fp + fn
    f1 = 0.0 if denom == 0 else 2 * tp / denom

    # Delta-method gradient
    D = 2 * p_tp + p_fp + p_fn
    if D == 0:
        return f1, 0.0

    g = np.array([
        2 * (p_fp + p_fn) / D**2,   # dF1 / d p_TP
        -2 * p_tp / D**2,           # dF1 / d p_FP
        -2 * p_tp / D**2,           # dF1 / d p_FN
        0.0                         # dF1 / d p_TN
    ])

    # Multinomial covariance
    Sigma = np.diag(p) - np.outer(p, p)

    # Delta-method variance
    var_f1 = (g @ Sigma @ g) / n
    se = np.sqrt(max(var_f1, 0.0))

    return f1, se

def f1_with_delta_se(sample_is_class, prediction_is_correct):
    """
    Binary F1 (positive class = 1) with delta-method standard error.
    
    Args:
        sample_is_class: 1 if sample belongs to class 1, 0 if class 0 (true labels)
        prediction_is_correct: 1 if prediction is correct for that sample's class, 0 if incorrect
    
    Returns:
        f1: F1 score
        se: Standard error of F1 using delta method
    """
    sample_is_class = np.asarray(sample_is_class)
    prediction_is_correct = np.asarray(prediction_is_correct)
    
    # Construct y_pred: if correct, prediction matches truth; if incorrect, prediction is opposite
    y_true = sample_is_class
    y_pred = np.where(prediction_is_correct == 1, sample_is_class, 1 - sample_is_class)

    n = len(y_true)

    # Confusion matrix counts
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))

    # Proportions
    p = np.array([tp, fp, fn, tn], dtype=float) / n
    p_tp, p_fp, p_fn, p_tn = p

    # F1
    denom = 2 * tp + fp + fn
    f1 = 0.0 if denom == 0 else 2 * tp / denom

    # Delta-method gradient
    D = 2 * p_tp + p_fp + p_fn
    if D == 0:
        return f1, 0.0

    g = np.array([
        2 * (p_fp + p_fn) / D**2,   # dF1 / d p_TP
        -2 * p_tp / D**2,           # dF1 / d p_FP
        -2 * p_tp / D**2,           # dF1 / d p_FN
        0.0                         # dF1 / d p_TN
    ])

    # Multinomial covariance
    Sigma = np.diag(p) - np.outer(p, p)

    # Delta-method variance
    var_f1 = (g @ Sigma @ g) / n
    se = np.sqrt(max(var_f1, 0.0))

    return f1, se


def get_sequence_type_from_labels(labels, ignore_tp=False) -> int:
    """
    This is for plotting confusion matrices.
    """
    if isinstance(labels, list):
        labels = np.array(labels)
    elif isinstance(labels, str):
        labels = np.array([x for x in labels])

    # if there is a B, the sequence is considered a beta barrel
    if "B" in labels:
        return "B" 
    elif "M" in labels:
        if "S" in labels:
            return "M+S"
        elif ">" in labels and not ignore_tp:
            return "M+T"
        else:
            return "M"

    elif "S" in labels:
        return "S"
    elif ">" in labels and not ignore_tp:
        return "T"
    elif '>' in labels and ignore_tp:
        return "I"

    elif ("I"== labels).all():
        return "I"
    elif ("O"== labels).all():
        return "I"
    elif ("a"== labels).all():
        return "I"
    elif ("b"== labels).all():
        return "I"
    
    elif "R" in labels or "F" in labels:
        return "I"
    
    # PredTMSDeep
    elif 'a' in labels and 'b' in labels:
        return "I"
    else:
        raise ValueError(f"Unexpected label - cannot infer type:\n {labels}")


def get_sequence_type_from_labels_temp(labels) -> int:
    """
    For felix to plot
    """
    if isinstance(labels, list):
        labels = np.array(labels)
    elif isinstance(labels, str):
        labels = np.array([x for x in labels])

    # if there is a B, the sequence is considered a beta barrel
    if "B" in labels:
        return "B" 
    elif "M" in labels:
        if "S" in labels:
            if "R" in labels and "F" in labels:
                return "M+S+R+F"
            elif 'R' in labels:
                return "M+S+R"
            elif 'F' in labels:
                return "M+S+F"
            else:
                return "M+S"
        elif ">" in labels:
            if "R" in labels and "F" in labels:
                return "M+T+R+F"
            elif 'R' in labels:
                return "M+T+R"
            elif 'F' in labels:
                return "M+T+F"  
            else:
                return "M+T"
        else:
            if "R" in labels and "F" in labels:
                return "M+R+F"
            elif 'R' in labels:
                return "M+R"
            elif 'F' in labels:
                return "M+F"
            else:
                return "M"

    elif "S" in labels:
        return "S"
    elif ">" in labels:
        return "T"
    elif '>' in labels:
        return "I"

    elif ("I"== labels).all():
        return "I"
    elif ("O"== labels).all():
        return "I"
    elif ("a"== labels).all():
        return "I"
    elif ("b"== labels).all():
        return "I"
    
    elif "R" in labels or "F" in labels:
        return "I"
    
    # PredTMSDeep
    elif 'a' in labels and 'b' in labels:
        return "I"
    else:
        raise ValueError(f"Unexpected label - cannot infer type:\n {labels}")

def get_determined_start(label, skip_pos_0 = True):
    """First position that is not unknown"""
    ends = []
    for i, c in enumerate(label):
        if i == 0 and skip_pos_0:
            continue
        if c not in ['U', 'u', '.']:
            ends.append(i)
            break
    
    return ends[0] if ends else -1




def benchmark(deeptm_preds, out_dir):

    os.makedirs(out_dir, exist_ok=True)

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
    all_identifiers = []
    all_labels = []
    all_preds = []
    for filename in deeptm_preds:
        with open(filename, 'r') as f:
            lines = f.read().splitlines()
            identifiers = lines[::4]
            sequences = lines[1::4]
            labels = lines[2::4]
            preds = lines[3::4]
        all_identifiers.extend(identifiers)
        all_labels.extend(labels)
        all_preds.extend(preds)

    df_pred = pd.DataFrame({'identifier': all_identifiers, 'pred_topology_deeptm': all_preds, 'true_topology': all_labels})
    df_pred['AC'] = df_pred['identifier'].str.split('|').str[0].str[1:] # cut ">"


    if APPLY_DEEPTM_POSTPROCESSING:
        for idx, row in df_pred.iterrows():
            # SP length is unconstrained in state space. Get rid of garbage predictions.
            # more than 70 SP residues -> suppress with 'b'.
            if row['pred_topology_deeptm'].count('S') > 70:
                df_pred.loc[idx, 'pred_topology_deeptm'] = row['pred_topology_deeptm'].replace('S', 'b')
            if row['pred_topology_deeptm'].count('>') > 170:
                df_pred.loc[idx, 'pred_topology_deeptm'] = row['pred_topology_deeptm'].replace('>', 'b')


    df_benchmark = df_benchmark.merge(df_pred[['AC', 'pred_topology_deeptm']], on='AC', how='left')

    #
    # 3. load the PredTMSDeep predictions and add them to the dataframe
    #
    predtmsdeep_records = []
    for filename in PREDTMSDEEP_PREDS:
        with open(filename, 'r') as f:
            lines = f.read().splitlines()
            # headers = lines[::4]
            # sequences = lines[1::4]
            # true_labels = lines[2::4]
            # preds = lines[3::4]
            headers = lines[::2]
            preds = lines[1::2]
        predtmsdeep_records.extend(list(zip(headers, sequences, preds)))

    df_predtmsdeep = pd.DataFrame(predtmsdeep_records, columns=['header', 'sequence', 'pred_topology_predtmsdeep'])

    # header format: >pdb_id|uniprot_ac|num
    df_predtmsdeep['Entry'] = df_predtmsdeep['header'].str.split('|').str[0].str[1:]

    df_benchmark = df_benchmark.merge(df_predtmsdeep[['Entry', 'pred_topology_predtmsdeep']], left_on='AC', right_on='Entry', how='left')
    #
    # 4. load the DeepTMHMM predictions and add them to the dataframe
    #
    with open(DEEPTMHMM_PREDS, 'r') as f:
        lines = f.read().splitlines()
        identifiers = lines[::4]
        sequences = lines[1::4]
        labels = lines[2::4]
        preds = lines[3::4]

    df_pred = pd.DataFrame({'identifier': identifiers, 'pred_topology_deeptmhmm': preds, 'true_topology': labels})
    df_pred['AC'] = df_pred['identifier'].str.split('|').str[0].str[1:] # cut ">"

    df_benchmark = df_benchmark.merge(df_pred[['AC', 'pred_topology_deeptmhmm']], on='AC', how='left')

    #
    # 5. Load the SignalP predictions and add them to the dataframe
    # see SignalP6 https://github.com/fteufel/master-thesis/blob/3429fe4663924ff1864ff72e3e11c1ef0c8c1d41/sp_prediction_experiments/signalp_6_evaluation_scripts/make_figures.py
    df_signalp = pd.read_csv('data/benchmark_methods/signalp6/viterbi_paths.csv')
    df_signalp['Path'] = df_signalp['Path'].apply(ast.literal_eval)

    sp_tokens = [
        3,4,5, # Sec/SPI n,h,c
        9,10,11, # Sec/SPII n,h,c
        16,17,18,19, #Tat/SPI n,RR,h,c
        23,24,25,26, #Tat/SPII n,RR,h,c
        31 # Sec/SPIII P
    ]
    path_to_str = lambda x: ''.join(['S' if y in sp_tokens else 'b' for y in x])
    df_signalp['pred_topology_signalp'] = df_signalp['Path'].apply(path_to_str)
    df_signalp['AC'] = df_signalp['Entry'].str[1:]

    df_benchmark = df_benchmark.merge(df_signalp[['AC', 'pred_topology_signalp']], left_on='AC', right_on='AC', how='left')

    #
    # 6. now we have a dataframe with all the data we need.
    #    apply standardization of the i/o a/b side labeling
    #
    def remap_predtmsdeep(topology):
        if not type(topology) == str:
            return topology

        topology = topology.replace('H', 'M')
        topology = topology.replace('L', 'S').replace('T', 'S')
        if 'B' in topology:
            return topology.replace('I', 'b').replace('O', 'a')
        else:
            return topology.replace('O', 'b').replace('I', 'a')

    df_benchmark['pred_topology_predtmsdeep'] = df_benchmark['pred_topology_predtmsdeep'].apply(remap_predtmsdeep)

    # deeptmhmm - conditional replacement depending on type. M->I=a, B->O=a
    def remap_deeptmhmm(topology):
        if not type(topology) == str:
            return topology
        if 'B' in topology:
            return topology.replace('P', 'b').replace('O', 'a')
        else:
            return topology.replace('O', 'b').replace('I', 'a')

    df_benchmark['pred_topology_deeptmhmm'] = df_benchmark['pred_topology_deeptmhmm'].apply(remap_deeptmhmm)

    # safe remap for deeptm - prevent double-replacement of a/b
    side_label_mapping_temp = {k: {'a':'-', 'b':'_'}[v] for k, v in SIDE_LABEL_MAPPING.items()}
    def remap_deeptm_full(topology):
        for key, value in side_label_mapping_temp.items():
            topology = topology.replace(key, value)
        return topology.replace('-', 'a').replace('_', 'b')

    df_benchmark['label_memtyped'] = df_benchmark['label']
    df_benchmark['label'] = df_benchmark['label'].apply(remap_deeptm_full)


    #
    # 7. filter labels for sequence length changes - corrections performed in deeptm data, cannot compare these samples
    # 
    for idx, row in df_benchmark.iterrows():
        if not pd.isna(row['pred_topology_predtmsdeep']) and len(row['label']) != len(row['pred_topology_predtmsdeep']):
            df_benchmark.loc[idx, 'pred_topology_predtmsdeep'] = None
        if not pd.isna(row['pred_topology_deeptmhmm']) and len(row['label']) != len(row['pred_topology_deeptmhmm']):
            df_benchmark.loc[idx, 'pred_topology_deeptmhmm'] = None


    #
    # 8. Iterate the dataframe, and compute all the correctness criteria we need.
    #

    # whether we infer the right type.
    # note that proteins can be multi-typed. a TMH protein with an SP and an R, for example.
    df_benchmark['S_type_is_correct_deeptm'] = None
    df_benchmark['T_type_is_correct_deeptm'] = None
    df_benchmark['M_type_is_correct_deeptm'] = None
    df_benchmark['B_type_is_correct_deeptm'] = None
    df_benchmark['R_type_is_correct_deeptm'] = None
    df_benchmark['F_type_is_correct_deeptm'] = None

    df_benchmark['nterm_is_correct_deeptm'] = None # correct side of the membrane nterm (in case of TM proteins)
    df_benchmark['tm_is_correct_deeptm'] = None # beta and alpha TM segments
    df_benchmark['R_is_correct_deeptm'] = None # reentrant
    df_benchmark['F_is_correct_deeptm'] = None # interfacial
    df_benchmark['S0_is_correct_deeptm'] = None # signal peptide at tolerance +/- 0
    df_benchmark['S1_is_correct_deeptm'] = None # signal peptide at tolerance +/- 1
    df_benchmark['S2_is_correct_deeptm'] = None # signal peptide at tolerance +/- 2
    df_benchmark['S3_is_correct_deeptm'] = None # signal peptide at tolerance +/- 3
    df_benchmark['T0_is_correct_deeptm'] = None # transit peptide at tolerance +/- 0
    df_benchmark['T1_is_correct_deeptm'] = None # transit peptide at tolerance +/- 1
    df_benchmark['T2_is_correct_deeptm'] = None # transit peptide at tolerance +/- 2
    df_benchmark['T3_is_correct_deeptm'] = None # transit peptide at tolerance +/- 3


    df_benchmark['S_type_is_correct_predtmsdeep'] = None
    df_benchmark['G_type_is_correct_predtmsdeep'] = None
    df_benchmark['M_type_is_correct_predtmsdeep'] = None
    df_benchmark['B_type_is_correct_predtmsdeep'] = None

    df_benchmark['nterm_is_correct_predtmsdeep'] = None # correct side of the membrane nterm (in case of TM proteins)
    df_benchmark['tm_is_correct_predtmsdeep'] = None # beta and alpha TM segments
    df_benchmark['S0_is_correct_predtmsdeep'] = None # signal peptide at tolerance +/- 0
    df_benchmark['S1_is_correct_predtmsdeep'] = None # signal peptide at tolerance +/- 1
    df_benchmark['S2_is_correct_predtmsdeep'] = None # signal peptide at tolerance +/- 2
    df_benchmark['S3_is_correct_predtmsdeep'] = None # signal peptide at tolerance +/- 3

    df_benchmark['S_type_is_correct_deeptmhmm'] = None
    df_benchmark['G_type_is_correct_deeptmhmm'] = None
    df_benchmark['M_type_is_correct_deeptmhmm'] = None
    df_benchmark['B_type_is_correct_deeptmhmm'] = None

    df_benchmark['nterm_is_correct_deeptmhmm'] = None # correct side of the membrane nterm (in case of TM proteins)
    df_benchmark['tm_is_correct_deeptmhmm'] = None # beta and alpha TM segments
    df_benchmark['S0_is_correct_deeptmhmm'] = None # signal peptide at tolerance +/- 0
    df_benchmark['S1_is_correct_deeptmhmm'] = None # signal peptide at tolerance +/- 1
    df_benchmark['S2_is_correct_deeptmhmm'] = None # signal peptide at tolerance +/- 2
    df_benchmark['S3_is_correct_deeptmhmm'] = None # signal peptide at tolerance +/- 3

    df_benchmark['S_type_is_correct_signalp'] = None
    df_benchmark['S0_is_correct_signalp'] = None # signal peptide at tolerance +/- 0
    df_benchmark['S1_is_correct_signalp'] = None # signal peptide at tolerance +/- 1
    df_benchmark['S2_is_correct_signalp'] = None # signal peptide at tolerance +/- 2
    df_benchmark['S3_is_correct_signalp'] = None # signal peptide at tolerance +/- 3


    for idx, row in df_benchmark.iterrows():


        # enable processing nan values also - we just ignore these rows later as needed.
        if pd.isna(row['pred_topology_deeptmhmm']):
            row['pred_topology_deeptmhmm'] = 'a' * len(row['label'])
        if pd.isna(row['pred_topology_predtmsdeep']):
            row['pred_topology_predtmsdeep'] = 'a' * len(row['label'])
        if pd.isna(row['pred_topology_signalp']):
            row['pred_topology_signalp'] = 'a' * len(row['label'])

        # 1. Analyze signal peptides and their cleavage sites.
        # Rules:
        # - Type is correct if SP-SP, noSP-noSP, or SP-U_nterm
        # - Cleavage site is correct if within `tolerance` residues of the true CS, or U_nterm and CS does not exceed last U by more than `tolerance`

        # true positives and false negatives
        if 'S' in row['label']:
            true_cleavage_site = row['label'].rfind('S')
            true_last_u = get_determined_start(row['label'])

            if true_cleavage_site == 0 and 'S' in row['pred_topology_deeptm']:
                pred_cleavage_site = row['pred_topology_deeptm'].rfind('S')
                df_benchmark.loc[idx, 'S_type_is_correct_deeptm'] = True
                df_benchmark.loc[idx, 'S0_is_correct_deeptm'] = pred_cleavage_site < true_last_u
                df_benchmark.loc[idx, 'S1_is_correct_deeptm'] = pred_cleavage_site < true_last_u + 1
                df_benchmark.loc[idx, 'S2_is_correct_deeptm'] = pred_cleavage_site < true_last_u + 2
                df_benchmark.loc[idx, 'S3_is_correct_deeptm'] = pred_cleavage_site < true_last_u + 3

            elif 'S' in row['pred_topology_deeptm']:
                pred_cleavage_site = row['pred_topology_deeptm'].rfind('S')
                df_benchmark.loc[idx, 'S_type_is_correct_deeptm'] = True
                df_benchmark.loc[idx, 'S0_is_correct_deeptm'] = abs(true_cleavage_site - pred_cleavage_site) <= 0
                df_benchmark.loc[idx, 'S1_is_correct_deeptm'] = abs(true_cleavage_site - pred_cleavage_site) <= 1
                df_benchmark.loc[idx, 'S2_is_correct_deeptm'] = abs(true_cleavage_site - pred_cleavage_site) <= 2
                df_benchmark.loc[idx, 'S3_is_correct_deeptm'] = abs(true_cleavage_site - pred_cleavage_site) <= 3
            else:
                # missed SP.
                df_benchmark.loc[idx, 'S_type_is_correct_deeptm'] = False
                df_benchmark.loc[idx, 'S0_is_correct_deeptm'] = False
                df_benchmark.loc[idx, 'S1_is_correct_deeptm'] = False
                df_benchmark.loc[idx, 'S2_is_correct_deeptm'] = False
                df_benchmark.loc[idx, 'S3_is_correct_deeptm'] = False

            if true_cleavage_site == 0 and 'S' in row['pred_topology_predtmsdeep']:
                pred_cleavage_site = row['pred_topology_predtmsdeep'].rfind('S')
                df_benchmark.loc[idx, 'S_type_is_correct_predtmsdeep'] = True
                df_benchmark.loc[idx, 'S0_is_correct_predtmsdeep'] = pred_cleavage_site < true_last_u
                df_benchmark.loc[idx, 'S1_is_correct_predtmsdeep'] = pred_cleavage_site < true_last_u + 1
                df_benchmark.loc[idx, 'S2_is_correct_predtmsdeep'] = pred_cleavage_site < true_last_u + 2
                df_benchmark.loc[idx, 'S3_is_correct_predtmsdeep'] = pred_cleavage_site < true_last_u + 3        
            elif 'S' in row['pred_topology_predtmsdeep']:
                pred_cleavage_site = row['pred_topology_predtmsdeep'].rfind('S')
                df_benchmark.loc[idx, 'S_type_is_correct_predtmsdeep'] = True
                df_benchmark.loc[idx, 'S0_is_correct_predtmsdeep'] = abs(true_cleavage_site - pred_cleavage_site) <= 0
                df_benchmark.loc[idx, 'S1_is_correct_predtmsdeep'] = abs(true_cleavage_site - pred_cleavage_site) <= 1
                df_benchmark.loc[idx, 'S2_is_correct_predtmsdeep'] = abs(true_cleavage_site - pred_cleavage_site) <= 2
                df_benchmark.loc[idx, 'S3_is_correct_predtmsdeep'] = abs(true_cleavage_site - pred_cleavage_site) <= 3
            else:
                df_benchmark.loc[idx, 'S_type_is_correct_predtmsdeep'] = False
                df_benchmark.loc[idx, 'S0_is_correct_predtmsdeep'] = False
                df_benchmark.loc[idx, 'S1_is_correct_predtmsdeep'] = False
                df_benchmark.loc[idx, 'S2_is_correct_predtmsdeep'] = False
                df_benchmark.loc[idx, 'S3_is_correct_predtmsdeep'] = False

            if true_cleavage_site == 0 and 'S' in row['pred_topology_deeptmhmm']:
                pred_cleavage_site = row['pred_topology_predtmsdeep'].rfind('S')
                df_benchmark.loc[idx, 'S_type_is_correct_deeptmhmm'] = True
                df_benchmark.loc[idx, 'S0_is_correct_deeptmhmm'] = pred_cleavage_site < true_last_u
                df_benchmark.loc[idx, 'S1_is_correct_deeptmhmm'] = pred_cleavage_site < true_last_u + 1
                df_benchmark.loc[idx, 'S2_is_correct_deeptmhmm'] = pred_cleavage_site < true_last_u + 2
                df_benchmark.loc[idx, 'S3_is_correct_deeptmhmm'] = pred_cleavage_site < true_last_u + 3   
            elif 'S' in row['pred_topology_deeptmhmm']:
                pred_cleavage_site = row['pred_topology_deeptmhmm'].rfind('S')
                df_benchmark.loc[idx, 'S_type_is_correct_deeptmhmm'] = True
                df_benchmark.loc[idx, 'S0_is_correct_deeptmhmm'] = abs(true_cleavage_site - pred_cleavage_site) <= 0
                df_benchmark.loc[idx, 'S1_is_correct_deeptmhmm'] = abs(true_cleavage_site - pred_cleavage_site) <= 1
                df_benchmark.loc[idx, 'S2_is_correct_deeptmhmm'] = abs(true_cleavage_site - pred_cleavage_site) <= 2
                df_benchmark.loc[idx, 'S3_is_correct_deeptmhmm'] = abs(true_cleavage_site - pred_cleavage_site) <= 3
            else:
                df_benchmark.loc[idx, 'S_type_is_correct_deeptmhmm'] = False
                df_benchmark.loc[idx, 'S0_is_correct_deeptmhmm'] = False
                df_benchmark.loc[idx, 'S1_is_correct_deeptmhmm'] = False
                df_benchmark.loc[idx, 'S2_is_correct_deeptmhmm'] = False
                df_benchmark.loc[idx, 'S3_is_correct_deeptmhmm'] = False

            if true_cleavage_site == 0 and 'S' in row['pred_topology_signalp']:
                pred_cleavage_site = row['pred_topology_signalp'].rfind('S')
                df_benchmark.loc[idx, 'S_type_is_correct_signalp'] = True
                df_benchmark.loc[idx, 'S0_is_correct_signalp'] = pred_cleavage_site < true_last_u
                df_benchmark.loc[idx, 'S1_is_correct_signalp'] = pred_cleavage_site < true_last_u + 1
                df_benchmark.loc[idx, 'S2_is_correct_signalp'] = pred_cleavage_site < true_last_u + 2
                df_benchmark.loc[idx, 'S3_is_correct_signalp'] = pred_cleavage_site < true_last_u + 3
            elif 'S' in row['pred_topology_signalp']:
                pred_cleavage_site = row['pred_topology_signalp'].rfind('S')
                df_benchmark.loc[idx, 'S_type_is_correct_signalp'] = True
                df_benchmark.loc[idx, 'S0_is_correct_signalp'] = abs(true_cleavage_site - pred_cleavage_site) <= 0
                df_benchmark.loc[idx, 'S1_is_correct_signalp'] = abs(true_cleavage_site - pred_cleavage_site) <= 1
                df_benchmark.loc[idx, 'S2_is_correct_signalp'] = abs(true_cleavage_site - pred_cleavage_site) <= 2
                df_benchmark.loc[idx, 'S3_is_correct_signalp'] = abs(true_cleavage_site - pred_cleavage_site) <= 3
            else:
                df_benchmark.loc[idx, 'S_type_is_correct_signalp'] = False
                df_benchmark.loc[idx, 'S0_is_correct_signalp'] =  False
                df_benchmark.loc[idx, 'S1_is_correct_signalp'] =  False
                df_benchmark.loc[idx, 'S2_is_correct_signalp'] =  False
                df_benchmark.loc[idx, 'S3_is_correct_signalp'] =  False

        # false positives
        # we leave the SX_is_correct_X as None, so they will be ignored when computing %correct (=CS recall) later.
        elif not 'S' in row['label'] and not (row['label'].startswith('U') or row['label'].startswith('.')):
            
            df_benchmark.loc[idx, 'S_type_is_correct_deeptm'] = False if 'S' in row['pred_topology_deeptm'] else True
            df_benchmark.loc[idx, 'S_type_is_correct_predtmsdeep'] = False if 'S' in row['pred_topology_predtmsdeep'] else True
            df_benchmark.loc[idx, 'S_type_is_correct_deeptmhmm'] = False if 'S' in row['pred_topology_deeptmhmm'] else True
            df_benchmark.loc[idx, 'S_type_is_correct_signalp'] = False if 'S' in row['pred_topology_signalp'] else True
        
        # true negatives (with positive prediction tolerated in U region)
        else:
            df_benchmark.loc[idx, 'S_type_is_correct_deeptm'] = True
            df_benchmark.loc[idx, 'S_type_is_correct_predtmsdeep'] = True
            df_benchmark.loc[idx, 'S_type_is_correct_deeptmhmm'] = True
            df_benchmark.loc[idx, 'S_type_is_correct_signalp'] = True

            true_last_u = get_determined_start(row['label'])

            if 'S' in row['pred_topology_deeptm']:
                pred_cleavage_site = row['pred_topology_deeptm'].rfind('S')
                df_benchmark.loc[idx, 'S0_is_correct_deeptm'] = pred_cleavage_site < true_last_u
                df_benchmark.loc[idx, 'S1_is_correct_deeptm'] = pred_cleavage_site < true_last_u + 1
                df_benchmark.loc[idx, 'S2_is_correct_deeptm'] = pred_cleavage_site < true_last_u + 2
                df_benchmark.loc[idx, 'S3_is_correct_deeptm'] = pred_cleavage_site < true_last_u + 3
            if 'S' in row['pred_topology_predtmsdeep']:
                pred_cleavage_site = row['pred_topology_predtmsdeep'].rfind('S')
                df_benchmark.loc[idx, 'S0_is_correct_predtmsdeep'] = pred_cleavage_site < true_last_u
                df_benchmark.loc[idx, 'S1_is_correct_predtmsdeep'] = pred_cleavage_site < true_last_u + 1
                df_benchmark.loc[idx, 'S2_is_correct_predtmsdeep'] = pred_cleavage_site < true_last_u + 2
                df_benchmark.loc[idx, 'S3_is_correct_predtmsdeep'] = pred_cleavage_site < true_last_u + 3
            if 'S' in row['pred_topology_deeptmhmm']:
                pred_cleavage_site = row['pred_topology_deeptmhmm'].rfind('S')
                df_benchmark.loc[idx, 'S0_is_correct_deeptmhmm'] = pred_cleavage_site < true_last_u
                df_benchmark.loc[idx, 'S1_is_correct_deeptmhmm'] = pred_cleavage_site < true_last_u + 1
                df_benchmark.loc[idx, 'S2_is_correct_deeptmhmm'] = pred_cleavage_site < true_last_u + 2
                df_benchmark.loc[idx, 'S3_is_correct_deeptmhmm'] = pred_cleavage_site < true_last_u + 3
            if 'S' in row['pred_topology_signalp']:
                pred_cleavage_site = row['pred_topology_signalp'].rfind('S')
                df_benchmark.loc[idx, 'S0_is_correct_signalp'] = pred_cleavage_site < true_last_u
                df_benchmark.loc[idx, 'S1_is_correct_signalp'] = pred_cleavage_site < true_last_u + 1
                df_benchmark.loc[idx, 'S2_is_correct_signalp'] = pred_cleavage_site < true_last_u + 2
                df_benchmark.loc[idx, 'S3_is_correct_signalp'] = pred_cleavage_site < true_last_u + 3


        # 2. Analyze transit peptides and their cleavage sites.
        # Rules:
        # - Type is correct if TP-TP, noTP-noTP, or TP-U_nterm
        # - Cleavage site is correct if within `tolerance` residues of the true CS, or U_nterm and CS does not exceed last U by more than `tolerance`

        # true positives and false negatives
        if '>' in row['label']:
            true_cleavage_site = row['label'].rfind('>')
            true_last_u = get_determined_start(row['label'])
            
            # When we only have a manual TP without a confirmed cleavage site, we check if we are in the U zone.
            if true_cleavage_site == 0 and '>' in row['pred_topology_deeptm']:
                df_benchmark.loc[idx, 'T_type_is_correct_deeptm'] = True
                df_benchmark.loc[idx, 'T0_is_correct_deeptm'] = pred_cleavage_site < true_last_u
                df_benchmark.loc[idx, 'T1_is_correct_deeptm'] = pred_cleavage_site < true_last_u + 1
                df_benchmark.loc[idx, 'T2_is_correct_deeptm'] = pred_cleavage_site < true_last_u + 2
                df_benchmark.loc[idx, 'T3_is_correct_deeptm'] = pred_cleavage_site < true_last_u + 3

            elif '>' in row['pred_topology_deeptm']:
                pred_cleavage_site = row['pred_topology_deeptm'].rfind('>')
                df_benchmark.loc[idx, 'T_type_is_correct_deeptm'] = True
                df_benchmark.loc[idx, 'T0_is_correct_deeptm'] = abs(true_cleavage_site - pred_cleavage_site) <= 0
                df_benchmark.loc[idx, 'T1_is_correct_deeptm'] = abs(true_cleavage_site - pred_cleavage_site) <= 1
                df_benchmark.loc[idx, 'T2_is_correct_deeptm'] = abs(true_cleavage_site - pred_cleavage_site) <= 2
                df_benchmark.loc[idx, 'T3_is_correct_deeptm'] = abs(true_cleavage_site - pred_cleavage_site) <= 3
            else:
                df_benchmark.loc[idx, 'T_type_is_correct_deeptm'] = False
                df_benchmark.loc[idx, 'T0_is_correct_deeptm'] =  False
                df_benchmark.loc[idx, 'T1_is_correct_deeptm'] =  False
                df_benchmark.loc[idx, 'T2_is_correct_deeptm'] =  False
                df_benchmark.loc[idx, 'T3_is_correct_deeptm'] =  False
        # false positives
        elif not '>' in row['label'] and not (row['label'].startswith('U') or row['label'].startswith('.')):
            df_benchmark.loc[idx, 'T_type_is_correct_deeptm'] = False if '>' in row['pred_topology_deeptm'] else True
        else:
            df_benchmark.loc[idx, 'T_type_is_correct_deeptm'] = True

            if '>' in row['pred_topology_deeptm']:
                pred_cleavage_site = row['pred_topology_deeptm'].rfind('>')
                df_benchmark.loc[idx, 'T0_is_correct_deeptm'] = pred_cleavage_site < true_last_u
                df_benchmark.loc[idx, 'T1_is_correct_deeptm'] = pred_cleavage_site < true_last_u + 1
                df_benchmark.loc[idx, 'T2_is_correct_deeptm'] = pred_cleavage_site < true_last_u + 2
                df_benchmark.loc[idx, 'T3_is_correct_deeptm'] = pred_cleavage_site < true_last_u + 3

        # 3. Analyze transmembrane segments ONLY.
        # NOTE this also handles globular proteins.
        true_topology_tmonly = row['label'].replace('S', 'a').replace('>', 'a').replace('F', 'a').replace('R', 'a')
        pred_topology_tmonly_deeptm = row['pred_topology_deeptm'].replace('S', 'a').replace('>', 'a').replace('F', 'a').replace('R', 'a')
        pred_topology_tmonly_predtmsdeep = row['pred_topology_predtmsdeep'].replace('S', 'a')
        pred_topology_tmonly_deeptmhmm = row['pred_topology_deeptmhmm'].replace('S', 'a')

        topo_correct_deeptm, nterm_correct_deeptm = have_equal_topology_with_unknowns(
            true_topology_tmonly, 
            pred_topology_tmonly_deeptm, 
            unknown_tokens=['U', 'u', '.'], 
            minimum_segment_overlaps={'M': 5, 'B': 3, 'R': 5, 'F': 5, 'S':0, '>': 0},
            )
        df_benchmark.loc[idx, 'nterm_is_correct_deeptm'] = nterm_correct_deeptm
        df_benchmark.loc[idx, 'tm_is_correct_deeptm'] = topo_correct_deeptm

        topo_correct_predtmsdeep, nterm_correct_predtmsdeep = have_equal_topology_with_unknowns(
            true_topology_tmonly, 
            pred_topology_tmonly_predtmsdeep, 
            unknown_tokens=['U', 'u', '.'], 
            minimum_segment_overlaps={'M': 5, 'B': 3, 'R': 5, 'F': 5, 'S':0, '>': 0},
            )
        df_benchmark.loc[idx, 'nterm_is_correct_predtmsdeep'] = nterm_correct_predtmsdeep
        df_benchmark.loc[idx, 'tm_is_correct_predtmsdeep'] = topo_correct_predtmsdeep


        topo_correct_deeptmhmm, nterm_correct_deeptmhmm = have_equal_topology_with_unknowns(
            true_topology_tmonly, 
            pred_topology_tmonly_deeptmhmm, 
            unknown_tokens=['U', 'u', '.'], 
            minimum_segment_overlaps={'M': 5, 'B': 3, 'R': 5, 'F': 5, 'S':0, '>': 0},
            )
        df_benchmark.loc[idx, 'nterm_is_correct_deeptmhmm'] = nterm_correct_deeptmhmm
        df_benchmark.loc[idx, 'tm_is_correct_deeptmhmm'] = topo_correct_deeptmhmm


        # TM type is correct if we have a tm segment in the true topology and the pred topology of the same type.
        # type mixing is wrong type.
        if 'M' in row['label'] and not "B" in row['label']:
            df_benchmark.loc[idx, 'M_type_is_correct_deeptm'] = True if 'M' in row['pred_topology_deeptm'] else False
            df_benchmark.loc[idx, 'M_type_is_correct_predtmsdeep'] = True if 'M' in row['pred_topology_predtmsdeep'] else False
            df_benchmark.loc[idx, 'M_type_is_correct_deeptmhmm'] = True if 'M' in row['pred_topology_deeptmhmm'] else False

            df_benchmark.loc[idx, 'B_type_is_correct_deeptm'] = True if 'B' not in row['pred_topology_deeptm'] else False
            df_benchmark.loc[idx, 'B_type_is_correct_predtmsdeep'] = True if 'B' not in row['pred_topology_predtmsdeep'] else False
            df_benchmark.loc[idx, 'B_type_is_correct_deeptmhmm'] = True if 'B' not in row['pred_topology_deeptmhmm'] else False

        elif 'B' in row['label'] and not "M" in row['label']:
            df_benchmark.loc[idx, 'B_type_is_correct_deeptm'] = True if 'B' in row['pred_topology_deeptm'] else False
            df_benchmark.loc[idx, 'B_type_is_correct_predtmsdeep'] = True if 'B' in row['pred_topology_predtmsdeep'] else False
            df_benchmark.loc[idx, 'B_type_is_correct_deeptmhmm'] = True if 'B' in row['pred_topology_deeptmhmm'] else False

            df_benchmark.loc[idx, 'M_type_is_correct_deeptm'] = True if 'M' not in row['pred_topology_deeptm'] else False
            df_benchmark.loc[idx, 'M_type_is_correct_predtmsdeep'] = True if 'M' not in row['pred_topology_predtmsdeep'] else False
            df_benchmark.loc[idx, 'M_type_is_correct_deeptmhmm'] = True if 'M' not in row['pred_topology_deeptmhmm'] else False
        
        # For sorting signal samples that have undetermined regions, additional M/B predictions (that do not
        # invalidate the topology) are allowed without that counting as a false positive.
        elif 'U' in row['label'] and ("S" in row['label'] or ">" in row['label']):
            df_benchmark.loc[idx, 'M_type_is_correct_deeptm'] = True if topo_correct_deeptm else False
            df_benchmark.loc[idx, 'M_type_is_correct_predtmsdeep'] = True if topo_correct_predtmsdeep else False
            df_benchmark.loc[idx, 'M_type_is_correct_deeptmhmm'] = True if topo_correct_deeptmhmm else False

            df_benchmark.loc[idx, 'B_type_is_correct_deeptm'] = True if topo_correct_deeptm else False
            df_benchmark.loc[idx, 'B_type_is_correct_predtmsdeep'] = True if topo_correct_predtmsdeep else False
            df_benchmark.loc[idx, 'B_type_is_correct_deeptmhmm'] = True if topo_correct_deeptmhmm else False
        else:
            df_benchmark.loc[idx, 'M_type_is_correct_deeptm'] = True if 'M' not in row['pred_topology_deeptm'] else False
            df_benchmark.loc[idx, 'M_type_is_correct_predtmsdeep'] = True if 'M' not in row['pred_topology_predtmsdeep'] else False
            df_benchmark.loc[idx, 'M_type_is_correct_deeptmhmm'] = True if 'M' not in row['pred_topology_deeptmhmm'] else False

            df_benchmark.loc[idx, 'B_type_is_correct_deeptm'] = True if 'B' not in row['pred_topology_deeptm'] else False
            df_benchmark.loc[idx, 'B_type_is_correct_predtmsdeep'] = True if 'B' not in row['pred_topology_predtmsdeep'] else False
            df_benchmark.loc[idx, 'B_type_is_correct_deeptmhmm'] = True if 'B' not in row['pred_topology_deeptmhmm'] else False

            

        # 4. analyze R segments ONLY
        # 5. analyze F segments ONLY
        # Rules:
        # - type also counts as correct if we produce an R/F in a U segment even if there are no labeled R/F in the true topology.

        true_topology_reentrantonly = row['label'].replace('S', 'a').replace('>', 'a').replace('F', 'a').replace('M', 'a').replace('B', 'a')
        pred_topology_reentrantonly_deeptm = row['pred_topology_deeptm'].replace('S', 'a').replace('>', 'a').replace('F', 'a').replace('M', 'a').replace('B', 'a')
        true_topology_interfacialonly = row['label'].replace('S', 'a').replace('>', 'a').replace('R', 'a').replace('M', 'a').replace('B', 'a')
        pred_topology_interfacialonly_deeptm = row['pred_topology_deeptm'].replace('S', 'a').replace('>', 'a').replace('R', 'a').replace('M', 'a').replace('B', 'a')

        topo_correct, _ = have_equal_topology_with_unknowns(
            true_topology_reentrantonly,
            pred_topology_reentrantonly_deeptm,
            unknown_tokens=['U', 'u', '.'], 
            minimum_segment_overlaps={'M': 5, 'B': 3, 'R': 5, 'F': 5, 'S':0, '>': 0},
        )
        df_benchmark.loc[idx, 'R_is_correct_deeptm'] = topo_correct

        if 'R' in row['label']:
            df_benchmark.loc[idx, 'R_type_is_correct_deeptm'] = True if 'R' in row['pred_topology_deeptm'] else False
        else:
            # use the topo_correct to allow for "false positive" Rs in U segments.
            df_benchmark.loc[idx, 'R_type_is_correct_deeptm'] = topo_correct if 'R' in row['pred_topology_deeptm'] else True

        topo_correct, _ = have_equal_topology_with_unknowns(
            true_topology_interfacialonly,
            pred_topology_interfacialonly_deeptm,
            unknown_tokens=['U', 'u', '.'], 
            minimum_segment_overlaps={'M': 5, 'B': 3, 'R': 5, 'F': 5, 'S':0, '>': 0},
        )
        df_benchmark.loc[idx, 'F_is_correct_deeptm'] = topo_correct

        if 'F' in row['label']:
            df_benchmark.loc[idx, 'F_type_is_correct_deeptm'] = True if 'F' in row['pred_topology_deeptm'] else False
        else:
            # use the topo_correct to allow for "false positive" Rs in U segments.
            df_benchmark.loc[idx, 'F_type_is_correct_deeptm'] = topo_correct if 'F' in row['pred_topology_deeptm'] else True


    df_benchmark['whole_is_correct_deeptm'] = df_benchmark['tm_is_correct_deeptm'] & df_benchmark['nterm_is_correct_deeptm'] & df_benchmark['S3_is_correct_deeptm'].fillna(True)
    df_benchmark['whole_is_correct_predtmsdeep'] = df_benchmark['tm_is_correct_predtmsdeep'] & df_benchmark['nterm_is_correct_predtmsdeep'] & df_benchmark['S3_is_correct_predtmsdeep'].fillna(True)
    df_benchmark['whole_is_correct_deeptmhmm'] = df_benchmark['tm_is_correct_deeptmhmm'] & df_benchmark['nterm_is_correct_deeptmhmm'] & df_benchmark['S3_is_correct_deeptmhmm'].fillna(True)

    # df_debug = df_benchmark.loc[df_benchmark['protein_type']=='B']
    # df_debug = df_debug.loc[df_debug['label'].str.contains('.', regex=False)]
    # df_debug = df_debug.loc[~df_debug['whole_is_correct_deeptm']]
    # df_debug = df_debug.loc[~df_debug['S3_is_correct_deeptm']]
    # df_debug = df_debug.loc[~df_debug['tm_is_correct_deeptm'].astype(bool)]
    # df_debug = df_debug.loc[~df_debug['nterm_is_correct_deeptm'].astype(bool)]
    # Compute metrics and plot them
    all_metrics_dict = {} # collect everything we compute in here.
    all_errors_dict = {}

    palette = {'deeptm': '#5599ff', 'predtmsdeep': '#cccccc', 'deeptmhmm': '#cccccc'}

    # type accuracy
    fig = plt.figure(figsize=(16,4))
    axs = matplotlib.gridspec.GridSpec(
                    nrows=2,
                    ncols=20,
                    # width_ratios=[0.6,2],
                    height_ratios=None,#[2,2,0.5,0.5 ,2,2,2,1],
                    wspace=0.3,
                    hspace=0,
                    #height_ratios=[3,0.5,1],
                )


    ax = fig.add_subplot(axs[:,:5])
    ax.set_title('All data (pooled DeepTM test predictions)')

    n_total = len(df_benchmark)
    m_acc = df_benchmark['M_type_is_correct_deeptm'].sum() / n_total
    m_err = np.sqrt(m_acc * (1 - m_acc) / n_total)
    b_acc = df_benchmark['B_type_is_correct_deeptm'].sum() / n_total
    b_err = np.sqrt(b_acc * (1 - b_acc) / n_total)
    r_acc = df_benchmark['R_type_is_correct_deeptm'].sum() / n_total
    r_err = np.sqrt(r_acc * (1 - r_acc) / n_total)
    f_acc = df_benchmark['F_type_is_correct_deeptm'].sum() / n_total
    f_err = np.sqrt(f_acc * (1 - f_acc) / n_total)
    s_acc = df_benchmark['S_type_is_correct_deeptm'].sum() / n_total
    s_err = np.sqrt(s_acc * (1 - s_acc) / n_total)
    t_acc = df_benchmark['T_type_is_correct_deeptm'].sum() / n_total
    t_err = np.sqrt(t_acc * (1 - t_acc) / n_total)

    all_metrics_dict['deeptm_total_accuracy_M'] = m_acc
    all_errors_dict['deeptm_total_accuracy_M'] = m_err
    all_metrics_dict['deeptm_total_accuracy_B'] = b_acc
    all_errors_dict['deeptm_total_accuracy_B'] = b_err
    all_metrics_dict['deeptm_total_accuracy_R'] = r_acc
    all_errors_dict['deeptm_total_accuracy_R'] = r_err
    all_metrics_dict['deeptm_total_accuracy_F'] = f_acc
    all_errors_dict['deeptm_total_accuracy_F'] = f_err
    all_metrics_dict['deeptm_total_accuracy_S'] = s_acc
    all_errors_dict['deeptm_total_accuracy_S'] = s_err
    all_metrics_dict['deeptm_total_accuracy_T'] = t_acc
    all_errors_dict['deeptm_total_accuracy_T'] = t_err

    data = {
        'Metric': [r'$\alpha$', r'$\beta$', 'R', 'F', 'SP', 'TP'],
        'Accuracy': [m_acc, b_acc, r_acc, f_acc, s_acc, t_acc]
    }

    print("Type_accuracy_all")
    print(pd.DataFrame(data).set_index('Metric'))

    sns.barplot(x='Metric', y='Accuracy', data=data, ax=ax, color=palette['deeptm'],  edgecolor='black', width=0.3)
    ax.set_ylabel('Accuracy')
    ax.set_xlabel('Type')
    sns.despine(ax=ax)
    # ax.legend().remove()

    ax = fig.add_subplot(axs[:,5:10])
    ax.set_title('PredTMSDeep')

    df_overlap = df_benchmark.loc[~df_benchmark['pred_topology_predtmsdeep'].isna()]

    n = len(df_overlap)

    m_acc_predtmsdeep = df_overlap['M_type_is_correct_predtmsdeep'].sum() / n
    m_err_predtmsdeep = np.sqrt(m_acc_predtmsdeep * (1 - m_acc_predtmsdeep) / n)

    b_acc_predtmsdeep = df_overlap['B_type_is_correct_predtmsdeep'].sum() / n
    b_err_predtmsdeep = np.sqrt(b_acc_predtmsdeep * (1 - b_acc_predtmsdeep) / n)

    s_acc_predtmsdeep = df_overlap['S_type_is_correct_predtmsdeep'].sum() / n
    s_err_predtmsdeep = np.sqrt(s_acc_predtmsdeep * (1 - s_acc_predtmsdeep) / n)

    m_acc_deeptm = df_overlap['M_type_is_correct_deeptm'].sum() / n
    m_err_deeptm = np.sqrt(m_acc_deeptm * (1 - m_acc_deeptm) / n)

    b_acc_deeptm = df_overlap['B_type_is_correct_deeptm'].sum() / n
    b_err_deeptm = np.sqrt(b_acc_deeptm * (1 - b_acc_deeptm) / n)

    s_acc_deeptm = df_overlap['S_type_is_correct_deeptm'].sum() / n
    s_err_deeptm = np.sqrt(s_acc_deeptm * (1 - s_acc_deeptm) / n)

    all_metrics_dict['predtmsdeep_benchmark_deeptm_accuracy_M'] = m_acc_deeptm
    all_errors_dict['predtmsdeep_benchmark_deeptm_accuracy_M'] = m_err_deeptm

    all_metrics_dict['predtmsdeep_benchmark_deeptm_accuracy_B'] = b_acc_deeptm
    all_errors_dict['predtmsdeep_benchmark_deeptm_accuracy_B'] = b_err_deeptm

    all_metrics_dict['predtmsdeep_benchmark_deeptm_accuracy_S'] = s_acc_deeptm
    all_errors_dict['predtmsdeep_benchmark_deeptm_accuracy_S'] = s_err_deeptm

    all_metrics_dict['predtmsdeep_benchmark_predtmsdeep_accuracy_M'] = m_acc_predtmsdeep
    all_errors_dict['predtmsdeep_benchmark_predtmsdeep_accuracy_M'] = m_err_predtmsdeep

    all_metrics_dict['predtmsdeep_benchmark_predtmsdeep_accuracy_B'] = b_acc_predtmsdeep
    all_errors_dict['predtmsdeep_benchmark_predtmsdeep_accuracy_B'] = b_err_predtmsdeep

    all_metrics_dict['predtmsdeep_benchmark_predtmsdeep_accuracy_S'] = s_acc_predtmsdeep
    all_errors_dict['predtmsdeep_benchmark_predtmsdeep_accuracy_S'] = s_err_predtmsdeep


    data = {
        'Metric': [r'$\alpha$', r'$\alpha$', r'$\beta$', r'$\beta$', 'SP', 'SP'],
        'Method': ['deeptm', 'predtmsdeep'] * 3,
        'Accuracy': [m_acc_deeptm, m_acc_predtmsdeep, b_acc_deeptm, b_acc_predtmsdeep, s_acc_deeptm, s_acc_predtmsdeep]
    }

    print("Type_accuracy_PredTMSDeep")
    print_df = pd.DataFrame(data)
    print_df['Metric'] = print_df['Metric'] + '_' + print_df['Method']
    print_df = print_df.drop('Method', axis=1)
    print(print_df.set_index('Metric'))

    sns.barplot(x='Metric', y='Accuracy', hue='Method', data=data, ax=ax, edgecolor='black', width=0.3, palette=palette)
    ax.set_ylabel('Accuracy')
    ax.set_xlabel('Type')
    sns.despine(ax=ax)
    ax.legend().remove()
    ax.yaxis.set_visible(False)

    ax = fig.add_subplot(axs[:,10:15])
    ax.set_title('DeepTMHMM')


    df_overlap = df_benchmark.loc[~df_benchmark['pred_topology_deeptmhmm'].isna()]
    n_deeptmhmm = len(df_overlap)

    m_acc_deeptmhmm = df_overlap['M_type_is_correct_deeptmhmm'].sum() / n_deeptmhmm
    m_err_deeptmhmm = np.sqrt(m_acc_deeptmhmm * (1 - m_acc_deeptmhmm) / n_deeptmhmm)
    b_acc_deeptmhmm = df_overlap['B_type_is_correct_deeptmhmm'].sum() / n_deeptmhmm
    b_err_deeptmhmm = np.sqrt(b_acc_deeptmhmm * (1 - b_acc_deeptmhmm) / n_deeptmhmm)
    s_acc_deeptmhmm = df_overlap['S_type_is_correct_deeptmhmm'].sum() / n_deeptmhmm
    s_err_deeptmhmm = np.sqrt(s_acc_deeptmhmm * (1 - s_acc_deeptmhmm) / n_deeptmhmm)
    m_acc_deeptm = df_overlap['M_type_is_correct_deeptm'].sum() / n_deeptmhmm
    m_err_deeptm = np.sqrt(m_acc_deeptm * (1 - m_acc_deeptm) / n_deeptmhmm)
    b_acc_deeptm = df_overlap['B_type_is_correct_deeptm'].sum() / n_deeptmhmm
    b_err_deeptm = np.sqrt(b_acc_deeptm * (1 - b_acc_deeptm) / n_deeptmhmm)
    s_acc_deeptm = df_overlap['S_type_is_correct_deeptm'].sum() / n_deeptmhmm
    s_err_deeptm = np.sqrt(s_acc_deeptm * (1 - s_acc_deeptm) / n_deeptmhmm)

    all_metrics_dict['deeptmhmm_benchmark_deeptm_accuracy_M'] = m_acc_deeptm
    all_errors_dict['deeptmhmm_benchmark_deeptm_accuracy_M'] = m_err_deeptm
    all_metrics_dict['deeptmhmm_benchmark_deeptm_accuracy_B'] = b_acc_deeptm
    all_errors_dict['deeptmhmm_benchmark_deeptm_accuracy_B'] = b_err_deeptm
    all_metrics_dict['deeptmhmm_benchmark_deeptm_accuracy_S'] = s_acc_deeptm
    all_errors_dict['deeptmhmm_benchmark_deeptm_accuracy_S'] = s_err_deeptm
    all_metrics_dict['deeptmhmm_benchmark_deeptmhmm_accuracy_M'] = m_acc_deeptmhmm
    all_errors_dict['deeptmhmm_benchmark_deeptmhmm_accuracy_M'] = m_err_deeptmhmm
    all_metrics_dict['deeptmhmm_benchmark_deeptmhmm_accuracy_B'] = b_acc_deeptmhmm
    all_errors_dict['deeptmhmm_benchmark_deeptmhmm_accuracy_B'] = b_err_deeptmhmm
    all_metrics_dict['deeptmhmm_benchmark_deeptmhmm_accuracy_S'] = s_acc_deeptmhmm
    all_errors_dict['deeptmhmm_benchmark_deeptmhmm_accuracy_S'] = s_err_deeptmhmm

    data = {
        'Metric': [r'$\alpha$', r'$\alpha$', r'$\beta$', r'$\beta$', 'SP', 'SP'],
        'Method': ['deeptm', 'deeptmhmm'] * 3,
        'Accuracy': [m_acc_deeptm, m_acc_deeptmhmm, b_acc_deeptm, b_acc_deeptmhmm, s_acc_deeptm, s_acc_deeptmhmm]
    }

    print("Type_accuracy_DeepTMHMM")
    print_df = pd.DataFrame(data)
    print_df['Metric'] = print_df['Metric'] + '_' + print_df['Method']
    print_df = print_df.drop('Method', axis=1)
    print(print_df.set_index('Metric'))

    sns.barplot(x='Metric', y='Accuracy', hue='Method', data=data, ax=ax, edgecolor='black', width=0.3, palette=palette)
    ax.set_ylabel('Accuracy')
    ax.set_xlabel('Type')
    sns.despine(ax=ax)
    ax.legend().remove()
    ax.yaxis.set_visible(False)
    ax.axhline(1.0, color='black', linestyle='--', linewidth=0.5)


    df_overlap = df_benchmark.loc[~df_benchmark['pred_topology_signalp'].isna()]
    n_signalp = len(df_overlap)

    s_acc_signalp = df_overlap['S_type_is_correct_signalp'].sum() / n_signalp
    s_err_signalp = np.sqrt(s_acc_signalp * (1 - s_acc_signalp) / n_signalp)
    s_acc_deeptm = df_overlap['S_type_is_correct_deeptm'].sum() / n_signalp
    s_err_deeptm = np.sqrt(s_acc_deeptm * (1 - s_acc_deeptm) / n_signalp)

    all_metrics_dict['signalp_benchmark_deeptm_accuracy_S'] = s_acc_deeptm
    all_errors_dict['signalp_benchmark_deeptm_accuracy_S'] = s_err_deeptm
    all_metrics_dict['signalp_benchmark_signalp_accuracy_S'] = s_acc_signalp
    all_errors_dict['signalp_benchmark_signalp_accuracy_S'] = s_err_signalp

    data = {
        'Metric': ['SP', 'SP'],
        'Method': ['deeptm', 'signalp'],
        'Accuracy': [s_acc_deeptm, s_acc_signalp]
    }

    print("Type_accuracy_SignalP")
    print_df = pd.DataFrame(data)
    print_df['Metric'] = print_df['Metric'] + '_' + print_df['Method']
    print_df = print_df.drop('Method', axis=1)
    print(print_df.set_index('Metric'))
    
    # Note: This plot section doesn't have a barplot call visible, so error bars will be added if a plot is created



    fig.savefig(f'{out_dir}/type_accuracy.png', dpi=300)

    # same but F1 score instead of accuracy
    fig = plt.figure(figsize=(16,4))
    axs = matplotlib.gridspec.GridSpec(
                    nrows=2,
                    ncols=20,
                    # width_ratios=[0.6,2],
                    height_ratios=None,#[2,2,0.5,0.5 ,2,2,2,1],
                    wspace=0.3,
                    hspace=0,
                    #height_ratios=[3,0.5,1],
                )

    ax = fig.add_subplot(axs[:,:5])
    ax.set_title(f'All data (pooled DeepTM test predictions)\n(n={len(df_benchmark)})')

    m_true_pos =  df_benchmark.loc[df_benchmark['label'].str.contains('M')]['M_type_is_correct_deeptm'].sum()
    m_false_neg =  df_benchmark.loc[df_benchmark['label'].str.contains('M')]['M_type_is_correct_deeptm'].shape[0] - m_true_pos
    m_true_neg = df_benchmark.loc[~df_benchmark['label'].str.contains('M')]['M_type_is_correct_deeptm'].sum()
    m_false_pos = df_benchmark.loc[~df_benchmark['label'].str.contains('M')]['M_type_is_correct_deeptm'].shape[0] - m_true_neg
    m_precision = m_true_pos / (m_true_pos + m_false_pos + 1e-6)
    m_recall = m_true_pos / (m_true_pos + m_false_neg + 1e-6)

    b_true_pos =  df_benchmark.loc[df_benchmark['label'].str.contains('B')]['B_type_is_correct_deeptm'].sum()
    b_false_neg =  df_benchmark.loc[df_benchmark['label'].str.contains('B')]['B_type_is_correct_deeptm'].shape[0] - b_true_pos
    b_true_neg = df_benchmark.loc[~df_benchmark['label'].str.contains('B')]['B_type_is_correct_deeptm'].sum()
    b_false_pos = df_benchmark.loc[~df_benchmark['label'].str.contains('B')]['B_type_is_correct_deeptm'].shape[0] - b_true_neg
    b_precision = b_true_pos / (b_true_pos + b_false_pos + 1e-6)
    b_recall = b_true_pos / (b_true_pos + b_false_neg + 1e-6)

    r_true_pos =  df_benchmark.loc[df_benchmark['label'].str.contains('R')]['R_type_is_correct_deeptm'].sum()
    r_false_neg =  df_benchmark.loc[df_benchmark['label'].str.contains('R')]['R_type_is_correct_deeptm'].shape[0] - r_true_pos
    r_true_neg = df_benchmark.loc[~df_benchmark['label'].str.contains('R')]['R_type_is_correct_deeptm'].sum()
    # Calculate r_false_pos, excluding cases where the topology is correct according to R_is_correct_deeptm
    # Fix: use == False instead of ~ to handle object dtype correctly
    r_false_pos = df_benchmark.loc[
        (~df_benchmark['label'].str.contains('R')) & 
        (df_benchmark['pred_topology_deeptm'].str.contains('R')) & 
        (df_benchmark['R_is_correct_deeptm'] == False)
    ].shape[0]
    r_precision = r_true_pos / (r_true_pos + r_false_pos + 1e-6)
    r_recall = r_true_pos / (r_true_pos + r_false_neg + 1e-6)

    f_true_pos =  df_benchmark.loc[df_benchmark['label'].str.contains('F')]['F_type_is_correct_deeptm'].sum()
    f_false_neg =  df_benchmark.loc[df_benchmark['label'].str.contains('F')]['F_type_is_correct_deeptm'].shape[0] - f_true_pos
    f_true_neg = df_benchmark.loc[~df_benchmark['label'].str.contains('F')]['F_type_is_correct_deeptm'].sum()
    # Calculate f_false_pos, excluding cases where the topology is correct according to F_is_correct_deeptm
    # Fix: use == False instead of ~ to handle object dtype correctly
    f_false_pos = df_benchmark.loc[
        (~df_benchmark['label'].str.contains('F')) &
        (df_benchmark['pred_topology_deeptm'].str.contains('F')) &
        (df_benchmark['F_is_correct_deeptm'] == False)
    ].shape[0]


    f_precision = f_true_pos / (f_true_pos + f_false_pos + 1e-6)
    f_recall = f_true_pos / (f_true_pos + f_false_neg + 1e-6)

    s_true_pos =  df_benchmark.loc[df_benchmark['label'].str.contains('S')]['S_type_is_correct_deeptm'].sum()
    s_false_neg =  df_benchmark.loc[df_benchmark['label'].str.contains('S')]['S_type_is_correct_deeptm'].shape[0] - s_true_pos
    s_true_neg = df_benchmark.loc[~df_benchmark['label'].str.contains('S')]['S_type_is_correct_deeptm'].sum()
    # Calculate s_false_pos, excluding cases where the Nterm is undetermined (U, ., or u)
    s_false_pos = df_benchmark.loc[
        (~df_benchmark['label'].str.contains('S')) &
        (df_benchmark['pred_topology_deeptm'].str.contains('S')) &
        (~df_benchmark['label'].str.startswith('U')) &
        (~df_benchmark['label'].str.startswith('.'))
    ].shape[0]
    s_precision = s_true_pos / (s_true_pos + s_false_pos + 1e-6)
    s_recall = s_true_pos / (s_true_pos + s_false_neg + 1e-6)

    t_true_pos =  df_benchmark.loc[df_benchmark['label'].str.contains('>')]['T_type_is_correct_deeptm'].sum()
    t_false_neg =  df_benchmark.loc[df_benchmark['label'].str.contains('>')]['T_type_is_correct_deeptm'].shape[0] - t_true_pos
    t_true_neg = df_benchmark.loc[~df_benchmark['label'].str.contains('>')]['T_type_is_correct_deeptm'].sum()
    # Calculate t_false_pos, excluding cases where the nterm is undetermined (U, ., or u)
    t_false_pos = df_benchmark.loc[
        (~df_benchmark['label'].str.contains('>')) &
        (df_benchmark['pred_topology_deeptm'].str.contains('>')) &
        (~df_benchmark['label'].str.startswith('U')) &
        (~df_benchmark['label'].str.startswith('.'))
    ].shape[0]
    t_precision = t_true_pos / (t_true_pos + t_false_pos + 1e-6)
    t_recall = t_true_pos / (t_true_pos + t_false_neg + 1e-6)


    # Legacy F1 calculation
    m_f1_legacy = 2 * (m_precision * m_recall) / (m_precision + m_recall + 1e-6)
    b_f1_legacy = 2 * (b_precision * b_recall) / (b_precision + b_recall + 1e-6)
    r_f1_legacy = 2 * (r_precision * r_recall) / (r_precision + r_recall + 1e-6)
    f_f1_legacy = 2 * (f_precision * f_recall) / (f_precision + f_recall + 1e-6)
    s_f1_legacy = 2 * (s_precision * s_recall) / (s_precision + s_recall + 1e-6)
    t_f1_legacy = 2 * (t_precision * t_recall) / (t_precision + t_recall + 1e-6)

    # New F1 calculation with errors using delta method
    # M type
    sample_is_m = (df_benchmark['label'].str.contains('M')).astype(int).values
    prediction_is_correct_m = df_benchmark['M_type_is_correct_deeptm'].fillna(False).astype(int).values
    m_f1, m_f1_err = f1_with_delta_se(sample_is_m, prediction_is_correct_m)
    assert np.abs(m_f1 - m_f1_legacy) < 1e-5, f"M F1 mismatch: {m_f1} vs {m_f1_legacy}"

    # B type
    sample_is_b = (df_benchmark['label'].str.contains('B')).astype(int).values
    prediction_is_correct_b = df_benchmark['B_type_is_correct_deeptm'].fillna(False).astype(int).values
    b_f1, b_f1_err = f1_with_delta_se(sample_is_b, prediction_is_correct_b)
    assert np.abs(b_f1 - b_f1_legacy) < 1e-5, f"B F1 mismatch: {b_f1} vs {b_f1_legacy}"

    # R type - verify confusion matrix construction step by step
    r_y_true = (df_benchmark['label'].str.contains('R')).astype(int).values
    r_type_correct = df_benchmark['R_type_is_correct_deeptm'].fillna(False).astype(int).values
    r_is_correct = df_benchmark['R_is_correct_deeptm'].fillna(False).astype(int).values
    pred_has_r = (df_benchmark['pred_topology_deeptm'].str.contains('R')).astype(int).values
    
    # Construct y_pred to match legacy confusion matrix:
    # TP: label has R AND R_type_is_correct_deeptm is True → y_pred = 1
    # FN: label has R AND R_type_is_correct_deeptm is False → y_pred = 0
    # TN: label doesn't have R AND R_type_is_correct_deeptm is True → y_pred = 0
    # FP: label doesn't have R AND pred has R AND R_is_correct_deeptm is False → y_pred = 1
    #     (all other cases where label doesn't have R → y_pred = 0)
    r_y_pred = np.where(
        r_y_true == 1,  # If label has R
        r_type_correct,  # y_pred = R_type_is_correct (1 if TP, 0 if FN)
        np.where((pred_has_r == 1) & (r_is_correct == 0), 1, 0)  # If label doesn't have R: y_pred = 1 only if FP
    )
    
    # Verify confusion matrix matches legacy
    # tp_vec = np.sum((r_y_true == 1) & (r_y_pred == 1))
    # fn_vec = np.sum((r_y_true == 1) & (r_y_pred == 0))
    # tn_vec = np.sum((r_y_true == 0) & (r_y_pred == 0))
    # fp_vec = np.sum((r_y_true == 0) & (r_y_pred == 1))
    # assert tp_vec == r_true_pos and fn_vec == r_false_neg and tn_vec == r_true_neg and fp_vec == r_false_pos, \
    #     f"R confusion matrix mismatch: Vector({tp_vec}, {fn_vec}, {tn_vec}, {fp_vec}) vs Legacy({r_true_pos}, {r_false_neg}, {r_true_neg}, {r_false_pos})"
    
    r_f1, r_f1_err = f1_with_delta_se_from_vectors(r_y_true, r_y_pred)
    assert np.abs(r_f1 - r_f1_legacy) < 1e-5, f"R F1 mismatch: {r_f1} vs {r_f1_legacy}"

    # F type - verify confusion matrix construction step by step
    f_y_true = (df_benchmark['label'].str.contains('F')).astype(int).values
    f_type_correct = df_benchmark['F_type_is_correct_deeptm'].fillna(False).astype(int).values
    f_is_correct = df_benchmark['F_is_correct_deeptm'].fillna(False).astype(int).values
    pred_has_f = (df_benchmark['pred_topology_deeptm'].str.contains('F')).astype(int).values
    
    # Construct y_pred to match legacy confusion matrix:
    # TP: label has F AND F_type_is_correct_deeptm is True → y_pred = 1
    # FN: label has F AND F_type_is_correct_deeptm is False → y_pred = 0
    # TN: label doesn't have F AND F_type_is_correct_deeptm is True → y_pred = 0
    # FP: label doesn't have F AND pred has F AND F_is_correct_deeptm is False → y_pred = 1
    #     (all other cases where label doesn't have F → y_pred = 0)
    f_y_pred = np.where(
        f_y_true == 1,  # If label has F
        f_type_correct,  # y_pred = F_type_is_correct (1 if TP, 0 if FN)
        np.where((pred_has_f == 1) & (f_is_correct == 0), 1, 0)  # If label doesn't have F: y_pred = 1 only if FP
    )
    
    # Verify confusion matrix matches legacy
    # tp_vec = np.sum((f_y_true == 1) & (f_y_pred == 1))
    # fn_vec = np.sum((f_y_true == 1) & (f_y_pred == 0))
    # tn_vec = np.sum((f_y_true == 0) & (f_y_pred == 0))
    # fp_vec = np.sum((f_y_true == 0) & (f_y_pred == 1))
    # assert tp_vec == f_true_pos and fn_vec == f_false_neg and tn_vec == f_true_neg and fp_vec == f_false_pos, \
    #     f"F confusion matrix mismatch: Vector({tp_vec}, {fn_vec}, {tn_vec}, {fp_vec}) vs Legacy({f_true_pos}, {f_false_neg}, {f_true_neg}, {f_false_pos})"
    
    f_f1, f_f1_err = f1_with_delta_se_from_vectors(f_y_true, f_y_pred)
    assert np.abs(f_f1 - f_f1_legacy) < 1e-5, f"F F1 mismatch: {f_f1} vs {f_f1_legacy}"

    # S type - mask only applied to FP (excludes undetermined), TP/FN/TN use all rows
    sample_is_s = (df_benchmark['label'].str.contains('S')).astype(int).values
    prediction_is_correct_s = df_benchmark['S_type_is_correct_deeptm'].fillna(False).astype(int).values
    # Construct y_pred:
    # TP: label has S AND S_type_is_correct=True → y_pred=1
    # FN: label has S AND S_type_is_correct=False → y_pred=0
    # TN: label doesn't have S AND S_type_is_correct=True → y_pred=0 (legacy TN uses S_type_is_correct)
    # FP: label doesn't have S AND pred has S AND not U → y_pred=1 (legacy FP doesn't check S_type_is_correct, only pred_topology)
    #     (all other cases where label doesn't have S → y_pred=0)
    s_y_true = sample_is_s
    pred_has_s = (df_benchmark['pred_topology_deeptm'].str.contains('S')).astype(int).values
    # Exclude undetermined labels: U, ., or u
    s_mask = ~(df_benchmark['label'].str.startswith('U') | 
               df_benchmark['label'].str.startswith('.')
    )
    s_y_pred = np.where(
        s_y_true == 1,  # If label has S
        prediction_is_correct_s,  # Use S_type_is_correct (1 if TP, 0 if FN)
        np.where(
            (pred_has_s == 1) & s_mask,  # If label doesn't have S: pred has S AND not U/./u → FP
            1,  # FP
            np.where(
                prediction_is_correct_s == 1,  # If label doesn't have S and S_type_is_correct=True
                0,  # TN (legacy TN uses S_type_is_correct)
                0   # Otherwise also 0 (wrong prediction but not FP if U/./u or pred doesn't have S)
            )
        )
    )
    # Verify confusion matrix matches legacy
    tp_vec = np.sum((s_y_true == 1) & (s_y_pred == 1))
    fn_vec = np.sum((s_y_true == 1) & (s_y_pred == 0))
    tn_vec = np.sum((s_y_true == 0) & (s_y_pred == 0))
    fp_vec = np.sum((s_y_true == 0) & (s_y_pred == 1))

    assert tp_vec == s_true_pos and fn_vec == s_false_neg and tn_vec == s_true_neg and fp_vec == s_false_pos, \
        f"S confusion matrix mismatch: Vector({tp_vec}, {fn_vec}, {tn_vec}, {fp_vec}) vs Legacy({s_true_pos}, {s_false_neg}, {s_true_neg}, {s_false_pos})"
    s_f1, s_f1_err = f1_with_delta_se_from_vectors(s_y_true, s_y_pred)
    assert np.abs(s_f1 - s_f1_legacy) < 1e-5, f"S F1 mismatch: {s_f1} vs {s_f1_legacy}"

    # T type - mask only applied to FP (excludes undetermined), TP/FN/TN use all rows
    sample_is_t = (df_benchmark['label'].str.contains('>')).astype(int).values
    prediction_is_correct_t = df_benchmark['T_type_is_correct_deeptm'].fillna(False).astype(int).values
    # Construct y_pred
    t_y_true = sample_is_t
    t_y_pred = np.where(prediction_is_correct_t == 1, sample_is_t, 1 - sample_is_t)
    # Apply mask to FP only: exclude undetermined labels (U, ., or u) from false positives
    t_mask = ~(df_benchmark['label'].str.startswith('U') | 
               df_benchmark['label'].str.startswith('.'))
    # For FP calculation, we need to exclude U labels, so set y_pred=0 for U labels where it would be FP
    # FP = label doesn't have > AND pred has > AND not U
    # So if label doesn't have > and is U, set y_pred=0 (not counted as FP)
    t_y_pred_fixed = np.where(
        (t_y_true == 0) & (~t_mask),  # If label doesn't have > and is U
        0,  # Set y_pred=0 (exclude from FP)
        t_y_pred  # Otherwise keep original y_pred
    )
    # Verify confusion matrix matches legacy
    tp_vec = np.sum((t_y_true == 1) & (t_y_pred_fixed == 1))
    fn_vec = np.sum((t_y_true == 1) & (t_y_pred_fixed == 0))
    tn_vec = np.sum((t_y_true == 0) & (t_y_pred_fixed == 0))
    fp_vec = np.sum((t_y_true == 0) & (t_y_pred_fixed == 1))
    assert tp_vec == t_true_pos and fn_vec == t_false_neg and tn_vec == t_true_neg and fp_vec == t_false_pos, \
        f"T confusion matrix mismatch: Vector({tp_vec}, {fn_vec}, {tn_vec}, {fp_vec}) vs Legacy({t_true_pos}, {t_false_neg}, {t_true_neg}, {t_false_pos})"
    t_f1, t_f1_err = f1_with_delta_se_from_vectors(t_y_true, t_y_pred_fixed)
    assert np.abs(t_f1 - t_f1_legacy) < 1e-5, f"T F1 mismatch: {t_f1} vs {t_f1_legacy}"

    all_metrics_dict['deeptm_total_f1_M'] = m_f1
    all_errors_dict['deeptm_total_f1_M'] = m_f1_err
    all_metrics_dict['deeptm_total_f1_B'] = b_f1
    all_errors_dict['deeptm_total_f1_B'] = b_f1_err
    all_metrics_dict['deeptm_total_f1_R'] = r_f1
    all_errors_dict['deeptm_total_f1_R'] = r_f1_err
    all_metrics_dict['deeptm_total_f1_F'] = f_f1
    all_errors_dict['deeptm_total_f1_F'] = f_f1_err
    all_metrics_dict['deeptm_total_f1_S'] = s_f1
    all_errors_dict['deeptm_total_f1_S'] = s_f1_err
    all_metrics_dict['deeptm_total_f1_T'] = t_f1
    all_errors_dict['deeptm_total_f1_T'] = t_f1_err




    data = {
        'Metric': [r'$\alpha$', r'$\beta$', 'R', 'F', 'SP', 'TP'],
        'F1': [m_f1, b_f1, r_f1, f_f1, s_f1, t_f1],
        "Error": [m_f1_err, b_f1_err, r_f1_err, f_f1_err, s_f1_err, t_f1_err]
    }

    print("Type_F1_all")
    print(pd.DataFrame(data).set_index('Metric'))

    sns.barplot(x='Metric', y='F1', data=data, ax=ax, color=palette['deeptm'],  edgecolor='black', width=0.3)
    ax.set_ylabel('F1 score')
    ax.set_xlabel('Type')
    sns.despine(ax=ax)
    # ax.legend().remove()

    ax = fig.add_subplot(axs[:,5:10])

    df_overlap = df_benchmark.loc[~df_benchmark['pred_topology_predtmsdeep'].isna()]
    ax.set_title(f'PredTMSDeep benchmark\n(n={len(df_overlap)})')

    m_true_pos_predtmsdeep =  df_overlap.loc[df_overlap['label'].str.contains('M')]['M_type_is_correct_predtmsdeep'].sum()
    m_false_neg_predtmsdeep =  df_overlap.loc[df_overlap['label'].str.contains('M')]['M_type_is_correct_predtmsdeep'].shape[0] - m_true_pos_predtmsdeep
    m_true_neg_predtmsdeep = df_overlap.loc[~df_overlap['label'].str.contains('M')]['M_type_is_correct_predtmsdeep'].sum()
    m_false_pos_predtmsdeep = df_overlap.loc[~df_overlap['label'].str.contains('M')]['M_type_is_correct_predtmsdeep'].shape[0] - m_true_neg_predtmsdeep
    m_precision_predtmsdeep = m_true_pos_predtmsdeep / (m_true_pos_predtmsdeep + m_false_pos_predtmsdeep + 1e-6)
    m_recall_predtmsdeep = m_true_pos_predtmsdeep / (m_true_pos_predtmsdeep + m_false_neg_predtmsdeep + 1e-6)

    b_true_pos_predtmsdeep =  df_overlap.loc[df_overlap['label'].str.contains('B')]['B_type_is_correct_predtmsdeep'].sum()
    b_false_neg_predtmsdeep =  df_overlap.loc[df_overlap['label'].str.contains('B')]['B_type_is_correct_predtmsdeep'].shape[0] - b_true_pos_predtmsdeep
    b_true_neg_predtmsdeep = df_overlap.loc[~df_overlap['label'].str.contains('B')]['B_type_is_correct_predtmsdeep'].sum()
    b_false_pos_predtmsdeep = df_overlap.loc[~df_overlap['label'].str.contains('B')]['B_type_is_correct_predtmsdeep'].shape[0] - b_true_neg_predtmsdeep
    b_precision_predtmsdeep = b_true_pos_predtmsdeep / (b_true_pos_predtmsdeep + b_false_pos_predtmsdeep + 1e-6)
    b_recall_predtmsdeep = b_true_pos_predtmsdeep / (b_true_pos_predtmsdeep + b_false_neg_predtmsdeep + 1e-6)

    s_true_pos_predtmsdeep =  df_overlap.loc[df_overlap['label'].str.contains('S')]['S_type_is_correct_predtmsdeep'].sum()
    s_false_neg_predtmsdeep =  df_overlap.loc[df_overlap['label'].str.contains('S')]['S_type_is_correct_predtmsdeep'].shape[0] - s_true_pos_predtmsdeep
    s_true_neg_predtmsdeep = df_overlap.loc[~df_overlap['label'].str.contains('S')]['S_type_is_correct_predtmsdeep'].sum()
    s_false_pos_predtmsdeep = df_overlap.loc[
        (~df_overlap['label'].str.contains('S')) &
        (df_overlap['pred_topology_predtmsdeep'].str.contains('S')) &
        (~df_overlap['label'].str.startswith('U')) &
        (~df_overlap['label'].str.startswith('.')) &
        (~df_overlap['label'].str.startswith('u'))
    ].shape[0]
    s_precision_predtmsdeep = s_true_pos_predtmsdeep / (s_true_pos_predtmsdeep + s_false_pos_predtmsdeep + 1e-6)
    s_recall_predtmsdeep = s_true_pos_predtmsdeep / (s_true_pos_predtmsdeep + s_false_neg_predtmsdeep + 1e-6)

    m_true_pos_deeptm =  df_overlap.loc[df_overlap['label'].str.contains('M')]['M_type_is_correct_deeptm'].sum()
    m_false_neg_deeptm =  df_overlap.loc[df_overlap['label'].str.contains('M')]['M_type_is_correct_deeptm'].shape[0] - m_true_pos_deeptm
    m_true_neg_deeptm = df_overlap.loc[~df_overlap['label'].str.contains('M')]['M_type_is_correct_deeptm'].sum()
    m_false_pos_deeptm = df_overlap.loc[~df_overlap['label'].str.contains('M')]['M_type_is_correct_deeptm'].shape[0] - m_true_neg_deeptm
    m_precision_deeptm = m_true_pos_deeptm / (m_true_pos_deeptm + m_false_pos_deeptm + 1e-6)
    m_recall_deeptm = m_true_pos_deeptm / (m_true_pos_deeptm + m_false_neg_deeptm + 1e-6)

    b_true_pos_deeptm =  df_overlap.loc[df_overlap['label'].str.contains('B')]['B_type_is_correct_deeptm'].sum()
    b_false_neg_deeptm =  df_overlap.loc[df_overlap['label'].str.contains('B')]['B_type_is_correct_deeptm'].shape[0] - b_true_pos_deeptm
    b_true_neg_deeptm = df_overlap.loc[~df_overlap['label'].str.contains('B')]['B_type_is_correct_deeptm'].sum()
    b_false_pos_deeptm = df_overlap.loc[~df_overlap['label'].str.contains('B')]['B_type_is_correct_deeptm'].shape[0] - b_true_neg_deeptm
    b_precision_deeptm = b_true_pos_deeptm / (b_true_pos_deeptm + b_false_pos_deeptm + 1e-6)
    b_recall_deeptm = b_true_pos_deeptm / (b_true_pos_deeptm + b_false_neg_deeptm + 1e-6)

    s_true_pos_deeptm =  df_overlap.loc[df_overlap['label'].str.contains('S')]['S_type_is_correct_deeptm'].sum()
    s_false_neg_deeptm =  df_overlap.loc[df_overlap['label'].str.contains('S')]['S_type_is_correct_deeptm'].shape[0] - s_true_pos_deeptm
    s_true_neg_deeptm = df_overlap.loc[~df_overlap['label'].str.contains('S')]['S_type_is_correct_deeptm'].sum()
    s_false_pos_deeptm = df_overlap.loc[
        (~df_overlap['label'].str.contains('S')) &
        (df_overlap['pred_topology_deeptm'].str.contains('S')) &
        (~df_overlap['label'].str.startswith('U')) &
        (~df_overlap['label'].str.startswith('.')) &
        (~df_overlap['label'].str.startswith('u'))
    ].shape[0]
    s_precision_deeptm = s_true_pos_deeptm / (s_true_pos_deeptm + s_false_pos_deeptm + 1e-6)
    s_recall_deeptm = s_true_pos_deeptm / (s_true_pos_deeptm + s_false_neg_deeptm + 1e-6)

    # Legacy F1 calculation
    m_f1_predtmsdeep_legacy = 2 * (m_precision_predtmsdeep * m_recall_predtmsdeep) / (m_precision_predtmsdeep + m_recall_predtmsdeep + 1e-6)
    b_f1_predtmsdeep_legacy = 2 * (b_precision_predtmsdeep * b_recall_predtmsdeep) / (b_precision_predtmsdeep + b_recall_predtmsdeep + 1e-6)
    s_f1_predtmsdeep_legacy = 2 * (s_precision_predtmsdeep * s_recall_predtmsdeep) / (s_precision_predtmsdeep + s_recall_predtmsdeep + 1e-6)
    m_f1_deeptm_legacy = 2 * (m_precision_deeptm * m_recall_deeptm) / (m_precision_deeptm + m_recall_deeptm + 1e-6)
    b_f1_deeptm_legacy = 2 * (b_precision_deeptm * b_recall_deeptm) / (b_precision_deeptm + b_recall_deeptm + 1e-6)
    s_f1_deeptm_legacy = 2 * (s_precision_deeptm * s_recall_deeptm) / (s_precision_deeptm + s_recall_deeptm + 1e-6)

    # New F1 calculation with errors using delta method
    # M type - predtmsdeep
    sample_is_m_predtmsdeep = (df_overlap['label'].str.contains('M')).astype(int).values
    prediction_is_correct_m_predtmsdeep = df_overlap['M_type_is_correct_predtmsdeep'].fillna(False).astype(int).values
    m_f1_predtmsdeep, m_f1_predtmsdeep_err = f1_with_delta_se(sample_is_m_predtmsdeep, prediction_is_correct_m_predtmsdeep)
    assert np.abs(m_f1_predtmsdeep - m_f1_predtmsdeep_legacy) < 1e-5, f"PredTMSDeep M F1 mismatch: {m_f1_predtmsdeep} vs {m_f1_predtmsdeep_legacy}"

    # B type - predtmsdeep
    sample_is_b_predtmsdeep = (df_overlap['label'].str.contains('B')).astype(int).values
    prediction_is_correct_b_predtmsdeep = df_overlap['B_type_is_correct_predtmsdeep'].fillna(False).astype(int).values
    b_f1_predtmsdeep, b_f1_predtmsdeep_err = f1_with_delta_se(sample_is_b_predtmsdeep, prediction_is_correct_b_predtmsdeep)
    assert np.abs(b_f1_predtmsdeep - b_f1_predtmsdeep_legacy) < 1e-5, f"PredTMSDeep B F1 mismatch: {b_f1_predtmsdeep} vs {b_f1_predtmsdeep_legacy}"

    # S type - predtmsdeep (exclude undetermined)
    s_mask_predtmsdeep = ~(df_overlap['label'].str.startswith('U') | 
                     df_overlap['label'].str.startswith('.') | 
                     df_overlap['label'].str.startswith('u'))
    sample_is_s_predtmsdeep = (df_overlap.loc[s_mask_predtmsdeep, 'label'].str.contains('S')).astype(int).values
    prediction_is_correct_s_predtmsdeep = df_overlap.loc[s_mask_predtmsdeep, 'S_type_is_correct_predtmsdeep'].fillna(False).astype(int).values
    s_f1_predtmsdeep, s_f1_predtmsdeep_err = f1_with_delta_se(sample_is_s_predtmsdeep, prediction_is_correct_s_predtmsdeep)
    assert np.abs(s_f1_predtmsdeep - s_f1_predtmsdeep_legacy) < 1e-5, f"PredTMSDeep S F1 mismatch: {s_f1_predtmsdeep} vs {s_f1_predtmsdeep_legacy}"

    # M type - deeptm
    sample_is_m_deeptm = (df_overlap['label'].str.contains('M')).astype(int).values
    prediction_is_correct_m_deeptm = df_overlap['M_type_is_correct_deeptm'].fillna(False).astype(int).values
    m_f1_deeptm, m_f1_deeptm_err = f1_with_delta_se(sample_is_m_deeptm, prediction_is_correct_m_deeptm)
    assert np.abs(m_f1_deeptm - m_f1_deeptm_legacy) < 1e-5, f"PredTMSDeep benchmark DeepTM M F1 mismatch: {m_f1_deeptm} vs {m_f1_deeptm_legacy}"

    # B type - deeptm
    sample_is_b_deeptm = (df_overlap['label'].str.contains('B')).astype(int).values
    prediction_is_correct_b_deeptm = df_overlap['B_type_is_correct_deeptm'].fillna(False).astype(int).values
    b_f1_deeptm, b_f1_deeptm_err = f1_with_delta_se(sample_is_b_deeptm, prediction_is_correct_b_deeptm)
    assert np.abs(b_f1_deeptm - b_f1_deeptm_legacy) < 1e-5, f"PredTMSDeep benchmark DeepTM B F1 mismatch: {b_f1_deeptm} vs {b_f1_deeptm_legacy}"

    # S type - deeptm (exclude undetermined)
    s_mask_deeptm = ~(df_overlap['label'].str.startswith('U') | 
                      df_overlap['label'].str.startswith('.') | 
                      df_overlap['label'].str.startswith('u'))
    sample_is_s_deeptm = (df_overlap.loc[s_mask_deeptm, 'label'].str.contains('S')).astype(int).values
    prediction_is_correct_s_deeptm = df_overlap.loc[s_mask_deeptm, 'S_type_is_correct_deeptm'].fillna(False).astype(int).values
    s_f1_deeptm, s_f1_deeptm_err = f1_with_delta_se(sample_is_s_deeptm, prediction_is_correct_s_deeptm)
    assert np.abs(s_f1_deeptm - s_f1_deeptm_legacy) < 1e-5, f"PredTMSDeep benchmark DeepTM S F1 mismatch: {s_f1_deeptm} vs {s_f1_deeptm_legacy}"

    all_metrics_dict['predtmsdeep_benchmark_deeptm_total_f1_M'] = m_f1_deeptm
    all_errors_dict['predtmsdeep_benchmark_deeptm_total_f1_M'] = m_f1_deeptm_err
    all_metrics_dict['predtmsdeep_benchmark_deeptm_total_f1_B'] = b_f1_deeptm
    all_errors_dict['predtmsdeep_benchmark_deeptm_total_f1_B'] = b_f1_deeptm_err
    all_metrics_dict['predtmsdeep_benchmark_deeptm_total_f1_S'] = s_f1_deeptm
    all_errors_dict['predtmsdeep_benchmark_deeptm_total_f1_S'] = s_f1_deeptm_err
    all_metrics_dict['predtmsdeep_benchmark_predtmsdeep_total_f1_M'] = m_f1_predtmsdeep
    all_errors_dict['predtmsdeep_benchmark_predtmsdeep_total_f1_M'] = m_f1_predtmsdeep_err
    all_metrics_dict['predtmsdeep_benchmark_predtmsdeep_total_f1_B'] = b_f1_predtmsdeep
    all_errors_dict['predtmsdeep_benchmark_predtmsdeep_total_f1_B'] = b_f1_predtmsdeep_err
    all_metrics_dict['predtmsdeep_benchmark_predtmsdeep_total_f1_S'] = s_f1_predtmsdeep
    all_errors_dict['predtmsdeep_benchmark_predtmsdeep_total_f1_S'] = s_f1_predtmsdeep_err


    data = {
        'Metric': [r'$\alpha$', r'$\alpha$', r'$\beta$', r'$\beta$', 'SP', 'SP'],
        'Method': ['deeptm', 'predtmsdeep'] * 3,
        'F1': [m_f1_deeptm, m_f1_predtmsdeep, b_f1_deeptm, b_f1_predtmsdeep, s_f1_deeptm, s_f1_predtmsdeep],
        "Err": [m_f1_deeptm_err, m_f1_predtmsdeep_err, b_f1_deeptm_err, b_f1_predtmsdeep_err, s_f1_deeptm_err, s_f1_predtmsdeep_err]
    }

    print("Type_F1_PredTMSDeep")
    print_df = pd.DataFrame(data)
    print_df['Metric'] = print_df['Metric'] + '_' + print_df['Method']
    print_df = print_df.drop('Method', axis=1)
    print(print_df.set_index('Metric'))

    sns.barplot(x='Metric', y='F1', hue='Method', data=data, ax=ax, edgecolor='black', width=0.3, palette=palette)
    ax.set_ylabel('F1 score')
    ax.set_xlabel('Type')
    sns.despine(ax=ax)
    ax.legend().remove()
    ax.yaxis.set_visible(False)


    ax = fig.add_subplot(axs[:,10:15])
    df_overlap = df_benchmark.loc[~df_benchmark['pred_topology_deeptmhmm'].isna()]
    ax.set_title(f'DeepTMHMM benchmark\n(n={len(df_overlap)})')

    m_true_pos_deeptmhmm =  df_overlap.loc[df_overlap['label'].str.contains('M')]['M_type_is_correct_deeptmhmm'].sum()
    m_false_neg_deeptmhmm =  df_overlap.loc[df_overlap['label'].str.contains('M')]['M_type_is_correct_deeptmhmm'].shape[0] - m_true_pos_deeptmhmm
    m_true_neg_deeptmhmm = df_overlap.loc[~df_overlap['label'].str.contains('M')]['M_type_is_correct_deeptmhmm'].sum()
    m_false_pos_deeptmhmm = df_overlap.loc[~df_overlap['label'].str.contains('M')]['M_type_is_correct_deeptmhmm'].shape[0] - m_true_neg_deeptmhmm
    m_precision_deeptmhmm = m_true_pos_deeptmhmm / (m_true_pos_deeptmhmm + m_false_pos_deeptmhmm + 1e-6)
    m_recall_deeptmhmm = m_true_pos_deeptmhmm / (m_true_pos_deeptmhmm + m_false_neg_deeptmhmm + 1e-6)

    b_true_pos_deeptmhmm =  df_overlap.loc[df_overlap['label'].str.contains('B')]['B_type_is_correct_deeptmhmm'].sum()
    b_false_neg_deeptmhmm =  df_overlap.loc[df_overlap['label'].str.contains('B')]['B_type_is_correct_deeptmhmm'].shape[0] - b_true_pos_deeptmhmm
    b_true_neg_deeptmhmm = df_overlap.loc[~df_overlap['label'].str.contains('B')]['B_type_is_correct_deeptmhmm'].sum()
    b_false_pos_deeptmhmm = df_overlap.loc[~df_overlap['label'].str.contains('B')]['B_type_is_correct_deeptmhmm'].shape[0] - b_true_neg_deeptmhmm
    b_precision_deeptmhmm = b_true_pos_deeptmhmm / (b_true_pos_deeptmhmm + b_false_pos_deeptmhmm + 1e-6)
    b_recall_deeptmhmm = b_true_pos_deeptmhmm / (b_true_pos_deeptmhmm + b_false_neg_deeptmhmm + 1e-6)

    s_true_pos_deeptmhmm =  df_overlap.loc[df_overlap['label'].str.contains('S')]['S_type_is_correct_deeptmhmm'].sum()
    s_false_neg_deeptmhmm =  df_overlap.loc[df_overlap['label'].str.contains('S')]['S_type_is_correct_deeptmhmm'].shape[0] - s_true_pos_deeptmhmm
    s_true_neg_deeptmhmm = df_overlap.loc[~df_overlap['label'].str.contains('S')]['S_type_is_correct_deeptmhmm'].sum()
    s_false_pos_deeptmhmm = df_overlap.loc[
        (~df_overlap['label'].str.contains('S')) &
        (df_overlap['pred_topology_deeptmhmm'].str.contains('S')) &
        (~df_overlap['label'].str.startswith('U')) &
        (~df_overlap['label'].str.startswith('.')) &
        (~df_overlap['label'].str.startswith('u'))
    ].shape[0]
    s_precision_deeptmhmm = s_true_pos_deeptmhmm / (s_true_pos_deeptmhmm + s_false_pos_deeptmhmm + 1e-6)
    s_recall_deeptmhmm = s_true_pos_deeptmhmm / (s_true_pos_deeptmhmm + s_false_neg_deeptmhmm + 1e-6)


    m_true_pos_deeptm =  df_overlap.loc[df_overlap['label'].str.contains('M')]['M_type_is_correct_deeptm'].sum()
    m_false_neg_deeptm =  df_overlap.loc[df_overlap['label'].str.contains('M')]['M_type_is_correct_deeptm'].shape[0] - m_true_pos_deeptm
    m_true_neg_deeptm = df_overlap.loc[~df_overlap['label'].str.contains('M')]['M_type_is_correct_deeptm'].sum()
    m_false_pos_deeptm = df_overlap.loc[~df_overlap['label'].str.contains('M')]['M_type_is_correct_deeptm'].shape[0] - m_true_neg_deeptm
    m_precision_deeptm = m_true_pos_deeptm / (m_true_pos_deeptm + m_false_pos_deeptm + 1e-6)
    m_recall_deeptm = m_true_pos_deeptm / (m_true_pos_deeptm + m_false_neg_deeptm + 1e-6)

    b_true_pos_deeptm =  df_overlap.loc[df_overlap['label'].str.contains('B')]['B_type_is_correct_deeptm'].sum()
    b_false_neg_deeptm =  df_overlap.loc[df_overlap['label'].str.contains('B')]['B_type_is_correct_deeptm'].shape[0] - b_true_pos_deeptm
    b_true_neg_deeptm = df_overlap.loc[~df_overlap['label'].str.contains('B')]['B_type_is_correct_deeptm'].sum()
    b_false_pos_deeptm = df_overlap.loc[~df_overlap['label'].str.contains('B')]['B_type_is_correct_deeptm'].shape[0] - b_true_neg_deeptm
    b_precision_deeptm = b_true_pos_deeptm / (b_true_pos_deeptm + b_false_pos_deeptm + 1e-6)
    b_recall_deeptm = b_true_pos_deeptm / (b_true_pos_deeptm + b_false_neg_deeptm + 1e-6)

    s_true_pos_deeptm =  df_overlap.loc[df_overlap['label'].str.contains('S')]['S_type_is_correct_deeptm'].sum()
    s_false_neg_deeptm =  df_overlap.loc[df_overlap['label'].str.contains('S')]['S_type_is_correct_deeptm'].shape[0] - s_true_pos_deeptm
    s_true_neg_deeptm = df_overlap.loc[~df_overlap['label'].str.contains('S')]['S_type_is_correct_deeptm'].sum()
    s_false_pos_deeptm = df_overlap.loc[
        (~df_overlap['label'].str.contains('S')) &
        (df_overlap['pred_topology_deeptm'].str.contains('S')) &
        (~df_overlap['label'].str.startswith('U')) &
        (~df_overlap['label'].str.startswith('.')) &
        (~df_overlap['label'].str.startswith('u'))
    ].shape[0]

    s_precision_deeptm = s_true_pos_deeptm / (s_true_pos_deeptm + s_false_pos_deeptm + 1e-6)
    s_recall_deeptm = s_true_pos_deeptm / (s_true_pos_deeptm + s_false_neg_deeptm + 1e-6)

    # Legacy F1 calculation
    m_f1_deeptmhmm_legacy = 2 * (m_precision_deeptmhmm * m_recall_deeptmhmm) / (m_precision_deeptmhmm + m_recall_deeptmhmm + 1e-6)
    b_f1_deeptmhmm_legacy = 2 * (b_precision_deeptmhmm * b_recall_deeptmhmm) / (b_precision_deeptmhmm + b_recall_deeptmhmm + 1e-6)
    s_f1_deeptmhmm_legacy = 2 * (s_precision_deeptmhmm * s_recall_deeptmhmm) / (s_precision_deeptmhmm + s_recall_deeptmhmm + 1e-6)
    m_f1_deeptm_legacy = 2 * (m_precision_deeptm * m_recall_deeptm) / (m_precision_deeptm + m_recall_deeptm + 1e-6)
    b_f1_deeptm_legacy = 2 * (b_precision_deeptm * b_recall_deeptm) / (b_precision_deeptm + b_recall_deeptm + 1e-6)
    s_f1_deeptm_legacy = 2 * (s_precision_deeptm * s_recall_deeptm) / (s_precision_deeptm + s_recall_deeptm + 1e-6)

    # New F1 calculation with errors using delta method
    # M type - deeptmhmm
    sample_is_m_deeptmhmm = (df_overlap['label'].str.contains('M')).astype(int).values
    prediction_is_correct_m_deeptmhmm = df_overlap['M_type_is_correct_deeptmhmm'].fillna(False).astype(int).values
    m_f1_deeptmhmm, m_f1_deeptmhmm_err = f1_with_delta_se(sample_is_m_deeptmhmm, prediction_is_correct_m_deeptmhmm)
    assert np.abs(m_f1_deeptmhmm - m_f1_deeptmhmm_legacy) < 1e-5, f"DeepTMHMM M F1 mismatch: {m_f1_deeptmhmm} vs {m_f1_deeptmhmm_legacy}"

    # B type - deeptmhmm
    sample_is_b_deeptmhmm = (df_overlap['label'].str.contains('B')).astype(int).values
    prediction_is_correct_b_deeptmhmm = df_overlap['B_type_is_correct_deeptmhmm'].fillna(False).astype(int).values
    b_f1_deeptmhmm, b_f1_deeptmhmm_err = f1_with_delta_se(sample_is_b_deeptmhmm, prediction_is_correct_b_deeptmhmm)
    assert np.abs(b_f1_deeptmhmm - b_f1_deeptmhmm_legacy) < 1e-5, f"DeepTMHMM B F1 mismatch: {b_f1_deeptmhmm} vs {b_f1_deeptmhmm_legacy}"

    # S type - deeptmhmm (exclude undetermined)
    s_mask_deeptmhmm = ~(df_overlap['label'].str.startswith('U') | 
                         df_overlap['label'].str.startswith('.') | 
                         df_overlap['label'].str.startswith('u'))
    sample_is_s_deeptmhmm = (df_overlap.loc[s_mask_deeptmhmm, 'label'].str.contains('S')).astype(int).values
    prediction_is_correct_s_deeptmhmm = df_overlap.loc[s_mask_deeptmhmm, 'S_type_is_correct_deeptmhmm'].fillna(False).astype(int).values
    s_f1_deeptmhmm, s_f1_deeptmhmm_err = f1_with_delta_se(sample_is_s_deeptmhmm, prediction_is_correct_s_deeptmhmm)
    assert np.abs(s_f1_deeptmhmm - s_f1_deeptmhmm_legacy) < 1e-5, f"DeepTMHMM S F1 mismatch: {s_f1_deeptmhmm} vs {s_f1_deeptmhmm_legacy}"

    # M type - deeptm
    sample_is_m_deeptm = (df_overlap['label'].str.contains('M')).astype(int).values
    prediction_is_correct_m_deeptm = df_overlap['M_type_is_correct_deeptm'].fillna(False).astype(int).values
    m_f1_deeptm, m_f1_deeptm_err = f1_with_delta_se(sample_is_m_deeptm, prediction_is_correct_m_deeptm)
    assert np.abs(m_f1_deeptm - m_f1_deeptm_legacy) < 1e-5, f"DeepTMHMM benchmark DeepTM M F1 mismatch: {m_f1_deeptm} vs {m_f1_deeptm_legacy}"

    # B type - deeptm
    sample_is_b_deeptm = (df_overlap['label'].str.contains('B')).astype(int).values
    prediction_is_correct_b_deeptm = df_overlap['B_type_is_correct_deeptm'].fillna(False).astype(int).values
    b_f1_deeptm, b_f1_deeptm_err = f1_with_delta_se(sample_is_b_deeptm, prediction_is_correct_b_deeptm)
    assert np.abs(b_f1_deeptm - b_f1_deeptm_legacy) < 1e-5, f"DeepTMHMM benchmark DeepTM B F1 mismatch: {b_f1_deeptm} vs {b_f1_deeptm_legacy}"

    # S type - deeptm (exclude undetermined)
    s_mask_deeptm = ~(df_overlap['label'].str.startswith('U') | 
                      df_overlap['label'].str.startswith('.') | 
                      df_overlap['label'].str.startswith('u'))
    sample_is_s_deeptm = (df_overlap.loc[s_mask_deeptm, 'label'].str.contains('S')).astype(int).values
    prediction_is_correct_s_deeptm = df_overlap.loc[s_mask_deeptm, 'S_type_is_correct_deeptm'].fillna(False).astype(int).values
    s_f1_deeptm, s_f1_deeptm_err = f1_with_delta_se(sample_is_s_deeptm, prediction_is_correct_s_deeptm)
    assert np.abs(s_f1_deeptm - s_f1_deeptm_legacy) < 1e-5, f"DeepTMHMM benchmark DeepTM S F1 mismatch: {s_f1_deeptm} vs {s_f1_deeptm_legacy}"

    all_metrics_dict['deeptmhmm_benchmark_deeptm_total_f1_M'] = m_f1_deeptm
    all_errors_dict['deeptmhmm_benchmark_deeptm_total_f1_M'] = m_f1_deeptm_err
    all_metrics_dict['deeptmhmm_benchmark_deeptm_total_f1_B'] = b_f1_deeptm
    all_errors_dict['deeptmhmm_benchmark_deeptm_total_f1_B'] = b_f1_deeptm_err
    all_metrics_dict['deeptmhmm_benchmark_deeptm_total_f1_S'] = s_f1_deeptm
    all_errors_dict['deeptmhmm_benchmark_deeptm_total_f1_S'] = s_f1_deeptm_err
    all_metrics_dict['deeptmhmm_benchmark_deeptmhmm_total_f1_M'] = m_f1_deeptmhmm
    all_errors_dict['deeptmhmm_benchmark_deeptmhmm_total_f1_M'] = m_f1_deeptmhmm_err
    all_metrics_dict['deeptmhmm_benchmark_deeptmhmm_total_f1_B'] = b_f1_deeptmhmm
    all_errors_dict['deeptmhmm_benchmark_deeptmhmm_total_f1_B'] = b_f1_deeptmhmm_err
    all_metrics_dict['deeptmhmm_benchmark_deeptmhmm_total_f1_S'] = s_f1_deeptmhmm
    all_errors_dict['deeptmhmm_benchmark_deeptmhmm_total_f1_S'] = s_f1_deeptmhmm_err


    data = {
        'Metric': [r'$\alpha$', r'$\alpha$', r'$\beta$', r'$\beta$', 'SP', 'SP'],
        'Method': ['deeptm', 'deeptmhmm'] * 3,
        'F1': [m_f1_deeptm, m_f1_deeptmhmm, b_f1_deeptm, b_f1_deeptmhmm, s_f1_deeptm, s_f1_deeptmhmm],
        "Error": [m_f1_deeptm_err, m_f1_deeptmhmm_err, b_f1_deeptm_err, b_f1_deeptmhmm_err, s_f1_deeptm_err, s_f1_deeptmhmm_err]
    }

    print("Type_F1_DeepTMHMM")
    print_df = pd.DataFrame(data)
    print_df['Metric'] = print_df['Metric'] + '_' + print_df['Method']
    print_df = print_df.drop('Method', axis=1)
    print(print_df.set_index('Metric'))

    sns.barplot(x='Metric', y='F1', hue='Method', data=data, ax=ax, edgecolor='black', width=0.3, palette=palette)
    ax.set_ylabel('F1 score')
    ax.set_xlabel('Type')
    sns.despine(ax=ax)
    ax.legend().remove()
    ax.yaxis.set_visible(False)

    # SignalP benchmark
    df_overlap = df_benchmark.loc[~df_benchmark['pred_topology_signalp'].isna()]

    s_true_pos_signalp =  df_overlap.loc[df_overlap['label'].str.contains('S')]['S_type_is_correct_signalp'].sum()
    s_false_neg_signalp =  df_overlap.loc[df_overlap['label'].str.contains('S')]['S_type_is_correct_signalp'].shape[0] - s_true_pos_signalp
    s_true_neg_signalp = df_overlap.loc[~df_overlap['label'].str.contains('S')]['S_type_is_correct_signalp'].sum()
    s_false_pos_signalp = df_overlap.loc[
        (~df_overlap['label'].str.contains('S')) &
        (df_overlap['pred_topology_signalp'].str.contains('S')) &
        (~df_overlap['label'].str.startswith('U')) &
        (~df_overlap['label'].str.startswith('.')) &
        (~df_overlap['label'].str.startswith('u'))
    ].shape[0]
    s_precision_signalp = s_true_pos_signalp / (s_true_pos_signalp + s_false_pos_signalp + 1e-6)
    s_recall_signalp = s_true_pos_signalp / (s_true_pos_signalp + s_false_neg_signalp + 1e-6)

    s_true_pos_deeptm =  df_overlap.loc[df_overlap['label'].str.contains('S')]['S_type_is_correct_deeptm'].sum()
    s_false_neg_deeptm =  df_overlap.loc[df_overlap['label'].str.contains('S')]['S_type_is_correct_deeptm'].shape[0] - s_true_pos_deeptm
    s_true_neg_deeptm = df_overlap.loc[~df_overlap['label'].str.contains('S')]['S_type_is_correct_deeptm'].sum()
    s_false_pos_deeptm = df_overlap.loc[
        (~df_overlap['label'].str.contains('S')) &
        (df_overlap['pred_topology_deeptm'].str.contains('S')) &
        (~df_overlap['label'].str.startswith('U')) &
        (~df_overlap['label'].str.startswith('.')) &
        (~df_overlap['label'].str.startswith('u'))
    ].shape[0]
    s_precision_deeptm = s_true_pos_deeptm / (s_true_pos_deeptm + s_false_pos_deeptm + 1e-6)
    s_recall_deeptm = s_true_pos_deeptm / (s_true_pos_deeptm + s_false_neg_deeptm + 1e-6)

    # Legacy F1 calculation
    s_f1_signalp_legacy = 2 * (s_precision_signalp * s_recall_signalp) / (s_precision_signalp + s_recall_signalp + 1e-6)
    s_f1_deeptm_legacy = 2 * (s_precision_deeptm * s_recall_deeptm) / (s_precision_deeptm + s_recall_deeptm + 1e-6)

    # New F1 calculation with errors using delta method
    # S type - signalp (exclude undetermined)
    s_mask_signalp = ~(df_overlap['label'].str.startswith('U') | 
                       df_overlap['label'].str.startswith('.') | 
                       df_overlap['label'].str.startswith('u'))
    sample_is_s_signalp = (df_overlap.loc[s_mask_signalp, 'label'].str.contains('S')).astype(int).values
    prediction_is_correct_s_signalp = df_overlap.loc[s_mask_signalp, 'S_type_is_correct_signalp'].fillna(False).astype(int).values
    s_f1_signalp, s_f1_signalp_err = f1_with_delta_se(sample_is_s_signalp, prediction_is_correct_s_signalp)
    assert np.abs(s_f1_signalp - s_f1_signalp_legacy) < 1e-5, f"SignalP S F1 mismatch: {s_f1_signalp} vs {s_f1_signalp_legacy}"

    # S type - deeptm (exclude undetermined)
    s_mask_deeptm = ~(df_overlap['label'].str.startswith('U') | 
                      df_overlap['label'].str.startswith('.') | 
                      df_overlap['label'].str.startswith('u'))
    sample_is_s_deeptm = (df_overlap.loc[s_mask_deeptm, 'label'].str.contains('S')).astype(int).values
    prediction_is_correct_s_deeptm = df_overlap.loc[s_mask_deeptm, 'S_type_is_correct_deeptm'].fillna(False).astype(int).values
    s_f1_deeptm, s_f1_deeptm_err = f1_with_delta_se(sample_is_s_deeptm, prediction_is_correct_s_deeptm)
    assert np.abs(s_f1_deeptm - s_f1_deeptm_legacy) < 1e-5, f"SignalP benchmark DeepTM S F1 mismatch: {s_f1_deeptm} vs {s_f1_deeptm_legacy}"

    all_metrics_dict['signalp_benchmark_deeptm_total_f1_S'] = s_f1_deeptm
    all_errors_dict['signalp_benchmark_deeptm_total_f1_S'] = s_f1_deeptm_err
    all_metrics_dict['signalp_benchmark_signalp_total_f1_S'] = s_f1_signalp
    all_errors_dict['signalp_benchmark_signalp_total_f1_S'] = s_f1_signalp_err

    data = {
        'Metric': [ 'SP', 'SP'],
        'Method': ['deeptm', 'signalp'],
        'F1': [s_f1_deeptm, s_f1_signalp],
        "Error": [s_f1_deeptm_err, s_f1_signalp_err]
    }

    print("Type_F1_SignalP")
    print_df = pd.DataFrame(data)
    print_df['Metric'] = print_df['Metric'] + '_' + print_df['Method']
    print_df = print_df.drop('Method', axis=1)
    print(print_df.set_index('Metric'))
    
    # Note: This plot section doesn't have a barplot call visible, so error bars will be added if a plot is created


    fig.savefig(f'{out_dir}/type_f1.png', dpi=300)







    # topology
    fig = plt.figure(figsize=(16,4))
    axs = matplotlib.gridspec.GridSpec(
                    nrows=2,
                    ncols=20,
                    # width_ratios=[0.6,2],
                    height_ratios=None,#[2,2,0.5,0.5 ,2,2,2,1],
                    wspace=0.3,
                    hspace=0,
                    #height_ratios=[3,0.5,1],
                )


    print('Full data')
    # columns_to_check = ['tm_is_correct_deeptm', 'nterm_is_correct_deeptm']
    columns_to_check = ['whole_is_correct_deeptm', 'tm_is_correct_deeptm', 'nterm_is_correct_deeptm']
    df_sub = df_benchmark.loc[df_benchmark['label'].str.contains('M')]
    n_m = len(df_sub)
    percent_true_m = {col: df_sub[col].mean() * 100 for col in columns_to_check}
    percent_err_m = {col: np.sqrt((percent_true_m[col]/100) * (1 - percent_true_m[col]/100) / n_m) * 100 for col in columns_to_check}
    percent_true_df = pd.DataFrame(list(percent_true_m.items()), columns=[f'M (n={n_m})', 'Percent_True']).set_index(f'M (n={n_m})').round(2)
    print(percent_true_df)

    all_metrics_dict['deeptm_total_M_whole_is_correct'] = percent_true_m['whole_is_correct_deeptm']
    all_errors_dict['deeptm_total_M_whole_is_correct'] = percent_err_m['whole_is_correct_deeptm']
    all_metrics_dict['deeptm_total_M_tm_is_correct'] = percent_true_m['tm_is_correct_deeptm']
    all_errors_dict['deeptm_total_M_tm_is_correct'] = percent_err_m['tm_is_correct_deeptm']
    all_metrics_dict['deeptm_total_M_nterm_is_correct'] = percent_true_m['nterm_is_correct_deeptm']
    all_errors_dict['deeptm_total_M_nterm_is_correct'] = percent_err_m['nterm_is_correct_deeptm']


    df_sub = df_benchmark.loc[df_benchmark['label'].str.contains('B')]
    n_b = len(df_sub)
    percent_true_b = {col: df_sub[col].mean() * 100 for col in columns_to_check}
    percent_err_b = {col: np.sqrt((percent_true_b[col]/100) * (1 - percent_true_b[col]/100) / n_b) * 100 for col in columns_to_check}
    percent_true_df = pd.DataFrame(list(percent_true_b.items()), columns=[f'B (n={n_b})', 'Percent_True']).set_index(f'B (n={n_b})').round(2)
    print(percent_true_df)

    all_metrics_dict['deeptm_total_B_whole_is_correct'] = percent_true_b['whole_is_correct_deeptm']
    all_errors_dict['deeptm_total_B_whole_is_correct'] = percent_err_b['whole_is_correct_deeptm']
    all_metrics_dict['deeptm_total_B_tm_is_correct'] = percent_true_b['tm_is_correct_deeptm']
    all_errors_dict['deeptm_total_B_tm_is_correct'] = percent_err_b['tm_is_correct_deeptm']
    all_metrics_dict['deeptm_total_B_nterm_is_correct'] = percent_true_b['nterm_is_correct_deeptm']
    all_errors_dict['deeptm_total_B_nterm_is_correct'] = percent_err_b['nterm_is_correct_deeptm']

    columns_to_check = ['R_is_correct_deeptm']
    df_sub = df_benchmark.loc[df_benchmark['label'].str.contains('R')]
    n_r = len(df_sub)
    percent_true_r = {col: df_sub[col].mean() * 100 for col in columns_to_check}
    percent_err_r = {col: np.sqrt((percent_true_r[col]/100) * (1 - percent_true_r[col]/100) / n_r) * 100 for col in columns_to_check}
    percent_true_df = pd.DataFrame(list(percent_true_r.items()), columns=[f'R (n={n_r})', 'Percent_True']).set_index(f'R (n={n_r})').round(2)
    all_metrics_dict['deeptm_total_R_is_correct'] = percent_true_r['R_is_correct_deeptm']
    all_errors_dict['deeptm_total_R_is_correct'] = percent_err_r['R_is_correct_deeptm']
    print(percent_true_df)


    columns_to_check = ['F_is_correct_deeptm']
    df_sub = df_benchmark.loc[df_benchmark['label'].str.contains('F')]
    n_f = len(df_sub)
    percent_true_f = {col: df_sub[col].mean() * 100 for col in columns_to_check}
    percent_err_f = {col: np.sqrt((percent_true_f[col]/100) * (1 - percent_true_f[col]/100) / n_f) * 100 for col in columns_to_check}
    percent_true_df = pd.DataFrame(list(percent_true_f.items()), columns=[f'F (n={n_f})', 'Percent_True']).set_index(f'F (n={n_f})').round(2)
    all_metrics_dict['deeptm_total_F_is_correct'] = percent_true_f['F_is_correct_deeptm']
    all_errors_dict['deeptm_total_F_is_correct'] = percent_err_f['F_is_correct_deeptm']
    print(percent_true_df)

    columns_to_check = ['S0_is_correct_deeptm', 'S1_is_correct_deeptm', 'S2_is_correct_deeptm', 'S3_is_correct_deeptm']
    df_sub = df_benchmark.loc[df_benchmark['label'].str.contains('S')]
    n_s = len(df_sub)
    percent_true_s = {col: df_sub[col].mean() * 100 for col in columns_to_check}
    percent_err_s = {col: np.sqrt((percent_true_s[col]/100) * (1 - percent_true_s[col]/100) / n_s) * 100 for col in columns_to_check}
    percent_true_df = pd.DataFrame(list(percent_true_s.items()), columns=[f'S (n={n_s})', 'Percent_True']).set_index(f'S (n={n_s})').round(2)
    all_metrics_dict['deeptm_total_S0_is_correct'] = percent_true_s['S0_is_correct_deeptm']
    all_errors_dict['deeptm_total_S0_is_correct'] = percent_err_s['S0_is_correct_deeptm']
    all_metrics_dict['deeptm_total_S1_is_correct'] = percent_true_s['S1_is_correct_deeptm']
    all_errors_dict['deeptm_total_S1_is_correct'] = percent_err_s['S1_is_correct_deeptm']
    all_metrics_dict['deeptm_total_S2_is_correct'] = percent_true_s['S2_is_correct_deeptm']
    all_errors_dict['deeptm_total_S2_is_correct'] = percent_err_s['S2_is_correct_deeptm']
    all_metrics_dict['deeptm_total_S3_is_correct'] = percent_true_s['S3_is_correct_deeptm']
    all_errors_dict['deeptm_total_S3_is_correct'] = percent_err_s['S3_is_correct_deeptm']

    print(percent_true_df)

    columns_to_check = ['T0_is_correct_deeptm', 'T1_is_correct_deeptm', 'T2_is_correct_deeptm', 'T3_is_correct_deeptm']
    df_sub = df_benchmark.loc[df_benchmark['label'].str.contains('>')]
    n_t = len(df_sub)
    percent_true_t = {col: df_sub[col].mean() * 100 for col in columns_to_check}
    percent_err_t = {col: np.sqrt((percent_true_t[col]/100) * (1 - percent_true_t[col]/100) / n_t) * 100 for col in columns_to_check}
    percent_true_df = pd.DataFrame(list(percent_true_t.items()), columns=[f'T (n={n_t})', 'Percent_True']).set_index(f'T (n={n_t})').round(2)

    all_metrics_dict['deeptm_total_T0_is_correct'] = percent_true_t['T0_is_correct_deeptm']
    all_errors_dict['deeptm_total_T0_is_correct'] = percent_err_t['T0_is_correct_deeptm']
    all_metrics_dict['deeptm_total_T1_is_correct'] = percent_true_t['T1_is_correct_deeptm']
    all_errors_dict['deeptm_total_T1_is_correct'] = percent_err_t['T1_is_correct_deeptm']
    all_metrics_dict['deeptm_total_T2_is_correct'] = percent_true_t['T2_is_correct_deeptm']
    all_errors_dict['deeptm_total_T2_is_correct'] = percent_err_t['T2_is_correct_deeptm']
    all_metrics_dict['deeptm_total_T3_is_correct'] = percent_true_t['T3_is_correct_deeptm']
    all_errors_dict['deeptm_total_T3_is_correct'] = percent_err_t['T3_is_correct_deeptm']
    print(percent_true_df)


    ax = fig.add_subplot(axs[:,:10])
    ax.set_title('All data (pooled DeepTM test predictions)')
    data = {
        'Metric': [r'$\alpha$'+f'\n(n={n_m})', r'$\beta$' + f'\n(n={n_b})', 'R' + f'\n(n={n_r})', r'F' + f'\n(n={n_f})', r'SP$\pm$0' + f'\n(n={n_s})', r'TP$\pm$0' + f'\n(n={n_t})'],
        'Percent_True': [
            percent_true_m['whole_is_correct_deeptm'], percent_true_b['whole_is_correct_deeptm'], percent_true_r['R_is_correct_deeptm'], percent_true_f['F_is_correct_deeptm'], percent_true_s['S0_is_correct_deeptm'], percent_true_t['T0_is_correct_deeptm']
        ],
        "Error": [percent_err_m['whole_is_correct_deeptm'], percent_err_b['whole_is_correct_deeptm'], percent_err_r['R_is_correct_deeptm'], percent_err_f['F_is_correct_deeptm'], percent_err_s['S0_is_correct_deeptm'], percent_err_t['T0_is_correct_deeptm']]
    }
    sns.barplot(x='Metric', y='Percent_True', data=data, ax=ax, color=palette['deeptm'],  edgecolor='black', width=0.3)
    ax.set_ylabel('% correct')
    ax.set_xlabel('Feature')
    sns.despine(ax=ax)


    # Benchmarking against PredTMSDeep - use the overlapping data
    print('PredTMSDeep performance')

    df_overlap = df_benchmark.loc[~df_benchmark['pred_topology_predtmsdeep'].isna()]
    columns_to_check = ['whole_is_correct_predtmsdeep', 'whole_is_correct_deeptm', 'tm_is_correct_predtmsdeep', 'tm_is_correct_deeptm', 'nterm_is_correct_predtmsdeep', 'nterm_is_correct_deeptm']

    df_sub = df_overlap[df_overlap['label'].str.contains('M')]
    n_m = len(df_sub)
    percent_true_m = {col: df_sub[col].mean() * 100 for col in columns_to_check}
    percent_err_m = {col: np.sqrt((percent_true_m[col]/100) * (1 - percent_true_m[col]/100) / n_m) * 100 for col in columns_to_check}
    percent_true_df = pd.DataFrame(list(percent_true_m.items()), columns=[f'M (n={n_m})', 'Percent_True']).set_index(f'M (n={n_m})').round(2)
    print(percent_true_df)

    all_metrics_dict['predtmsdeep_benchmark_deeptm_M_whole_is_correct'] = percent_true_m['whole_is_correct_deeptm']
    all_errors_dict['predtmsdeep_benchmark_deeptm_M_whole_is_correct'] = percent_err_m['whole_is_correct_deeptm']
    all_metrics_dict['predtmsdeep_benchmark_deeptm_M_tm_is_correct'] = percent_true_m['tm_is_correct_deeptm']
    all_errors_dict['predtmsdeep_benchmark_deeptm_M_tm_is_correct'] = percent_err_m['tm_is_correct_deeptm']
    all_metrics_dict['predtmsdeep_benchmark_deeptm_M_nterm_is_correct'] = percent_true_m['nterm_is_correct_deeptm']
    all_errors_dict['predtmsdeep_benchmark_deeptm_M_nterm_is_correct'] = percent_err_m['nterm_is_correct_deeptm']
    all_metrics_dict['predtmsdeep_benchmark_predtmsdeep_M_whole_is_correct'] = percent_true_m['whole_is_correct_predtmsdeep']
    all_errors_dict['predtmsdeep_benchmark_predtmsdeep_M_whole_is_correct'] = percent_err_m['whole_is_correct_predtmsdeep']
    all_metrics_dict['predtmsdeep_benchmark_predtmsdeep_M_tm_is_correct'] = percent_true_m['tm_is_correct_predtmsdeep']
    all_errors_dict['predtmsdeep_benchmark_predtmsdeep_M_tm_is_correct'] = percent_err_m['tm_is_correct_predtmsdeep']
    all_metrics_dict['predtmsdeep_benchmark_predtmsdeep_M_nterm_is_correct'] = percent_true_m['nterm_is_correct_predtmsdeep']
    all_errors_dict['predtmsdeep_benchmark_predtmsdeep_M_nterm_is_correct'] = percent_err_m['nterm_is_correct_predtmsdeep']

    df_sub = df_overlap[df_overlap['label'].str.contains('B')]
    n_b = len(df_sub)
    percent_true_b = {col: df_sub[col].mean() * 100 for col in columns_to_check}
    percent_err_b = {col: np.sqrt((percent_true_b[col]/100) * (1 - percent_true_b[col]/100) / n_b) * 100 for col in columns_to_check}
    percent_true_df = pd.DataFrame(list(percent_true_b.items()), columns=[f'B (n={n_b})', 'Percent_True']).set_index(f'B (n={n_b})').round(2)
    print(percent_true_df)

    all_metrics_dict['predtmsdeep_benchmark_deeptm_B_whole_is_correct'] = percent_true_b['whole_is_correct_deeptm']
    all_errors_dict['predtmsdeep_benchmark_deeptm_B_whole_is_correct'] = percent_err_b['whole_is_correct_deeptm']
    all_metrics_dict['predtmsdeep_benchmark_deeptm_B_tm_is_correct'] = percent_true_b['tm_is_correct_deeptm']
    all_errors_dict['predtmsdeep_benchmark_deeptm_B_tm_is_correct'] = percent_err_b['tm_is_correct_deeptm']
    all_metrics_dict['predtmsdeep_benchmark_deeptm_B_nterm_is_correct'] = percent_true_b['nterm_is_correct_deeptm']
    all_errors_dict['predtmsdeep_benchmark_deeptm_B_nterm_is_correct'] = percent_err_b['nterm_is_correct_deeptm']
    all_metrics_dict['predtmsdeep_benchmark_predtmsdeep_B_whole_is_correct'] = percent_true_b['whole_is_correct_predtmsdeep']
    all_errors_dict['predtmsdeep_benchmark_predtmsdeep_B_whole_is_correct'] = percent_err_b['whole_is_correct_predtmsdeep']
    all_metrics_dict['predtmsdeep_benchmark_predtmsdeep_B_tm_is_correct'] = percent_true_b['tm_is_correct_predtmsdeep']
    all_errors_dict['predtmsdeep_benchmark_predtmsdeep_B_tm_is_correct'] = percent_err_b['tm_is_correct_predtmsdeep']
    all_metrics_dict['predtmsdeep_benchmark_predtmsdeep_B_nterm_is_correct'] = percent_true_b['nterm_is_correct_predtmsdeep']
    all_errors_dict['predtmsdeep_benchmark_predtmsdeep_B_nterm_is_correct'] = percent_err_b['nterm_is_correct_predtmsdeep']

    columns_to_check = ['S0_is_correct_predtmsdeep', 'S0_is_correct_deeptm', 'S1_is_correct_predtmsdeep', 'S1_is_correct_deeptm', 'S2_is_correct_predtmsdeep', 'S2_is_correct_deeptm', 'S3_is_correct_predtmsdeep', 'S3_is_correct_deeptm']
    df_sub = df_overlap[df_overlap['label'].str.contains('S')]
    n_s = len(df_sub)
    percent_true_s = {col: df_sub[col].mean() * 100 for col in columns_to_check}
    percent_err_s = {col: np.sqrt((percent_true_s[col]/100) * (1 - percent_true_s[col]/100) / n_s) * 100 for col in columns_to_check}
    percent_true_df = pd.DataFrame(list(percent_true_s.items()), columns=[f'S (n={n_s})', 'Percent_True']).set_index(f'S (n={n_s})').round(2)
    print(percent_true_df)

    all_metrics_dict['predtmsdeep_benchmark_deeptm_S0_is_correct'] = percent_true_s['S0_is_correct_deeptm']
    all_errors_dict['predtmsdeep_benchmark_deeptm_S0_is_correct'] = percent_err_s['S0_is_correct_deeptm']
    all_metrics_dict['predtmsdeep_benchmark_deeptm_S1_is_correct'] = percent_true_s['S1_is_correct_deeptm']
    all_errors_dict['predtmsdeep_benchmark_deeptm_S1_is_correct'] = percent_err_s['S1_is_correct_deeptm']
    all_metrics_dict['predtmsdeep_benchmark_deeptm_S2_is_correct'] = percent_true_s['S2_is_correct_deeptm']
    all_errors_dict['predtmsdeep_benchmark_deeptm_S2_is_correct'] = percent_err_s['S2_is_correct_deeptm']
    all_metrics_dict['predtmsdeep_benchmark_deeptm_S3_is_correct'] = percent_true_s['S3_is_correct_deeptm']
    all_errors_dict['predtmsdeep_benchmark_deeptm_S3_is_correct'] = percent_err_s['S3_is_correct_deeptm']
    all_metrics_dict['predtmsdeep_benchmark_predtmsdeep_S0_is_correct'] = percent_true_s['S0_is_correct_predtmsdeep']
    all_errors_dict['predtmsdeep_benchmark_predtmsdeep_S0_is_correct'] = percent_err_s['S0_is_correct_predtmsdeep']
    all_metrics_dict['predtmsdeep_benchmark_predtmsdeep_S1_is_correct'] = percent_true_s['S1_is_correct_predtmsdeep']
    all_errors_dict['predtmsdeep_benchmark_predtmsdeep_S1_is_correct'] = percent_err_s['S1_is_correct_predtmsdeep']
    all_metrics_dict['predtmsdeep_benchmark_predtmsdeep_S2_is_correct'] = percent_true_s['S2_is_correct_predtmsdeep']
    all_errors_dict['predtmsdeep_benchmark_predtmsdeep_S2_is_correct'] = percent_err_s['S2_is_correct_predtmsdeep']
    all_metrics_dict['predtmsdeep_benchmark_predtmsdeep_S3_is_correct'] = percent_true_s['S3_is_correct_predtmsdeep']
    all_errors_dict['predtmsdeep_benchmark_predtmsdeep_S3_is_correct'] = percent_err_s['S3_is_correct_predtmsdeep']

    ax = fig.add_subplot(axs[:,10:17], sharey=ax)
    ax.set_title('PredTMSDeep benchmark')

    data = {
        'Metric': [r'$\alpha$'+f'\n(n={n_m})', r'$\alpha$'+f'\n(n={n_m})', r'$\alpha$ (tmonly)'+f'\n(n={n_m})', r'$\alpha$ (tmonly)'+f'\n(n={n_m})', r'$\beta$' + f'\n(n={n_b})', r'$\beta$' + f'\n(n={n_b})', r'$\beta$ (tmonly)' + f'\n(n={n_b})', r'$\beta$ (tmonly)' + f'\n(n={n_b})', r'SP$\pm$0' + f'\n(n={n_s})', r'SP$\pm$0' + f'\n(n={n_s})'],
        'Method': ['deeptm', 'predtmsdeep', 'deeptm', 'predtmsdeep', 'deeptm', 'predtmsdeep', 'deeptm', 'predtmsdeep', 'deeptm', 'predtmsdeep'],
        'Percent_True': [
            percent_true_m['whole_is_correct_deeptm'], percent_true_m['whole_is_correct_predtmsdeep'],
            percent_true_m['tm_is_correct_deeptm'], percent_true_m['tm_is_correct_predtmsdeep'],
            percent_true_b['whole_is_correct_deeptm'], percent_true_b['whole_is_correct_predtmsdeep'],
            percent_true_b['tm_is_correct_deeptm'], percent_true_b['tm_is_correct_predtmsdeep'],
            percent_true_s['S0_is_correct_deeptm'], percent_true_s['S0_is_correct_predtmsdeep']
        ],
        "Error": [percent_err_m['whole_is_correct_deeptm'], percent_err_m['whole_is_correct_predtmsdeep'], percent_err_m['tm_is_correct_deeptm'], percent_err_m['tm_is_correct_predtmsdeep'], percent_err_b['whole_is_correct_deeptm'], percent_err_b['whole_is_correct_predtmsdeep'], percent_err_b['tm_is_correct_deeptm'], percent_err_b['tm_is_correct_predtmsdeep'], percent_err_s['S0_is_correct_deeptm'], percent_err_s['S0_is_correct_predtmsdeep']]
    }
    df_plot = pd.DataFrame(data)
    sns.barplot(x='Metric', y='Percent_True',hue='Method', data=df_plot, palette=palette, ax=ax,  edgecolor='black', dodge=True, width=0.3*2)
    ax.set_ylabel('% correct')
    ax.set_xlabel('Feature')
    sns.despine(ax=ax)
    ax.legend().remove()
    ax.yaxis.set_visible(False)





    # Benchmarking against DeepTMHMM - use the overlapping data
    print('DeepTMHMM performance')
    df_overlap = df_benchmark.loc[~df_benchmark['pred_topology_deeptmhmm'].isna()]
    columns_to_check = ['whole_is_correct_deeptmhmm', 'whole_is_correct_deeptm', 'tm_is_correct_deeptmhmm', 'tm_is_correct_deeptm', 'nterm_is_correct_deeptmhmm', 'nterm_is_correct_deeptm']

    df_sub = df_overlap[df_overlap['label'].str.contains('M')]

    n_m = len(df_sub)
    percent_true_m = {col: df_sub[col].mean() * 100 for col in columns_to_check}
    percent_err_m = {col: np.sqrt((percent_true_m[col]/100) * (1 - percent_true_m[col]/100) / n_m) * 100 for col in columns_to_check}
    percent_true_df = pd.DataFrame(list(percent_true_m.items()), columns=[f'M (n={n_m})', 'Percent_True']).set_index(f'M (n={n_m})').round(2)
    print(percent_true_df)
    all_metrics_dict['deeptmhmm_benchmark_deeptm_M_whole_is_correct'] = percent_true_m['whole_is_correct_deeptm']
    all_errors_dict['deeptmhmm_benchmark_deeptm_M_whole_is_correct'] = percent_err_m['whole_is_correct_deeptm']
    all_metrics_dict['deeptmhmm_benchmark_deeptm_M_tm_is_correct'] = percent_true_m['tm_is_correct_deeptm']
    all_errors_dict['deeptmhmm_benchmark_deeptm_M_tm_is_correct'] = percent_err_m['tm_is_correct_deeptm']
    all_metrics_dict['deeptmhmm_benchmark_deeptm_M_nterm_is_correct'] = percent_true_m['nterm_is_correct_deeptm']
    all_errors_dict['deeptmhmm_benchmark_deeptm_M_nterm_is_correct'] = percent_err_m['nterm_is_correct_deeptm']
    all_metrics_dict['deeptmhmm_benchmark_deeptmhmm_M_whole_is_correct'] = percent_true_m['whole_is_correct_deeptmhmm']
    all_errors_dict['deeptmhmm_benchmark_deeptmhmm_M_whole_is_correct'] = percent_err_m['whole_is_correct_deeptmhmm']
    all_metrics_dict['deeptmhmm_benchmark_deeptmhmm_M_tm_is_correct'] = percent_true_m['tm_is_correct_deeptmhmm']
    all_errors_dict['deeptmhmm_benchmark_deeptmhmm_M_tm_is_correct'] = percent_err_m['tm_is_correct_deeptmhmm']
    all_metrics_dict['deeptmhmm_benchmark_deeptmhmm_M_nterm_is_correct'] = percent_true_m['nterm_is_correct_deeptmhmm']
    all_errors_dict['deeptmhmm_benchmark_deeptmhmm_M_nterm_is_correct'] = percent_err_m['nterm_is_correct_deeptmhmm']

    df_sub = df_overlap[df_overlap['label'].str.contains('B')]

    n_b = len(df_sub)
    percent_true_b = {col: df_sub[col].mean() * 100 for col in columns_to_check}
    percent_err_b = {col: np.sqrt((percent_true_b[col]/100) * (1 - percent_true_b[col]/100) / n_b) * 100 for col in columns_to_check}
    percent_true_df = pd.DataFrame(list(percent_true_b.items()), columns=[f'B (n={n_b})', 'Percent_True']).set_index(f'B (n={n_b})').round(2)
    print(percent_true_df)
    all_metrics_dict['deeptmhmm_benchmark_deeptm_B_whole_is_correct'] = percent_true_b['whole_is_correct_deeptm']
    all_errors_dict['deeptmhmm_benchmark_deeptm_B_whole_is_correct'] = percent_err_b['whole_is_correct_deeptm']
    all_metrics_dict['deeptmhmm_benchmark_deeptm_B_tm_is_correct'] = percent_true_b['tm_is_correct_deeptm']
    all_errors_dict['deeptmhmm_benchmark_deeptm_B_tm_is_correct'] = percent_err_b['tm_is_correct_deeptm']
    all_metrics_dict['deeptmhmm_benchmark_deeptm_B_nterm_is_correct'] = percent_true_b['nterm_is_correct_deeptm']
    all_errors_dict['deeptmhmm_benchmark_deeptm_B_nterm_is_correct'] = percent_err_b['nterm_is_correct_deeptm']
    all_metrics_dict['deeptmhmm_benchmark_deeptmhmm_B_whole_is_correct'] = percent_true_b['whole_is_correct_deeptmhmm']
    all_errors_dict['deeptmhmm_benchmark_deeptmhmm_B_whole_is_correct'] = percent_err_b['whole_is_correct_deeptmhmm']
    all_metrics_dict['deeptmhmm_benchmark_deeptmhmm_B_tm_is_correct'] = percent_true_b['tm_is_correct_deeptmhmm']
    all_errors_dict['deeptmhmm_benchmark_deeptmhmm_B_tm_is_correct'] = percent_err_b['tm_is_correct_deeptmhmm']
    all_metrics_dict['deeptmhmm_benchmark_deeptmhmm_B_nterm_is_correct'] = percent_true_b['nterm_is_correct_deeptmhmm']
    all_errors_dict['deeptmhmm_benchmark_deeptmhmm_B_nterm_is_correct'] = percent_err_b['nterm_is_correct_deeptmhmm']

    columns_to_check = ['S0_is_correct_deeptmhmm', 'S0_is_correct_deeptm', 'S1_is_correct_deeptmhmm', 'S1_is_correct_deeptm', 'S2_is_correct_deeptmhmm', 'S2_is_correct_deeptm', 'S3_is_correct_deeptmhmm', 'S3_is_correct_deeptm']
    df_sub = df_overlap[df_overlap['label'].str.contains('S')]
    n_s = len(df_sub)
    percent_true_s = {col: df_sub[col].mean() * 100 for col in columns_to_check}
    percent_err_s = {col: np.sqrt((percent_true_s[col]/100) * (1 - percent_true_s[col]/100) / n_s) * 100 for col in columns_to_check}
    percent_true_df = pd.DataFrame(list(percent_true_s.items()), columns=[f'S (n={n_s})', 'Percent_True']).set_index(f'S (n={n_s})').round(2)
    print(percent_true_df)
    all_metrics_dict['deeptmhmm_benchmark_deeptm_S0_is_correct'] = percent_true_s['S0_is_correct_deeptm']
    all_errors_dict['deeptmhmm_benchmark_deeptm_S0_is_correct'] = percent_err_s['S0_is_correct_deeptm']
    all_metrics_dict['deeptmhmm_benchmark_deeptm_S1_is_correct'] = percent_true_s['S1_is_correct_deeptm']
    all_errors_dict['deeptmhmm_benchmark_deeptm_S1_is_correct'] = percent_err_s['S1_is_correct_deeptm']
    all_metrics_dict['deeptmhmm_benchmark_deeptm_S2_is_correct'] = percent_true_s['S2_is_correct_deeptm']
    all_errors_dict['deeptmhmm_benchmark_deeptm_S2_is_correct'] = percent_err_s['S2_is_correct_deeptm']
    all_metrics_dict['deeptmhmm_benchmark_deeptm_S3_is_correct'] = percent_true_s['S3_is_correct_deeptm']
    all_errors_dict['deeptmhmm_benchmark_deeptm_S3_is_correct'] = percent_err_s['S3_is_correct_deeptm']
    all_metrics_dict['deeptmhmm_benchmark_deeptmhmm_S0_is_correct'] = percent_true_s['S0_is_correct_deeptmhmm']
    all_errors_dict['deeptmhmm_benchmark_deeptmhmm_S0_is_correct'] = percent_err_s['S0_is_correct_deeptmhmm']
    all_metrics_dict['deeptmhmm_benchmark_deeptmhmm_S1_is_correct'] = percent_true_s['S1_is_correct_deeptmhmm']
    all_errors_dict['deeptmhmm_benchmark_deeptmhmm_S1_is_correct'] = percent_err_s['S1_is_correct_deeptmhmm']
    all_metrics_dict['deeptmhmm_benchmark_deeptmhmm_S2_is_correct'] = percent_true_s['S2_is_correct_deeptmhmm']
    all_errors_dict['deeptmhmm_benchmark_deeptmhmm_S2_is_correct'] = percent_err_s['S2_is_correct_deeptmhmm']
    all_metrics_dict['deeptmhmm_benchmark_deeptmhmm_S3_is_correct'] = percent_true_s['S3_is_correct_deeptmhmm']
    all_errors_dict['deeptmhmm_benchmark_deeptmhmm_S3_is_correct'] = percent_err_s['S3_is_correct_deeptmhmm']

    ax = fig.add_subplot(axs[:,17:22], sharey=ax)
    ax.set_title('DeepTMHMM benchmark')
    data = {
        'Metric': [r'$\alpha$'+f'\n(n={n_m})', r'$\alpha$'+f'\n(n={n_m})', r'$\beta$' + f'\n(n={n_b})', r'$\beta$' + f'\n(n={n_b})', r'SP$\pm$0' + f'\n(n={n_s})', r'SP$\pm$0' + f'\n(n={n_s})'],
        'Method': ['deeptm', 'deeptmhmm', 'deeptm', 'deeptmhmm', 'deeptm', 'deeptmhmm'],
        'Percent_True': [
            percent_true_m['whole_is_correct_deeptm'], percent_true_m['whole_is_correct_deeptmhmm'],
            percent_true_b['whole_is_correct_deeptm'], percent_true_b['whole_is_correct_deeptmhmm'],
            percent_true_s['S0_is_correct_deeptm'], percent_true_s['S0_is_correct_deeptmhmm']
        ],
        "Error": [
            percent_err_m['whole_is_correct_deeptm'], percent_err_m['whole_is_correct_deeptmhmm'],
            percent_err_b['whole_is_correct_deeptm'], percent_err_b['whole_is_correct_deeptmhmm'],
            percent_err_s['S0_is_correct_deeptm'], percent_err_s['S0_is_correct_deeptmhmm']
        ]
    }
    df_plot = pd.DataFrame(data)
    sns.barplot(x='Metric', y='Percent_True',hue='Method', data=df_plot, palette=palette, ax=ax, edgecolor='black', dodge=True, width=0.3*2)
    ax.set_ylabel('% correct')
    ax.set_xlabel('Feature')
    sns.despine(ax=ax)
    ax.yaxis.set_visible(False)
    ax.legend().remove()


    # Benchmarking against SignalP - use the overlapping data
    print('SignalP performance')
    df_overlap = df_benchmark.loc[~df_benchmark['pred_topology_signalp'].isna()]


    columns_to_check = ['S0_is_correct_signalp', 'S0_is_correct_deeptm', 'S1_is_correct_signalp', 'S1_is_correct_deeptm', 'S2_is_correct_signalp', 'S2_is_correct_deeptm', 'S3_is_correct_signalp', 'S3_is_correct_deeptm']
    df_sub = df_overlap[df_overlap['label'].str.contains('S')]
    n_s = len(df_sub)
    percent_true_s = {col: df_sub[col].mean() * 100 for col in columns_to_check}
    percent_err_s = {col: np.sqrt((percent_true_s[col]/100) * (1 - percent_true_s[col]/100) / n_s) * 100 for col in columns_to_check}
    percent_true_df = pd.DataFrame(list(percent_true_s.items()), columns=[f'S (n={n_s})', 'Percent_True']).set_index(f'S (n={n_s})').round(2)
    print(percent_true_df)
    all_metrics_dict['signalp_benchmark_deeptm_S0_is_correct'] = percent_true_s['S0_is_correct_deeptm']
    all_errors_dict['signalp_benchmark_deeptm_S0_is_correct'] = percent_err_s['S0_is_correct_deeptm']
    all_metrics_dict['signalp_benchmark_deeptm_S1_is_correct'] = percent_true_s['S1_is_correct_deeptm']
    all_errors_dict['signalp_benchmark_deeptm_S1_is_correct'] = percent_err_s['S1_is_correct_deeptm']
    all_metrics_dict['signalp_benchmark_deeptm_S2_is_correct'] = percent_true_s['S2_is_correct_deeptm']
    all_errors_dict['signalp_benchmark_deeptm_S2_is_correct'] = percent_err_s['S2_is_correct_deeptm']
    all_metrics_dict['signalp_benchmark_deeptm_S3_is_correct'] = percent_true_s['S3_is_correct_deeptm']
    all_errors_dict['signalp_benchmark_deeptm_S3_is_correct'] = percent_err_s['S3_is_correct_deeptm']
    all_metrics_dict['signalp_benchmark_signalp_S0_is_correct'] = percent_true_s['S0_is_correct_signalp']
    all_errors_dict['signalp_benchmark_signalp_S0_is_correct'] = percent_err_s['S0_is_correct_signalp']
    all_metrics_dict['signalp_benchmark_signalp_S1_is_correct'] = percent_true_s['S1_is_correct_signalp']
    all_errors_dict['signalp_benchmark_signalp_S1_is_correct'] = percent_err_s['S1_is_correct_signalp']
    all_metrics_dict['signalp_benchmark_signalp_S2_is_correct'] = percent_true_s['S2_is_correct_signalp']
    all_errors_dict['signalp_benchmark_signalp_S2_is_correct'] = percent_err_s['S2_is_correct_signalp']
    all_metrics_dict['signalp_benchmark_signalp_S3_is_correct'] = percent_true_s['S3_is_correct_signalp']
    all_errors_dict['signalp_benchmark_signalp_S3_is_correct'] = percent_err_s['S3_is_correct_signalp']

    # TODO ACTIVATE THIS AGAIN IN CASE WE WANT IT
    # ax = fig.add_subplot(axs[:,17:22], sharey=ax)
    # ax.set_title('SignalP benchmark')
    # data = {
    #     'Metric': [r'SP$\pm$0' + f'\n(n={n_s})', r'SP$\pm$0' + f'\n(n={n_s})'],
    #     'Method': [ 'deeptm', 'signalp'],
    #     'Percent_True': [
    #         percent_true_s['S0_is_correct_deeptm'], percent_true_s['S0_is_correct_signalp']
    #     ]
    # }
    # df_plot = pd.DataFrame(data)
    # sns.barplot(x='Metric', y='Percent_True',hue='Method', data=df_plot, palette=palette, ax=ax, edgecolor='black', dodge=True, width=0.3*2)
    # ax.set_ylabel('% correct')
    # ax.set_xlabel('Feature')
    # sns.despine(ax=ax)
    # ax.yaxis.set_visible(False)
    # ax.legend().remove()



    fig.savefig(f'{out_dir}/topology.png')

    df_benchmark['num_segments'] = None
    for idx, row in df_benchmark.iterrows():
        df_benchmark.at[idx, 'num_segments'] = count_segments(row['label'], ['M', 'B'])

    df_benchmark.to_csv(f'{out_dir}/evaluated_predictions.csv')

    # all_metrics_df = pd.DataFrame(list(all_metrics_dict.items()), columns=['Metric', 'Value'])
    all_metrics_df = pd.DataFrame.from_dict([all_metrics_dict, all_errors_dict]).T.reset_index()
    all_metrics_df.columns = ['Metric', 'Value', 'Error']
    all_metrics_df.to_csv(f'{out_dir}/all_metrics.csv')
    #
    # confusion matrix
    #


    # TODO generalize to rectangular matrices, e.g. more true types than predicted types
    def plot_confusion_matrix(confusion_matrix, ax):
        confusion = confusion_matrix.values
        categories = confusion_matrix.index.tolist()
        confusion_norm = confusion / confusion.sum(axis=1)[:, None]


        group_counts = ["{0:0.0f}".format(value) for value in confusion.flatten()]
        group_percentages = [
            "{0:.1%}".format(value) for value in confusion_norm.flatten()
        ]

        labels = [f"{v1}\n{v2}" for v1, v2 in zip(group_counts, group_percentages)]
        labels = np.asarray(labels).reshape(len(categories), len(categories))

        b = sns.heatmap(
            confusion_norm,
            cmap="Blues",
            annot=labels,
            xticklabels=categories,
            yticklabels=categories,
            fmt="",
            cbar=False,
            annot_kws={"size": 12},
            linewidths=1,
            linecolor='black',
            ax=ax,
            clip_on=False,
        )

        ax.set_ylabel("True label", size=12)
        ax.set_xlabel("Predicted label", size=12)

        ax.set_yticklabels(
            ax.get_yticklabels(), rotation=0, horizontalalignment="right", fontsize=12
        )

        ax.set_xticklabels(
            ax.get_xticklabels(), rotation=0, horizontalalignment="right", fontsize=12
        )



    df_benchmark['true_type'] = df_benchmark['label'].apply(lambda x: get_sequence_type_from_labels(x))
    df_benchmark['pred_type_deeptm'] = df_benchmark['pred_topology_deeptm'].apply(lambda x: get_sequence_type_from_labels(x))


    # plot a confusion matrix
    confusion_matrix = pd.crosstab(df_benchmark['true_type'], df_benchmark['pred_type_deeptm'], rownames=['True'], colnames=['Predicted'])
    fig, ax = plt.subplots(1,1, figsize=(5,4))
    plot_confusion_matrix(confusion_matrix, ax=ax)
    fig.show()
    fig.tight_layout()
    plt.savefig(f'{out_dir}/confusion_matrix_deeptm_all.png', dpi=300)

    fig, ax = plt.subplots(1,2, figsize=(10,4))

    df_overlap = df_benchmark.loc[~df_benchmark['pred_topology_predtmsdeep'].isna()]
    df_overlap['pred_type_predtmsdeep'] = df_overlap['pred_topology_predtmsdeep'].apply(lambda x: get_sequence_type_from_labels(x, ignore_tp=True))
    df_overlap['pred_type_deeptm'] = df_overlap['pred_topology_deeptm'].apply(lambda x: get_sequence_type_from_labels(x, ignore_tp=True))
    df_overlap['true_type'] = df_overlap['label'].apply(lambda x: get_sequence_type_from_labels(x, ignore_tp=True))
    confusion_matrix = pd.crosstab(df_overlap['true_type'], df_overlap['pred_type_predtmsdeep'], rownames=['True'], colnames=['Predicted'])
    plot_confusion_matrix(confusion_matrix, ax=ax[0])
    ax[0].set_title('PredTMSDeep')
    confusion_matrix = pd.crosstab(df_overlap['true_type'], df_overlap['pred_type_deeptm'], rownames=['True'], colnames=['Predicted'])
    plot_confusion_matrix(confusion_matrix, ax=ax[1])
    ax[1].set_title('DeepTM')
    fig.tight_layout()
    fig.show()
    plt.savefig(f'{out_dir}/confusion_matrix_predtmsdeep_benchmark.png', dpi=300)

    fig, ax = plt.subplots(1,2, figsize=(10,4))

    df_overlap = df_benchmark.loc[~df_benchmark['pred_topology_deeptmhmm'].isna()]
    df_overlap['pred_type_deeptmhmm'] = df_overlap['pred_topology_deeptmhmm'].apply(lambda x: get_sequence_type_from_labels(x, ignore_tp=True))
    df_overlap['pred_type_deeptm'] = df_overlap['pred_topology_deeptm'].apply(lambda x: get_sequence_type_from_labels(x, ignore_tp=True))
    df_overlap['true_type'] = df_overlap['label'].apply(lambda x: get_sequence_type_from_labels(x, ignore_tp=True))
    confusion_matrix = pd.crosstab(df_overlap['true_type'], df_overlap['pred_type_deeptmhmm'], rownames=['True'], colnames=['Predicted'])
    plot_confusion_matrix(confusion_matrix, ax=ax[0])
    ax[0].set_title('DeepTMHMM')
    confusion_matrix = pd.crosstab(df_overlap['true_type'], df_overlap['pred_type_deeptm'], rownames=['True'], colnames=['Predicted'])
    plot_confusion_matrix(confusion_matrix, ax=ax[1])
    ax[1].set_title('DeepTM')
    fig.tight_layout()
    fig.show()
    plt.savefig(f'{out_dir}/confusion_matrix_deeptmhmm_benchmark.png', dpi=300)


    # # for manual inspections
    # df_overlap = df_benchmark.loc[~df_benchmark['pred_topology_predtmsdeep'].isna()]
    # df_overlap['pred_type_predtmsdeep'] = df_overlap['pred_topology_predtmsdeep'].apply(lambda x: get_sequence_type_from_labels(x, ignore_tp=True))
    # df_overlap['pred_type_deeptm'] = df_overlap['pred_topology_deeptm'].apply(lambda x: get_sequence_type_from_labels(x, ignore_tp=True))
    # df_analyze = df_overlap.loc[(df_overlap['true_type']=='M') & (df_overlap['pred_type_deeptm']!='M')]
    # df_analyze = df_overlap.loc[(df_overlap['true_type']=='S') & (df_overlap['pred_type_deeptm']!='S')]

    # df_analyze[['identifier', 'true_type', 'pred_type_deeptm', 'pred_type_predtmsdeep']]


    #### Alternative type accuracy code - uses "full types" rather than the "have-this-feature" multitypes used elsewhere ######

    # 1. infer true types. R/F will be ignored for typing, as they are just additional features for M.
    # I, M, S+M, U+M, T+M, S+B, U+B, T+B, B, S, S+U, T, T+U
    # 2. infer predicted types.
    # I, M S+M, T+M, S+B, T+B, B, S, T
    def _get_true_sequence_type_from_label(labels, ignore_tp=False) -> int:
        """
        This is for plotting confusion matrices. Assumes M/B mixing is impossible.
        """
        if isinstance(labels, list):
            labels = np.array(labels)
        elif isinstance(labels, str):
            labels = np.array([x for x in labels])

        if "M" in labels:
            if labels[0] in ["U", "."]:
                return "U+M"
            elif labels[0] == 'S':
                return "S+M"
            elif labels[0] == ">" and not ignore_tp:
                return "T+M"
            else:
                return "M"
        elif "B" in labels:
            if labels[0] in ["U", "."]:
                return "U+B"
            elif labels[0] == 'S':
                return "S+B"
            elif labels[0] == ">" and not ignore_tp:
                return "T+B"
            else:
                return "B"
        elif labels[0] == "S":
            if "U" in labels:
                return "S+U"
            else:
                return "S"
        elif labels[0] == '>' and not ignore_tp:
            return "T"
        else:
            return "I"
        

    def _get_pred_sequence_type_from_label(labels, ignore_tp=False) -> int:
        """
        This is for plotting confusion matrices. Assumes M/B mixing is impossible.
        """
        if isinstance(labels, list):
            labels = np.array(labels)
        elif isinstance(labels, str):
            labels = np.array([x for x in labels])

        if "M" in labels:
            if labels[0] == 'S':
                return "S+M"
            elif labels[0] == ">" and not ignore_tp:
                return "T+M"
            else:
                return "M"
        elif "B" in labels:
            if labels[0] == 'S':
                return "S+B"
            elif labels[0] == ">" and not ignore_tp:
                return "T+B"
            else:
                return "B"
        elif labels[0] == "S":
            return "S"
        elif labels[0] == '>' and not ignore_tp:
            return "T"
        else:
            return "I"
        

    df_benchmark['true_type'] = df_benchmark['label'].apply(_get_true_sequence_type_from_label)
    df_benchmark['pred_type_deeptm'] = df_benchmark['pred_topology_deeptm'].apply(_get_pred_sequence_type_from_label)
    confusion_matrix = pd.crosstab(df_benchmark['true_type'], df_benchmark['pred_type_deeptm'], rownames=['True'], colnames=['Predicted'])


    def plot_confusion_matrix(confusion_matrix, ax, true_categories=None, pred_categories=None):
        confusion = confusion_matrix.values
        
        # Get categories from the matrix if not explicitly provided
        if true_categories is None:
            true_categories = confusion_matrix.index.tolist()
        if pred_categories is None:
            pred_categories = confusion_matrix.columns.tolist()
        
        # Normalize by row (true labels)
        row_sums = confusion.sum(axis=1)[:, None]
        # Avoid division by zero for rows that sum to zero
        row_sums = np.where(row_sums == 0, 1, row_sums)
        confusion_norm = confusion / row_sums

        # Format labels
        group_counts = ["{0:0.0f}".format(value) for value in confusion.flatten()]
        group_percentages = [
            "{0:.1%}".format(value) for value in confusion_norm.flatten()
        ]

        labels = [f"{v1}\n{v2}" for v1, v2 in zip(group_counts, group_percentages)]
        labels = np.asarray(labels).reshape(len(true_categories), len(pred_categories))

        # Create heatmap
        b = sns.heatmap(
            confusion_norm,
            cmap="Blues",
            annot=labels,
            xticklabels=pred_categories,
            yticklabels=true_categories,
            fmt="",
            cbar=False,
            annot_kws={"size": 12},
            linewidths=1,
            linecolor='black',
            ax=ax,
            clip_on=False,
        )

        ax.set_ylabel("True label", size=12)
        ax.set_xlabel("Predicted label", size=12)

        ax.set_yticklabels(
            ax.get_yticklabels(), rotation=0, horizontalalignment="right", fontsize=12
        )

        ax.set_xticklabels(
            ax.get_xticklabels(), rotation=0, horizontalalignment="right", fontsize=12
        )
        
        return ax


    fig, ax = plt.subplots(1,1, figsize=(6,5))
    plot_confusion_matrix(confusion_matrix, ax=ax)
    fig.show()
    fig.tight_layout()
    plt.savefig(f'{out_dir}/confusion_matrix_deeptm_all_detailed.png', dpi=300)

    return all_metrics_dict


if __name__ == '__main__':
    metrics = benchmark(DEEPTM_PREDS, 'figures_predtmsdeep')
