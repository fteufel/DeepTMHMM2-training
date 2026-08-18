"""
Computes performance of additional prediction methods vs. DeepTMHMM 2 CV preds.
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
from glob import glob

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
    
    # TMbed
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

APPLY_DEEPTM_POSTPROCESSING = True # custom "blind" post-processing rules to improve predictions.


DEEPTM_FOLD_TABLE = 'data/split_reduced/all_split.csv'
DEEPTM_ALPHA = 'data/split_reduced/fasta/alpha.3line.fasta'
DEEPTM_BETA = 'data/split_reduced/fasta/beta.3line.fasta'
DEEPTM_SP = 'data/split_reduced/fasta/sp.3line.fasta'
DEEPTM_TP = 'data/split_reduced/fasta/tp.3line.fasta'
DEEPTM_SOLUBLE = 'data/split_reduced/fasta/soluble.3line.fasta'

LEGACY_PREDS_DIR = 'data/benchmark_methods/supplementary'

# Exclusions because of some benchmark method failing
failures = [
    # 'O43307',
    # 'F4JL28',
    # 'Q8NA29-2',
]

SIDE_LABEL_MAPPING = {
  'A': 'a',
  'a': 'b',
  'C': 'a',
  'c': 'b',
  'D': 'b', #Periplasm
  'd': 'a', #Extracellular
  'E': 'a',
  'e': 'b',
  'G': 'a', # Mito - matrix
  'g': 'b', # Mito - intermembrane space
  'H': 'a',
  'h': 'b',
  'J': 'a',
  'j': 'b',
  'K': 'a',
  'k': 'b',
  'L': 'a',
  'l': 'b',
  'N': 'a', # Nucleus matrix
  'n': 'b', # Nucleus intermembrane space
  'P': 'a',
  'p': 'b',
  'Q': 'a',
  'q': 'b',
  'T': 'a',
  't': 'b',
  'V': 'a',
  'v': 'b',
  'W': 'a', # Chloroplast - stroma
  'w': 'b', # Chloroplast - intermembrane space
  'X': 'b', # Chloroplast - cytoplasmic side
  'x': 'a', # Chloroplast - intermembrane space
  'Y': 'b', # Mito - cytoplasmic side
  'y': 'a', # Mito - intermembrane space
  'Z': 'a',
  'z': 'b',
  '1': 'a',
  '2': 'b',
  '3': 'a',
  '4': 'b',
  '5': 'a', # Nucleus - cytoplasmic side
  '6': 'b', # Nucleus - intermembrane space
  '7': 'a',
  '8': 'b',
  ';': 'a',
  '?': 'b',
}

def parse_twoline_fasta(filename):
    with open(filename, 'r') as f:
        lines = f.read().splitlines()
    identifiers = [l[1:] for l in lines[::2]]
    sequences = lines[1::2]
    return identifiers, sequences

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
    df_benchmark['AC'] = df_benchmark['AC'].astype(str)

    #
    # 3. load the legacy predictions and add them to the dataframe
    #
    legacy_pred_files = glob(os.path.join(LEGACY_PREDS_DIR, '*.topologies'))
    for legacy_file in legacy_pred_files:
        model_name = os.path.basename(legacy_file).split('.')[0]
        pred_col_name = f'pred_topology_{model_name}'
        
        headers, preds = parse_twoline_fasta(legacy_file)
        
        df_legacy = pd.DataFrame({'header': headers, pred_col_name: preds})
        df_legacy['AC'] = df_legacy['header'].astype(str)

        df_benchmark = df_benchmark.merge(df_legacy[['AC', pred_col_name]], on='AC', how='left')


    #
    # 6. now we have a dataframe with all the data we need.
    #    apply standardization of the i/o a/b side labeling
    #
    
    # deeptmhmm - conditional replacement depending on type. M->I=a, B->O=a
    def remap_legacy(topology):
        if not type(topology) == str:
            return topology
        
        # beta-barrel proteins use I/O where inside(periplasm)=b, outside=a
        # alpha-helical proteins use I/O where inside(cytoplasm)=a, outside=b
        if 'B' in topology:
             return topology.replace('O', 'a').replace('I', 'b').replace('P', 'b').replace('o', 'a').replace('i', 'b')
        else:
            return topology.replace('o', 'b').replace('i', 'a').replace('O', 'b').replace('I', 'a')

    for legacy_file in legacy_pred_files:
        model_name = os.path.basename(legacy_file).split('.')[0]
        pred_col_name = f'pred_topology_{model_name}'
        df_benchmark[pred_col_name] = df_benchmark[pred_col_name].apply(remap_legacy)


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
    for legacy_file in legacy_pred_files:
        model_name = os.path.basename(legacy_file).split('.')[0]
        pred_col_name = f'pred_topology_{model_name}'
        for idx, row in df_benchmark.iterrows():
            if not pd.isna(row[pred_col_name]) and len(row['label']) != len(row[pred_col_name]):
                print(f'Setting {row["AC"]} of {model_name} to None')
                df_benchmark.loc[idx, pred_col_name] = None


    #
    # 8. Iterate the dataframe, and compute all the correctness criteria we need.
    #
    models = ['deeptm'] + [os.path.basename(f).split('.')[0] for f in legacy_pred_files]
    
    new_cols = []
    for model_name in models:
        new_cols.extend([
            f'S_type_is_correct_{model_name}',
            f'G_type_is_correct_{model_name}',
            f'M_type_is_correct_{model_name}',
            f'B_type_is_correct_{model_name}',
            f'R_type_is_correct_{model_name}',
            f'F_type_is_correct_{model_name}',
            f'nterm_is_correct_{model_name}',
            f'tm_is_correct_{model_name}',
            f'S0_is_correct_{model_name}',
            f'S1_is_correct_{model_name}',
            f'S2_is_correct_{model_name}',
            f'S3_is_correct_{model_name}',
            f'whole_is_correct_{model_name}',
            f'tm_nterm_is_correct_{model_name}',
            f'R_is_correct_{model_name}',
            f'F_is_correct_{model_name}',
        ])
    
    new_cols_df = pd.DataFrame(columns=new_cols, index=df_benchmark.index).astype('object')
    df_benchmark = pd.concat([df_benchmark, new_cols_df], axis=1)

    for model_name in models:
        pred_col = f'pred_topology_{model_name}' if model_name != 'deeptm' else 'pred_topology_deeptm'
        
        for idx, row in df_benchmark.iterrows():
            pred_topology = row[pred_col]
            if pd.isna(pred_topology):
                pred_topology = 'a' * len(row['label'])

            # 1. Analyze signal peptides and their cleavage sites.
            if 'S' in row['label']:
                true_cleavage_site = row['label'].rfind('S')
                true_last_u = get_determined_start(row['label'])

                if true_cleavage_site == 0 and 'S' in pred_topology:
                    pred_cleavage_site = pred_topology.rfind('S')
                    df_benchmark.loc[idx, f'S_type_is_correct_{model_name}'] = True
                    df_benchmark.loc[idx, f'S0_is_correct_{model_name}'] = pred_cleavage_site < true_last_u
                    df_benchmark.loc[idx, f'S1_is_correct_{model_name}'] = pred_cleavage_site < true_last_u + 1
                    df_benchmark.loc[idx, f'S2_is_correct_{model_name}'] = pred_cleavage_site < true_last_u + 2
                    df_benchmark.loc[idx, f'S3_is_correct_{model_name}'] = pred_cleavage_site < true_last_u + 3

                elif 'S' in pred_topology:
                    pred_cleavage_site = pred_topology.rfind('S')
                    df_benchmark.loc[idx, f'S_type_is_correct_{model_name}'] = True
                    df_benchmark.loc[idx, f'S0_is_correct_{model_name}'] = abs(true_cleavage_site - pred_cleavage_site) <= 0
                    df_benchmark.loc[idx, f'S1_is_correct_{model_name}'] = abs(true_cleavage_site - pred_cleavage_site) <= 1
                    df_benchmark.loc[idx, f'S2_is_correct_{model_name}'] = abs(true_cleavage_site - pred_cleavage_site) <= 2
                    df_benchmark.loc[idx, f'S3_is_correct_{model_name}'] = abs(true_cleavage_site - pred_cleavage_site) <= 3
                else:
                    # missed SP.
                    df_benchmark.loc[idx, f'S_type_is_correct_{model_name}'] = False
                    df_benchmark.loc[idx, f'S0_is_correct_{model_name}'] = False
                    df_benchmark.loc[idx, f'S1_is_correct_{model_name}'] = False
                    df_benchmark.loc[idx, f'S2_is_correct_{model_name}'] = False
                    df_benchmark.loc[idx, f'S3_is_correct_{model_name}'] = False
            elif not 'S' in row['label'] and not (row['label'].startswith('U') or row['label'].startswith('.')):
                df_benchmark.loc[idx, f'S_type_is_correct_{model_name}'] = False if 'S' in pred_topology else True
            else:
                # unknown or startswith undetermined
                df_benchmark.loc[idx, f'S_type_is_correct_{model_name}'] = True
                true_last_u = get_determined_start(row['label'])
                if 'S' in pred_topology:
                    pred_cleavage_site = pred_topology.rfind('S')
                    df_benchmark.loc[idx, f'S0_is_correct_{model_name}'] = pred_cleavage_site < true_last_u
                    df_benchmark.loc[idx, f'S1_is_correct_{model_name}'] = pred_cleavage_site < true_last_u + 1
                    df_benchmark.loc[idx, f'S2_is_correct_{model_name}'] = pred_cleavage_site < true_last_u + 2
                    df_benchmark.loc[idx, f'S3_is_correct_{model_name}'] = pred_cleavage_site < true_last_u + 3
            
            true_topology_tmonly = row['label'].replace('S', 'a').replace('>', 'a').replace('F', 'a').replace('R', 'a')
            pred_topology_tmonly = pred_topology.replace('S', 'a').replace('>', 'a').replace('F', 'a').replace('R', 'a')
            
            topo_correct, nterm_correct = have_equal_topology_with_unknowns(
                true_topology_tmonly, 
                pred_topology_tmonly, 
                unknown_tokens=['U', 'u', '.'],
                minimum_segment_overlaps={'M': 5, 'B': 3, 'R': 5, 'F': 5, 'S':0, '>': 0},
                )
            df_benchmark.loc[idx, f'nterm_is_correct_{model_name}'] = nterm_correct
            df_benchmark.loc[idx, f'tm_is_correct_{model_name}'] = topo_correct

            if 'M' in row['label'] and not "B" in row['label']:
                df_benchmark.loc[idx, f'M_type_is_correct_{model_name}'] = True if 'M' in pred_topology else False
                df_benchmark.loc[idx, f'B_type_is_correct_{model_name}'] = True if 'B' not in pred_topology else False
            elif 'B' in row['label'] and not "M" in row['label']:
                df_benchmark.loc[idx, f'B_type_is_correct_{model_name}'] = True if 'B' in pred_topology else False
                df_benchmark.loc[idx, f'M_type_is_correct_{model_name}'] = True if 'M' not in pred_topology else False
            elif 'U' in row['label'] and ("S" in row['label'] or ">" in row['label']):
                df_benchmark.loc[idx, f'M_type_is_correct_{model_name}'] = True if topo_correct else False
                df_benchmark.loc[idx, f'B_type_is_correct_{model_name}'] = True if topo_correct else False
            else:
                df_benchmark.loc[idx, f'M_type_is_correct_{model_name}'] = True if 'M' not in pred_topology else False
                df_benchmark.loc[idx, f'B_type_is_correct_{model_name}'] = True if 'B' not in pred_topology else False

            # 4. Analyze R (reentrant) segments
            # 5. Analyze F (interfacial) segments
            # Rules: type also counts as correct if we produce an R/F in a U segment
            #        even if there are no labeled R/F in the true topology.
            true_topology_reentrantonly = row['label'].replace('S', 'a').replace('>', 'a').replace('F', 'a').replace('M', 'a').replace('B', 'a')
            pred_topology_reentrantonly = pred_topology.replace('S', 'a').replace('>', 'a').replace('F', 'a').replace('M', 'a').replace('B', 'a')
            true_topology_interfacialonly = row['label'].replace('S', 'a').replace('>', 'a').replace('R', 'a').replace('M', 'a').replace('B', 'a')
            pred_topology_interfacialonly = pred_topology.replace('S', 'a').replace('>', 'a').replace('R', 'a').replace('M', 'a').replace('B', 'a')

            topo_correct_r, _ = have_equal_topology_with_unknowns(
                true_topology_reentrantonly,
                pred_topology_reentrantonly,
                unknown_tokens=['U', 'u', '.'],
                minimum_segment_overlaps={'M': 5, 'B': 3, 'R': 5, 'F': 5, 'S': 0, '>': 0},
            )
            df_benchmark.loc[idx, f'R_is_correct_{model_name}'] = topo_correct_r

            if 'R' in row['label']:
                df_benchmark.loc[idx, f'R_type_is_correct_{model_name}'] = True if 'R' in pred_topology else False
            else:
                # allow "false positive" Rs that land in a U segment
                df_benchmark.loc[idx, f'R_type_is_correct_{model_name}'] = topo_correct_r if 'R' in pred_topology else True

            topo_correct_f, _ = have_equal_topology_with_unknowns(
                true_topology_interfacialonly,
                pred_topology_interfacialonly,
                unknown_tokens=['U', 'u', '.'],
                minimum_segment_overlaps={'M': 5, 'B': 3, 'R': 5, 'F': 5, 'S': 0, '>': 0},
            )
            df_benchmark.loc[idx, f'F_is_correct_{model_name}'] = topo_correct_f

            if 'F' in row['label']:
                df_benchmark.loc[idx, f'F_type_is_correct_{model_name}'] = True if 'F' in pred_topology else False
            else:
                # allow "false positive" Fs that land in a U segment
                df_benchmark.loc[idx, f'F_type_is_correct_{model_name}'] = topo_correct_f if 'F' in pred_topology else True

        df_benchmark[f'whole_is_correct_{model_name}'] = df_benchmark[f'tm_is_correct_{model_name}'] & df_benchmark[f'nterm_is_correct_{model_name}'] & df_benchmark[f'S3_is_correct_{model_name}'].fillna(True)
        df_benchmark[f'tm_nterm_is_correct_{model_name}'] = df_benchmark[f'tm_is_correct_{model_name}'] & df_benchmark[f'nterm_is_correct_{model_name}']


    df_benchmark = df_benchmark.copy()
    df_benchmark.to_csv(f'{out_dir}/evaluated_predictions_legacy.csv')

    df_benchmark = df_benchmark.loc[~df_benchmark['AC'].isin(failures)].copy()
    
    # Create wide-format metrics dataframe
    all_metrics = {}
    metric_names = ['accuracy_M', 'accuracy_B', 'accuracy_S', 'f1_M', 'f1_B', 'f1_S', 'f1_R', 'f1_F', 'M_whole_is_correct', 'M_tm_nterm_is_correct', 'M_tm_is_correct', 'M_nterm_is_correct', 'B_whole_is_correct', 'B_tm_nterm_is_correct', 'B_tm_is_correct', 'B_nterm_is_correct', 'R_is_correct', 'F_is_correct', 'S0_is_correct', 'S1_is_correct', 'S2_is_correct', 'S3_is_correct']
    for metric in metric_names:
        all_metrics[metric] = {}

    for model_name in models:
        pred_col = f'pred_topology_{model_name}' if model_name != 'deeptm' else 'pred_topology_deeptm'

        assert df_benchmark[pred_col].isna().sum() == 0, f'Missing predictions for {model_name} - cannot compute metrics. Please check the merged dataframe.'
        
        df_overlap = df_benchmark.loc[~df_benchmark[pred_col].isna()]

        print(model_name)
        print(len(df_overlap))
        
        # Type accuracy
        all_metrics['accuracy_M'][model_name] = (df_overlap[f'M_type_is_correct_{model_name}'].sum() / len(df_overlap))
        all_metrics['accuracy_B'][model_name] = (df_overlap[f'B_type_is_correct_{model_name}'].sum() / len(df_overlap))
        all_metrics['accuracy_S'][model_name] = (df_overlap[f'S_type_is_correct_{model_name}'].sum() / len(df_overlap))

        # F1 scores
        for type_char in ['M', 'B', 'S', 'R', 'F']:
            true_pos = df_overlap.loc[df_overlap['label'].str.contains(type_char)][f'{type_char}_type_is_correct_{model_name}'].sum()
            false_neg = df_overlap.loc[df_overlap['label'].str.contains(type_char)][f'{type_char}_type_is_correct_{model_name}'].shape[0] - true_pos
            true_neg = df_overlap.loc[~df_overlap['label'].str.contains(type_char)][f'{type_char}_type_is_correct_{model_name}'].sum()
            false_pos = df_overlap.loc[~df_overlap['label'].str.contains(type_char)][f'{type_char}_type_is_correct_{model_name}'].shape[0] - true_neg
            
            precision = true_pos / (true_pos + false_pos + 1e-6)
            recall = true_pos / (true_pos + false_neg + 1e-6)
            f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
            
            all_metrics[f'f1_{type_char}'][model_name] = f1
            print(type_char, precision, recall)

        # Topology
        df_sub_m = df_overlap.loc[df_overlap['label'].str.contains('M')]
        all_metrics['M_whole_is_correct'][model_name] = df_sub_m[f'whole_is_correct_{model_name}'].mean() * 100
        all_metrics['M_tm_nterm_is_correct'][model_name] = df_sub_m[f'tm_nterm_is_correct_{model_name}'].mean() * 100
        all_metrics['M_tm_is_correct'][model_name] = df_sub_m[f'tm_is_correct_{model_name}'].mean() * 100
        all_metrics['M_nterm_is_correct'][model_name] = df_sub_m[f'nterm_is_correct_{model_name}'].mean() * 100

        df_sub_b = df_overlap.loc[df_overlap['label'].str.contains('B')]
        all_metrics['B_whole_is_correct'][model_name] = df_sub_b[f'whole_is_correct_{model_name}'].mean() * 100
        all_metrics['B_tm_nterm_is_correct'][model_name] = df_sub_b[f'tm_nterm_is_correct_{model_name}'].mean() * 100
        all_metrics['B_tm_is_correct'][model_name] = df_sub_b[f'tm_is_correct_{model_name}'].mean() * 100
        all_metrics['B_nterm_is_correct'][model_name] = df_sub_b[f'nterm_is_correct_{model_name}'].mean() * 100

        df_sub_r = df_overlap.loc[df_overlap['label'].str.contains('R')]
        all_metrics['R_is_correct'][model_name] = df_sub_r[f'R_is_correct_{model_name}'].mean() * 100

        df_sub_f = df_overlap.loc[df_overlap['label'].str.contains('F')]
        all_metrics['F_is_correct'][model_name] = df_sub_f[f'F_is_correct_{model_name}'].mean() * 100

        df_sub_s = df_overlap.loc[df_overlap['label'].str.contains('S')]
        all_metrics['S0_is_correct'][model_name] = df_sub_s[f'S0_is_correct_{model_name}'].mean() * 100
        all_metrics['S1_is_correct'][model_name] = df_sub_s[f'S1_is_correct_{model_name}'].mean() * 100
        all_metrics['S2_is_correct'][model_name] = df_sub_s[f'S2_is_correct_{model_name}'].mean() * 100
        all_metrics['S3_is_correct'][model_name] = df_sub_s[f'S3_is_correct_{model_name}'].mean() * 100

    all_metrics_df = pd.DataFrame(all_metrics)
    all_metrics_df.T.to_csv(f'{out_dir}/all_metrics_legacy.csv')

if __name__ == '__main__':
    os.makedirs('figures_supp', exist_ok=True)
    benchmark(DEEPTM_PREDS, 'figures_supp')