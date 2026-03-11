"""
pred_utils.py
=============

This module contains utility functions for saving model predictions
after training. Also reports preliminary performance numbers for debugging.

See `benchmark_main.py` for final performance metrics.

"""
import os
import lightning as L
import numpy as np
from .metrics import have_equal_topology_with_unknowns
import pickle

def count_segments(input_string, target_chars):
    segments = 0
    in_segment = False  # Track if we are in a segment of the target character

    for char in input_string:
        if char in target_chars:
            if not in_segment:
                segments += 1
                in_segment = True
        else:
            in_segment = False

    return segments

def write_prediction_fasta(
        file_path: str,
        ids: list,
        prot_type_labels: list,
        sequences: list,
        true_labels: list,
        pred_labels: list,
        is_correct: list = None,
):
    """
    Write a three-line fasta file with the given data.

    Args:
        file_path (str): The path to the output file.
        ids (list): The list of sequence IDs.
        prot_type_labels (list): The list of protein type labels.
        sequences (list): The list of sequences.
        true_labels (list): The list of true membrane type labels.
        pred_labels (list): The list of predicted membrane type labels.
        is_correct (list): The list of booleans indicating whether the prediction was correct.
    """
    with open(file_path, 'w') as f:
        for i, (id, prot_type, seq, true_label, pred_label) in enumerate(zip(ids, prot_type_labels, sequences, true_labels, pred_labels)):
            
            num_pred_segments = count_segments(pred_label, ['M', 'B'])
            num_true_segments = count_segments(true_label, ['M', 'B'])
            
            if is_correct is not None:
                correct_str = 'correct' if is_correct[i] else 'incorrect'
                
                # also check some predefined failure modes
                if prot_type in ['S', 'T', 'I'] and 'B' in pred_label:
                    failure_mode = 'False beta'
                elif prot_type in ['S', 'T', 'I'] and 'M' in pred_label:
                    failure_mode = 'False alpha'
                elif prot_type in ['M+R', 'M+R+F'] and not 'R' in pred_label:
                    failure_mode = 'Missed R'
                elif prot_type in ['M+F', 'M+R+F'] and not 'F' in pred_label:
                    failure_mode = 'Missed F'
                elif prot_type in ['M+S', 'M+T'] and ("F" in true_label) and (not 'F' in pred_label):
                    failure_mode = 'Missed F'
                elif prot_type in ['M', 'M+R', 'M+S', 'M+T'] and 'F' in pred_label and (not 'F' in true_label):
                    failure_mode = 'False F'
                elif prot_type in ['M', 'M+F', 'M+S'] and 'R' in pred_label:
                    failure_mode = 'False R'
                elif prot_type in ['M', 'M+R', 'M+F', 'M+T'] and ('S' in pred_label) and (true_label[0] != 'U') and (true_label[0] != '.'):
                    failure_mode = 'False S'
                elif prot_type in ['M', 'M+R', 'M+F', 'M+S'] and ('>' in pred_label) and (true_label[0] != 'U') and (true_label[0] != '.'):
                    failure_mode = 'False T'
                elif prot_type in ['M', 'M+S', 'M+T'] and not 'M' in pred_label:
                    failure_mode = 'Missed M'
                elif prot_type == 'B' and 'S' in true_label and not 'S' in pred_label:
                    failure_mode = 'Missed S'
                elif prot_type == 'B' and not 'B' in pred_label:
                    failure_mode = 'Missed B'

                # TP/SP errors
                elif prot_type in ['S', 'M+S'] and '>' in pred_label:
                    failure_mode = 'SP as TP'
                elif prot_type in ['T', 'M+T'] and 'S' in pred_label:
                    failure_mode = 'TP as SP'
                elif prot_type in ['I', 'M'] and 'S' in pred_label:
                    failure_mode = 'False SP'
                elif prot_type in ['I', 'M'] and '>' in pred_label:
                    failure_mode = 'False TP'
                elif prot_type in ['S', 'M+S'] and not 'S' in pred_label:
                    failure_mode = 'Missed SP'
                elif prot_type in ['T', 'M+T'] and not '>' in pred_label:
                    failure_mode = 'Missed TP'

                # False R/F
                elif prot_type in ['S', 'T', 'I'] and 'R' in pred_label:
                    failure_mode = 'False R'
                elif prot_type in ['S', 'T', 'I'] and 'F' in pred_label:
                    failure_mode = 'False F'
                else:
                    failure_mode = 'Other'

                f.write(f'>{id}|{prot_type}|{correct_str}|{failure_mode}|{num_true_segments}|{num_pred_segments}\n')
            else:
                f.write(f'>{id}|{prot_type}|{num_true_segments}|{num_pred_segments}\n')
            f.write(f'{seq}\n')
            f.write(f'{true_label}\n')
            f.write(f'{pred_label}\n')

def _get_topo_metric(true_labels, pred_labels):
    is_correct = []
    for i, (true_label, pred_label) in enumerate(zip(true_labels, pred_labels)):
        is_correct.append(
            have_equal_topology_with_unknowns(
                true_label, 
                pred_label, 
                unknown_tokens=['U', 'u', '.'], 
                minimum_segment_overlaps={'M': 1, 'B': 1, 'R': 1, 'F': 1, 'S':0, '>': 0},
                unpaired_mode='start_or_end'
                )[0] # ignore the nterm correct indicator
            )
    return is_correct

def stratify_performance(
        true_labels: list,
        is_correct: list,
        prot_type_labels: list,
):
    # make a dataframe protein_type| num_segments | is_correct_count | total_count
    types = set(prot_type_labels)
    num_segments = []
    for label in true_labels:
        label = np.array(list(label)) # because the function expects a numpy array
        n_segments = count_segments(label, ['M', 'B'])
        num_segments.append(n_segments)

    import pandas as pd
    df = pd.DataFrame({
        'protein_type': prot_type_labels,
        'num_segments': num_segments,
        'is_correct': is_correct
    })
    # now group by protein type and num_segments, compute total count and is_correct count
    grouped = df.groupby(['protein_type', 'num_segments']).agg(
        is_correct_count=('is_correct', 'sum'),
        total_count=('is_correct', 'count')
    ).reset_index()

    # add a column for accuracy
    grouped['accuracy'] = grouped['is_correct_count'] / grouped['total_count']

    return grouped
    




def save_predictions(
        datamodule: L.LightningDataModule,
        trainer: L.Trainer,
        model: L.LightningModule,
        out_dir: str,
        save_marginals: bool = False,
        to_save = ['train', 'val', 'test']
) -> None:
    """
    Save the predictions of the given model on the test, validation, and training sets. 
    Makes a fasta-like file for each set with the following format:
    
    .. code-block:: none

        >id|prot_type|correct
        sequence
        true_labels
        pred_labels

        
    Files are saved in the given output directory with the names `test.preds`, `val.preds`, and `train.preds`.

    Args:
        datamodule (L.LightningDataModule): The data module used to load the data.
        trainer (L.Trainer): The trainer used to make predictions.
        model (L.LightningModule): The model used to make predictions.
        out_dir (str): The directory in which to save the predictions.
        save_marginals (bool): Whether to save the marginal probabilities.
    """
    os.makedirs(out_dir, exist_ok=True)

    datamodule.setup()

    def _predict_with_marginals(loader):
        model.predict_marginals = True
        preds = []
        marginals = []
        marginal_paths = []
        marginal_preds = [] # same as str
        paths = []
        emissions = []
        predictions = trainer.predict(model, loader)
        # unpack batched preds and marginals
        for batch in predictions:
            batch_preds, batch_paths, batch_marginals, batch_marginal_paths, batch_marginal_preds, batch_emissions = batch
            preds.extend(batch_preds)
            marginals.extend([batch_marginals[i] for i in range(len(batch_marginals))])
            marginal_preds.extend(batch_marginal_preds)
            paths.extend(batch_paths)
            marginal_paths.extend(batch_marginal_paths)
            emissions.extend([batch_emissions[i] for i in range(len(batch_emissions))])
        return preds, marginals, marginal_paths, paths, marginal_preds, emissions
    
    def _predict_without_marginals(loader):
        model.predict_marginals=False
        predictions = trainer.predict(model, loader)
        preds = []
        paths = []
        for batch in predictions:
            batch_preds, batch_paths = batch
            test_preds.extend(batch_preds)
            paths.extend(paths)

        return preds, paths

    if 'test' in to_save:
        loader = datamodule.test_dataloader()
        if save_marginals:
            test_preds, marginals, marginal_paths, full_paths, marginal_preds, emissions = _predict_with_marginals(loader)
            marginal_dict = {id: marg for id, marg in zip(loader.dataset.ids, marginals)}
            emissions_dict = {id: em for id, em in zip(loader.dataset.ids, emissions)}
            marginal_path_dict = {id: marg for id, marg in zip(loader.dataset.ids, marginal_paths)}
            with open(f'{out_dir}/test.marginals.pkl', 'wb') as f:
                pickle.dump(marginal_dict, f)
            with open(f'{out_dir}/test.emissions.pkl', 'wb') as f:
                pickle.dump(emissions_dict, f)
            with open(f'{out_dir}/test.marginal_paths.pkl', 'wb') as f:
                pickle.dump(marginal_path_dict, f)

            is_correct = _get_topo_metric(loader.dataset.topology_labels, marginal_preds)
                
            write_prediction_fasta(
                f'{out_dir}/test.marginal.preds',
                loader.dataset.ids,
                loader.dataset.protein_type_labels,
                loader.dataset.sequences,
                loader.dataset.topology_labels,
                marginal_preds,
                is_correct
            )
        else:
            test_preds, full_paths = _predict_without_marginals(loader)


        full_path_dict = {id: path for id, path in zip(loader.dataset.ids, full_paths)}
        with open(f'{out_dir}/test.full_paths.pkl', 'wb') as f:
            pickle.dump(full_path_dict, f)

        # apply metric
        is_correct = _get_topo_metric(loader.dataset.topology_labels, test_preds)
        
        write_prediction_fasta(
            f'{out_dir}/test.preds',
            loader.dataset.ids,
            loader.dataset.protein_type_labels,
            loader.dataset.sequences,
            loader.dataset.topology_labels,
            test_preds,
            is_correct
        )

        metric_df = stratify_performance(
            loader.dataset.topology_labels,
            is_correct,
            loader.dataset.protein_type_labels
        )
        metric_df.to_csv(f'{out_dir}/test_performance.csv', index=False)

    if "val" in to_save:
        loader = datamodule.val_dataloader()

        if save_marginals:
            val_preds, marginals, marginal_paths, full_paths, marginal_preds, emissions = _predict_with_marginals(loader)
            marginal_dict = {id: marg for id, marg in zip(loader.dataset.ids, marginals)}
            with open(f'{out_dir}/val.marginals.pkl', 'wb') as f:
                pickle.dump(marginal_dict, f)

            is_correct = _get_topo_metric(loader.dataset.topology_labels, marginal_preds)
            write_prediction_fasta(
                f'{out_dir}/val.marginal.preds',
                loader.dataset.ids,
                loader.dataset.protein_type_labels,
                loader.dataset.sequences,
                loader.dataset.topology_labels,
                marginal_preds,
                is_correct
            )
        else:
            val_preds, full_paths = _predict_without_marginals(loader)

        # apply metric
        is_correct = _get_topo_metric(loader.dataset.topology_labels, val_preds)
        write_prediction_fasta(
            f'{out_dir}/val.preds',
            loader.dataset.ids,
            loader.dataset.protein_type_labels,
            loader.dataset.sequences,
            loader.dataset.topology_labels,
            val_preds,
            is_correct
        )

        metric_df = stratify_performance(
            loader.dataset.topology_labels,
            is_correct,
            loader.dataset.protein_type_labels
        )
        metric_df.to_csv(f'{out_dir}/val_performance.csv', index=False)

    if "train" in to_save:
        loader = datamodule.predict_dataloader()
        if save_marginals:
            train_preds, marginals, marginal_paths, full_paths, marginal_preds, emissions = _predict_with_marginals(loader)
            marginal_dict = {id: marg for id, marg in zip(loader.dataset.ids, marginals)}
            with open(f'{out_dir}/train.marginals.pkl', 'wb') as f:
                pickle.dump(marginal_dict, f)

            is_correct = _get_topo_metric(loader.dataset.topology_labels, marginal_preds)
            write_prediction_fasta(
                f'{out_dir}/train.marginal.preds',
                loader.dataset.ids,
                loader.dataset.protein_type_labels,
                loader.dataset.sequences,
                loader.dataset.topology_labels,
                marginal_preds,
                is_correct
            )
        
        else:
            train_preds, full_paths = _predict_without_marginals(loader)
        # apply metric
        is_correct = _get_topo_metric(loader.dataset.topology_labels, train_preds)
        write_prediction_fasta(
            f'{out_dir}/train.preds',
            loader.dataset.ids,
            loader.dataset.protein_type_labels,
            loader.dataset.sequences,
            loader.dataset.topology_labels,
            train_preds,
            is_correct
        )

        metric_df = stratify_performance(
            loader.dataset.topology_labels,
            is_correct,
            loader.dataset.protein_type_labels
        )
        metric_df.to_csv(f'{out_dir}/train_performance.csv', index=False)