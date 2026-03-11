"""
Metrics for prediction performance. 
Implemented for compatibility with torchmetrics and pytorch-lightning.


Note that these metric implementations were used during development only. 
The final metrics are computed offline, see benchmark.py.
"""

from itertools import groupby
from typing import Dict, List, Tuple

import numpy as np
import torch
from torchmetrics import Metric


def unique_consecutive(x: np.ndarray, return_counts: bool = False):
    """Equivalent to the torch function of the same name. 
    Returns a tuple of unique values and their counts.

    Parameters
    ----------
    x : np.ndarray
        1D Input array.
    return_counts : bool, optional
        Whether to return counts, by default False

    Returns
    -------
    Tuple[List[int], List[int]]
        Tuple of unique values and their counts.
    """
    if return_counts:
        return tuple(zip(*[(k,sum(1 for _ in g)) for k,g in groupby(x.tolist())]))
    else:
        return [k for k,g in groupby(x.tolist()) if k!=0]

def labels_to_topology(labels: np.ndarray) -> List[Tuple[int, int]]:
    """
    Convert a label array to the topology. The "topology" is a list of tuples of the form (start, label)
    that describes all segments in the sequence.

    Parameters
    ----------
    labels : np.ndarray
        1D array of labels.

    Returns
    -------
    List[Tuple[int, int]]
        The topology. List of tuples of the form (start, label).
    """
    
    unique, count = unique_consecutive(labels, return_counts=True)
    top_list = [(0, labels[0])]
    prev_count = 0
    i = 0
    for _ in unique:
        # skip segment 0
        if i ==0:
            i+=1
            continue
        prev_count += count[i-1]
        top_list.append((prev_count, unique[i]))
        i +=1

    return top_list



def have_equal_topology(
        label_a: np.ndarray,
        label_b: np.ndarray,
        minimum_seqment_overlaps: Dict[int, int] = {3: 5, 4: 3, 5: 5, 6: 5},

        )-> bool:
    """
    Check if two label arrays have the same topology. Note that this does not
    check if the two sides of the membrane got swapped. We only check if the
    membrane features are in the same order and are approx. at the same positions,
    subject to the minimum overlap constraints.

    Parameters
    ----------
    label_a : np.ndarray
        First label array.
    label_b : np.ndarray
        Second label array.
    minimum_seqment_overlaps : Dict[int, int], optional
        Minimum overlap for each segment type, by default {3: 5, 4: 3, 5: 5, 6: 5}
        A minimum overlap of 0 means that the segment only needs to be present at all, 
        and we do not check the overlap.
    Returns
    -------
    bool
        Whether the topologies are equal.
    """
    # NOTE topology can contain segments with -1 which are not supposed to be predicted in any case.
    topology_a = labels_to_topology(label_a)
    topology_b = labels_to_topology(label_b)



    # If the topologies have different lengths, they are not equal.
    if len(topology_a) != len(topology_b):
        return False
    

    for idx, (_position_a, label_a) in enumerate(topology_a):

        # If the labels are different, they are not equal.
        if label_a != topology_b[idx][1]:
            return False

        if label_a in minimum_seqment_overlaps.keys():

            # if 0 is the overlap, we don't need to check anything.
            # 0 implies that it's enough that this segment is present at all.
            # This can be used for signal peptides.
            if minimum_seqment_overlaps[label_a] == 0:
                continue

            overlap_segment_start = max(topology_a[idx][0], topology_b[idx][0])
            overlap_segment_end = min(topology_a[idx + 1][0], topology_b[idx + 1][0])
            
            if overlap_segment_end - overlap_segment_start < minimum_seqment_overlaps[label_a]:
                return False
            
    # no mismatches found - topologies are equal.
    return True


def convert_to_segments(label_in: np.ndarray | str) -> List[Tuple[int | str, int, int]]:
    """
    Convert a label to a list of (label, start, end) segments. Works with both
    string and array labels.

    Parameters
    ----------
    label_in : np.ndarray | str
        The label array or string.

    Returns
    -------
    List[Tuple[int | str, int, int]]
        List of (label, start, end) segments.
    """
    segments = []
    for label, group in groupby(enumerate(label_in), key=lambda x: x[1]):
        group = list(group)
        start = group[0][0]
        end = group[-1][0] + 1  # +1 because the end index is exclusive
        segments.append((label, start, end))
    return segments


def have_equal_topology_with_unknowns(
        label_true: np.ndarray | str,
        label_pred: np.ndarray | str,
        unknown_tokens: List[int | str],
        minimum_segment_overlaps: Dict[int|str, int],
        unpaired_mode: str = 'start_or_end',
        print_failure_mode: bool = False,
        ) -> Tuple[bool, bool]:
    """
    Check if two label arrays have the same topology. Note that this does not
    check if the two sides of the membrane got swapped. We only check if the
    membrane features are in the same order and are approx. at the same positions,
    subject to the minimum overlap constraints.

    In unknown regions, the prediction can contain more segments than the true label.

    Parameters
    ----------
    label_true : np.ndarray | str
        The true label array. Can contain unknown tokens.
    label_pred : np.ndarray | str
        The predicted label array.
    unknown_tokens : List[int | str]
        The tokens that represents an unknown region.
    minimum_segment_overlaps : Dict[int|str, int]
        Minimum overlap for each segment type. A minimum overlap of 0 means that the segment only needs to be present at all, 
        and we do not check the overlap.
    unpaired_mode : str, optional
        How to handle unpaired predicted segments. 'start_and_end' means that the segment needs to start and end in an unknown region.
        'start_or_end' means that the segment needs to start or end in an unknown region.
    print_failure_mode : bool, optional
        Whether to print the failure mode, by default False. Use this for debugging to understand why the function returned False.

    Returns
    -------
    bool
        Whether the topologies are equal.
    bool
        Whether the N-terminal side is correct for each TM segment. This implies that all orientations are correct.
    """



    assert len(label_true) == len(label_pred), "The labels need to have the same length."

    # convert label_true into a list of (label, start, end) segments
    true_segments = convert_to_segments(label_true)
    pred_segments = convert_to_segments(label_pred)

    # subset to segments that actually matter
    true_segments = [seg for seg in true_segments if seg[0] in minimum_segment_overlaps]
    pred_segments = [seg for seg in pred_segments if seg[0] in minimum_segment_overlaps]

    if len(pred_segments) < len(true_segments):
        # If there are less predicted segments than true segments, the prediction cannot be equal.
        # this case would also be caught by the code below, but this is faster.
        if print_failure_mode:
            print(f"Not enough predicted segments: {len(pred_segments)} < {len(true_segments)}")
        return False, False

    paired_pred_segments = [False] * len(pred_segments)

    nterms_correct = [False] * len(true_segments)
    # 1. all true segments need to be contained in the predicted label.
    for idx_true, true_segment in enumerate(true_segments):
        true_label, true_start, true_end = true_segment

        matched = False
        for idx, pred_segment in enumerate(pred_segments):

            pred_label, pred_start, pred_end = pred_segment
            if true_label == pred_label:
                # Check if the true segment has at least the minimum segment overlap
                overlap_start = max(true_start, pred_start)
                overlap_end = min(true_end, pred_end)
                overlap = max(0, overlap_end - overlap_start)
                if overlap >= minimum_segment_overlaps[true_label]:
                    paired_pred_segments[idx] = True
                    matched = True

                    nterm_in_true = label_true[true_start-1]
                    nterm_in_pred = label_pred[pred_start-1]
                    if nterm_in_true == nterm_in_pred:
                    #     # match. good
                        nterms_correct[idx_true] = True
                    elif nterm_in_true in unknown_tokens:
                    #     # we don't actually know the truth, so we can't say it's wrong.
                        nterms_correct[idx_true] = True

                    break

        if not matched:
            if print_failure_mode:
                print(f"True segment {true_segment} not found in predicted segments.")
            return False, False
        

    # 2. if there is any unpaired predicted segment left, it needs to start and/or end in a unknown region of the true label.
    for idx, paired in enumerate(paired_pred_segments):
        if not paired:
            pred_label, pred_start, pred_end = pred_segments[idx]
            if unpaired_mode == 'start_and_end':
                if not (label_true[pred_start] == label_true[pred_end - 1] in unknown_tokens):
                    if print_failure_mode:
                        print(f"Unpaired segment {pred_segments[idx]} does not start and end in an unknown region.")
                    return False, False
            elif unpaired_mode == 'start_or_end':
                if not (label_true[pred_start] in unknown_tokens or label_true[pred_end - 1] in unknown_tokens):
                    if print_failure_mode:
                        print(f"Unpaired segment {pred_segments[idx]} does not start or end in an unknown region.")
                    return False, False
            
    # If all true segments were found in the predicted segments, return True
    return True, all(nterms_correct)


class MembraneMetrics(Metric):

    is_differentiable = False
    higher_is_better = True
    # full_state_update=True
    def __init__(
        self,
        minimum_segment_overlaps: Dict[int, int] = {3: 5, 4: 3, 5: 5, 6: 5},
        num_classes: int = 8,
        unknown_tokens: int = -1,
        class_names: Dict[int,str] = None,
        unpaired_mode: str = 'start_and_end',
        **kwargs
        ):
        """
        The DeepTMHMM metrics. Computes the type accuracy and topology accuracy
        for each class. Also returns macro-averaged type and topology accuracy.

        Note that this is currently bugged when calling forward() - the data gets
        added to the internal state twice. Instead, call update() and compute() 
        explicitly yourself.

        Parameters
        ----------
        minimum_segment_overlaps : Dict[int, int], optional
            Minimum overlap for each segment type, by default {3: 5, 4: 3, 5: 5, 6: 5}
        num_classes : int, optional
            Number of classes, by default 8 (I, SP, B, M, M+SP, M+R, M+F, M+R+F)
        class_names : Dict[int,str], optional
            Dictionary of class names, by default None
        unknown_tokens : int, optional
            Tokens that represents an unknown region, by default -1
        unpaired_mode : str, optional
            How to handle unpaired predicted segments. 'start_and_end' means that the segment needs to start and end in an unknown region.
            'start_or_end' means that the segment needs to start or end in an unknown region.
        """
        super().__init__(**kwargs)

        self.minimum_segment_overlaps = minimum_segment_overlaps
        self.num_classes = num_classes
        self.unknown_tokens = unknown_tokens
        self.unpaired_mode = unpaired_mode

        if class_names is not None:
            self.class_names = class_names
        else:
            self.class_names = {i:i for i in range(num_classes)}


        self.add_state("confusion_matrix_type", default=torch.zeros((self.num_classes, self.num_classes)), dist_reduce_fx="sum")
        for i in range(self.num_classes):
            self.add_state(f"topology_matches{i}", default=torch.tensor(0), dist_reduce_fx="sum")
            self.add_state(f"topology_mismatches{i}", default=torch.tensor(0), dist_reduce_fx="sum")


    def update(self, type_preds: torch.Tensor, type_target: torch.Tensor, seq_preds: List[torch.Tensor], seq_target: torch.Tensor, seq_masks: torch.Tensor):

        for idx in range(len(type_preds)):

            actual_type = type_target[idx]
            predicted_type = type_preds[idx]


            prediction_topology_match, nterm_match = have_equal_topology_with_unknowns(
                seq_target[idx, seq_masks[idx]==1].cpu().numpy(),
                seq_preds[idx],
                unknown_tokens=self.unknown_tokens,
                minimum_segment_overlaps=self.minimum_segment_overlaps,
                unpaired_mode=self.unpaired_mode
            )

            # NOTE if we have "U" the type match requirement is relaxed.
            if any([x in seq_target[idx, seq_masks[idx]==1] for x in self.unknown_tokens]):
                if actual_type == 2 and predicted_type in [2,3,5,6,7]:
                    self.confusion_matrix_type[actual_type, actual_type] += 1
                    prediction_type_match = True
                elif actual_type == 3 and predicted_type in [3,5,6,7]:
                    self.confusion_matrix_type[actual_type, actual_type] += 1
                    prediction_type_match = True
                elif actual_type == 5 and predicted_type in [5,7]:
                    self.confusion_matrix_type[actual_type, actual_type] += 1
                    prediction_type_match = True
                elif actual_type == 6 and predicted_type in [6,7]:
                    self.confusion_matrix_type[actual_type, actual_type] += 1
                    prediction_type_match = True
                else:
                    self.confusion_matrix_type[actual_type, predicted_type] += 1
                    prediction_type_match = actual_type == predicted_type
            else:
                self.confusion_matrix_type[actual_type, predicted_type] += 1
                prediction_type_match = actual_type == predicted_type

            # NOTE list states require tensors to work correctly.
            if prediction_type_match and prediction_topology_match:
                # getattr(self, f"topology_matches{actual_type}") += 1
                setattr(self, f"topology_matches{actual_type}", getattr(self, f"topology_matches{actual_type}") + 1)

                # # DEBUG - let's print both and compare if it's the same.
                # print_dict = {0:"a", 1:"b", 2:"S", 3:"M", 4:"B", 5:"R", 6:"F", -1:'U'}
                # with open(f"debug_overlaps_{actual_type}.txt", "a") as f:
                #     f.write(str(actual_type.item()) +"\t" + "".join([print_dict[i] for i in seq_target[idx, seq_masks[idx]==1].cpu().numpy()]) + "\n")
                #     f.write(str(predicted_type) + "\t" + "".join([print_dict[i] for i in seq_preds[idx]])+ "\n")
                #     f.write("\n")

            else:
                # getattr(self, f"topology_mismatches{actual_type}") +=1
                setattr(self, f"topology_mismatches{actual_type}", getattr(self, f"topology_mismatches{actual_type}") + 1)

                # print_dict = {0:"a", 1:"b", 2:"S", 3:"M", 4:"B", 5:"R", 6:"F", -1:'U'}
                # with open(f"debug_overlaps_mismatch_{actual_type}.txt", "a") as f:
                #     f.write(str(actual_type.item()) +"\t" + "".join([print_dict[i] for i in seq_target[idx, seq_masks[idx]==1].cpu().numpy()]) +"\n")
                #     f.write(str(predicted_type) + "\t" + "".join([print_dict[i] for i in seq_preds[idx]]) + "\n")
                #     f.write("\n")

    # https://github.com/Lightning-AI/pytorch-lightning/issues/18803
    def compute(self):

        metrics = {}

        type_correct_ratios = {i: (self.confusion_matrix_type[i][i] / self.confusion_matrix_type[i].sum()).item() for i in range(self.num_classes) if self.confusion_matrix_type[i].sum() > 0}
        # topology_correct_ratios = {i: sum(getattr(self, f"topology_matches{i}")) / len(getattr(self, f"topology_matches{i}")) for i in range(self.num_classes) if len(getattr(self, f"topology_matches{i}")) > 0}
        topology_correct_ratios  = {i: (getattr(self, f"topology_matches{i}") / (getattr(self, f"topology_matches{i}") + getattr(self, f"topology_mismatches{i}"))).item() for i in range(self.num_classes) if getattr(self, f"topology_matches{i}") + getattr(self, f"topology_mismatches{i}") > 0}

        for i in range(self.num_classes):
            metrics[f"{self.class_names[i]}_type_correct_ratio"] = type_correct_ratios.get(i, 0)
            metrics[f"{self.class_names[i]}_topology_correct_ratio"] = topology_correct_ratios.get(i, 0)
        
        # macro-averaged metrics
        metrics["type_correct_ratio"] = sum(type_correct_ratios.values()) / (len(type_correct_ratios) + 1e-12)
        metrics["topology_correct_ratio"] = sum(topology_correct_ratios.values()) / (len(topology_correct_ratios) + 1e-12)

        # NOTE we have to return just 1 dict here for the api to work correctly
        return metrics#, self.confusion_matrix_type.cpu().numpy()

    def compute_recalls(self):
        """Additional convenience function to get the recalls."""
        recalls = {}
        for i in range(self.num_classes):
            recalls[f"{self.class_names[i]}_type_recall"] = (self.confusion_matrix_type[i, i] / self.confusion_matrix_type[i].sum()).item()
        return recalls

    def compute_precisions(self):
        """Additional convenience function to get the precisions."""
        precisions = {}
        for i in range(self.num_classes):
            precisions[f"{self.class_names[i]}_type_precision"] = (self.confusion_matrix_type[i, i] / self.confusion_matrix_type[:, i].sum()).item()
        return precisions



class BetterMembraneMetrics(Metric):

    is_differentiable = False
    higher_is_better = True
    # full_state_update=True
    def __init__(
        self,
        minimum_segment_overlaps: Dict[int, int] = {3: 5, 4: 3, 5: 5, 6: 5},
        sorting_signal_tokens: List[int] = [],
        special_feature_tokens: List[int] = [],
        num_classes: int = 8,
        unknown_tokens: List[int] = [-1],
        class_names: Dict[int,str] = None,
        unpaired_mode: str = 'start_and_end',
        **kwargs
        ):
        """
        The DeepTMHMM@ metrics. Computes the type accuracy and topology accuracy
        for each class. Also returns macro-averaged type and topology accuracy.

        We compute different flavors of topology accuracy:
        - "whole". This includes SPs, TPs, Rs and Fs. Checks for N-term side orientation.
        - "memonly". This excludes SPs and TPs
        - "preprint". This excludes Rs and Fs. Checks for N-term side orientation.

        Note that this is currently bugged when calling forward() - the data gets
        added to the internal state twice. Instead, call update() and compute() 
        explicitly yourself.

        Parameters
        ----------
        minimum_segment_overlaps : Dict[int, int], optional
            Minimum overlap for each segment type, by default {3: 5, 4: 3, 5: 5, 6: 5}
        num_classes : int, optional
            Number of classes, by default 8 (I, SP, B, M, M+SP, M+R, M+F, M+R+F)
        class_names : Dict[int,str], optional
            Dictionary of class names, by default None
        unknown_token : int, optional
            Token that represents an unknown region, by default -1
        unpaired_mode : str, optional
            How to handle unpaired predicted segments. 'start_and_end' means that the segment needs to start and end in an unknown region.
            'start_or_end' means that the segment needs to start or end in an unknown region.
        """
        super().__init__(**kwargs)

        self.minimum_segment_overlaps = minimum_segment_overlaps
        self.num_classes = num_classes
        self.unknown_tokens = unknown_tokens
        self.unpaired_mode = unpaired_mode

        if class_names is not None:
            self.class_names = class_names
        else:
            self.class_names = {i:i for i in range(num_classes)}


        self.add_state("confusion_matrix_type", default=torch.zeros((self.num_classes, self.num_classes)), dist_reduce_fx="sum")
        for i in range(self.num_classes):
            self.add_state(f"topology_matches_whole{i}", default=torch.tensor(0), dist_reduce_fx="sum")
            self.add_state(f"topology_mismatches_whole{i}", default=torch.tensor(0), dist_reduce_fx="sum")

            self.add_state(f"topology_matches_memonly{i}", default=torch.tensor(0), dist_reduce_fx="sum")
            self.add_state(f"topology_mismatches_memonly{i}", default=torch.tensor(0), dist_reduce_fx="sum")
    
            self.add_state(f"topology_matches_preprint{i}", default=torch.tensor(0), dist_reduce_fx="sum")
            self.add_state(f"topology_mismatches_preprint{i}", default=torch.tensor(0), dist_reduce_fx="sum")


    def update(self, type_preds: torch.Tensor, type_target: torch.Tensor, seq_preds: List[torch.Tensor], seq_target: torch.Tensor, seq_masks: torch.Tensor):

        for idx in range(len(type_preds)):

            actual_type = type_target[idx]
            predicted_type = type_preds[idx]

            # NOTE if we have "U" the type match requirement is relaxed.
            if self.unknown_token in seq_target[idx, seq_masks[idx]==1]:
                if actual_type == 2 and predicted_type in [2,3,5,6,7]:
                    self.confusion_matrix_type[actual_type, actual_type] += 1
                    prediction_type_match = True
                elif actual_type == 3 and predicted_type in [3,5,6,7]:
                    self.confusion_matrix_type[actual_type, actual_type] += 1
                    prediction_type_match = True
                elif actual_type == 5 and predicted_type in [5,7]:
                    self.confusion_matrix_type[actual_type, actual_type] += 1
                    prediction_type_match = True
                elif actual_type == 6 and predicted_type in [6,7]:
                    self.confusion_matrix_type[actual_type, actual_type] += 1
                    prediction_type_match = True
                else:
                    self.confusion_matrix_type[actual_type, predicted_type] += 1
                    prediction_type_match = actual_type == predicted_type
            else:
                self.confusion_matrix_type[actual_type, predicted_type] += 1
                prediction_type_match = actual_type == predicted_type

            label_target = seq_target[idx, seq_masks[idx]==1].cpu().numpy()
            label_pred = seq_preds[idx]

            # 1. whole.
            prediction_topology_match, nterm_match = have_equal_topology_with_unknowns(
                label_target,
                label_pred,
                unknown_tokens=self.unknown_tokens,
                minimum_segment_overlaps=self.minimum_segment_overlaps,
                unpaired_mode=self.unpaired_mode
            )
            if prediction_type_match and prediction_topology_match:
                setattr(self, f"topology_matches_whole{actual_type}", getattr(self, f"topology_matches_whole{actual_type}") + 1)
            else:
                setattr(self, f"topology_mismatches_whole{actual_type}", getattr(self, f"topology_mismatches_whole{actual_type}") + 1)


            # 2. memonly.
            label_target_memonly = label_target.copy()
            label_pred_memonly = label_pred.copy()
            for token in self.sorting_signal_tokens + self.special_feature_tokens:
                label_target_memonly[label_target_memonly == token] = x
                label_pred_memonly[label_pred_memonly == token] = x

            prediction_topology_match, nterm_match = have_equal_topology_with_unknowns(
                label_target_memonly,
                label_pred_memonly,
                unknown_tokens=self.unknown_tokens,
                minimum_segment_overlaps=self.minimum_segment_overlaps,
                unpaired_mode=self.unpaired_mode
            )



    # https://github.com/Lightning-AI/pytorch-lightning/issues/18803
    def compute(self):

        metrics = {}

        type_correct_ratios = {i: (self.confusion_matrix_type[i][i] / self.confusion_matrix_type[i].sum()).item() for i in range(self.num_classes) if self.confusion_matrix_type[i].sum() > 0}
        # topology_correct_ratios = {i: sum(getattr(self, f"topology_matches{i}")) / len(getattr(self, f"topology_matches{i}")) for i in range(self.num_classes) if len(getattr(self, f"topology_matches{i}")) > 0}
        topology_correct_ratios  = {i: (getattr(self, f"topology_matches{i}") / (getattr(self, f"topology_matches{i}") + getattr(self, f"topology_mismatches{i}"))).item() for i in range(self.num_classes) if getattr(self, f"topology_matches{i}") + getattr(self, f"topology_mismatches{i}") > 0}

        for i in range(self.num_classes):
            metrics[f"{self.class_names[i]}_type_correct_ratio"] = type_correct_ratios.get(i, 0)
            metrics[f"{self.class_names[i]}_topology_correct_ratio"] = topology_correct_ratios.get(i, 0)
        
        # macro-averaged metrics
        metrics["type_correct_ratio"] = sum(type_correct_ratios.values()) / (len(type_correct_ratios) + 1e-12)
        metrics["topology_correct_ratio"] = sum(topology_correct_ratios.values()) / (len(topology_correct_ratios) + 1e-12)

        # NOTE we have to return just 1 dict here for the api to work correctly
        return metrics#, self.confusion_matrix_type.cpu().numpy()

    def compute_recalls(self):
        """Additional convenience function to get the recalls."""
        recalls = {}
        for i in range(self.num_classes):
            recalls[f"{self.class_names[i]}_type_recall"] = (self.confusion_matrix_type[i, i] / self.confusion_matrix_type[i].sum()).item()
        return recalls

    def compute_precisions(self):
        """Additional convenience function to get the precisions."""
        precisions = {}
        for i in range(self.num_classes):
            precisions[f"{self.class_names[i]}_type_precision"] = (self.confusion_matrix_type[i, i] / self.confusion_matrix_type[:, i].sum()).item()
        return precisions

    



class OneVsAllMatthewsCorrCoef(Metric):
    def __init__(self, num_classes: int, ignore_index: int =None, class_names: Dict[int, str] = None, skip_non_existing: bool=True, **kwargs):
        """
        Compute the Matthews correlation coefficient for each class. This is a binary MCC for each class.
        The MCC is computed as follows:
        MCC = (TP * TN - FP * FN) / sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
        For each class, we consider the class as positive and all other classes as negative.

        Parameters
        ----------
        num_classes : int
            Number of classes.
        ignore_index : int, optional
            Index to ignore, by default None
        class_names : Dict[int,str], optional
            Dictionary of class names, by default None
        skip_non_existing : bool, optional
            When computing, skip classes that have no samples, by default True
        """
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.skip_non_existing = skip_non_existing

        if class_names is not None:
            self.class_names = class_names
        else:
            self.class_names = {i:i for i in range(num_classes)}

        # each of the classes needs a binary MCC.
        for i in range(num_classes):
            self.add_state(f"confusion_matrix_{i}", default=torch.zeros((2, 2)), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:

        # if preds is float, we need to get preds from probs/logits.
        if preds.dtype == torch.float32 or preds.dtype == torch.float16:
            preds = torch.argmax(preds, dim=1)

        mask = target != self.ignore_index
        # no-op if none of the inputs are valid
        if mask.sum() == 0:
            return
        
        preds = preds[mask]
        target = target[mask]
        for i in range(self.num_classes):
            getattr(self, f"confusion_matrix_{i}")[0, 0] += torch.sum((preds == i) & (target == i))
            getattr(self, f"confusion_matrix_{i}")[0, 1] += torch.sum((preds == i) & (target != i))
            getattr(self, f"confusion_matrix_{i}")[1, 0] += torch.sum((preds != i) & (target == i))
            getattr(self, f"confusion_matrix_{i}")[1, 1] += torch.sum((preds != i) & (target != i))

    def compute(self):
        mccs = {}
        for i in range(self.num_classes):
            # skip if no samples with the class as their true label
            if self.skip_non_existing and getattr(self, f"confusion_matrix_{i}")[0, 0] + getattr(self, f"confusion_matrix_{i}")[1, 0] == 0:
                continue
            tp = getattr(self, f"confusion_matrix_{i}")[0, 0]
            tn = getattr(self, f"confusion_matrix_{i}")[1, 1]
            fp = getattr(self, f"confusion_matrix_{i}")[0, 1]
            fn = getattr(self, f"confusion_matrix_{i}")[1, 0]
            mcc = (tp * tn - fp * fn) / torch.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) + 1e-12)
            mccs[f"class_{self.class_names[i]}_mcc"] = mcc.item()

            mccs['macro_average_mcc'] = sum(mccs.values()) / len(mccs)
        return mccs


# ['M+R', 'M+F', 'M']]
class LossPerType(Metric):
    def __init__(self, num_classes: int, unknown_token: int =None, class_names: Dict[int, str] = None, class_names_to_merge:List[List[str]] = None, **kwargs):
        """
        A convenience class to track the loss per class, instead of batch averages.

        Parameters
        ----------
        num_classes : int
            Number of classes.
        unknown_token : int, optional
            Index to ignore, by default None
        class_names : Dict[int,str], optional
            Dictionary of class names, by default None
        """

        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.unknown_token = unknown_token
        self.class_names_to_merge = class_names_to_merge or []
        
        # Handle merged class names
        self.class_name_to_group = {}
        if class_names is not None:
            self.class_names = class_names
        else:
            self.class_names = {i: i for i in range(num_classes)}
        
        # Map classes to merged groups
        merged_classes = set()
        for merge_group in self.class_names_to_merge:
            merged_name = "/".join(merge_group)
            for name in merge_group:
                idx = [k for k, v in self.class_names.items() if v == name]
                if idx:
                    self.class_name_to_group[idx[0]] = merged_name
                    merged_classes.add(name)
        
        # Initialize states only for independent classes and merged groups
        self.tracked_classes = set(self.class_names.values()) - merged_classes
        for group in self.class_names_to_merge:
            self.tracked_classes.add("/".join(group))
        
        for class_name in self.tracked_classes:
            self.add_state(f"loss_{class_name}", default=torch.tensor(0.0), dist_reduce_fx="sum")
            self.add_state(f"count_{class_name}", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, loss: torch.Tensor, types: torch.Tensor) -> None:
            
            mask = types != self.unknown_token
            # no-op if none of the inputs are valid
            if mask.sum() == 0:
                return
            loss = loss[mask]
            types = types[mask]
            for i in range(self.num_classes):
                group_name = self.class_name_to_group.get(i, self.class_names[i])

                new_loss = getattr(self, f"loss_{group_name}") + torch.sum(loss[types == i])
                new_count = getattr(self, f"count_{group_name}") + torch.sum(types == i)
                setattr(self, f"loss_{group_name}", new_loss)
                setattr(self, f"count_{group_name}", new_count)

    def compute(self):
        losses = {}
        for class_name in self.tracked_classes:
            losses[f"class_{class_name}_loss"] = (getattr(self, f"loss_{class_name}") / (getattr(self, f"count_{class_name}") + 1e-12)).item()

        losses['macro_average_loss'] = sum(losses.values()) / len(losses)

        return losses
    
class MultiLabelMatthewsCorrCoef(Metric):
    def __init__(self, num_classes: int, ignore_all_zero: bool = True, class_names: Dict[int, str] = None, skip_non_existing: bool=True, threshold: float=0.5, **kwargs):
        """
        Compute the Matthews correlation coefficient for each class. This is a binary MCC for each class.
        The MCC is computed as follows:
        MCC = (TP * TN - FP * FN) / sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))

        Parameters
        ----------
        num_classes : int
            Number of classes.
        ignore_all_zero : bool, optional
            Ignore samples where all classes are zero, by default True
        class_names : Dict[int,str], optional
            Dictionary of class names, by default None
        skip_non_existing : bool, optional
            When computing, skip classes that have no samples, by default True
        threshold : float, optional
            Threshold for binary classification, by default 0.5 for all classes.
        """
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.ignore_all_zero = ignore_all_zero
        self.skip_non_existing = skip_non_existing
        self.threshold = threshold


        if class_names is not None:
            self.class_names = class_names
        else:
            self.class_names = {i:i for i in range(num_classes)}

        # each of the classes needs a binary MCC.
        for i in range(num_classes):
            self.add_state(f"confusion_matrix_{i}", default=torch.zeros((2, 2)), dist_reduce_fx="sum")

        self.add_state('n_preds', default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state('n_samples', default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:

        probs = torch.sigmoid(logits) # (n, num_classes)
        preds = (probs > self.threshold).float() # (n, num_classes)

        if self.ignore_all_zero:
            mask = target.sum(dim=1) > 0
        else:
            mask = torch.ones(target.size(0), dtype=torch.bool)

        # no-op if none of the inputs are valid
        if mask.sum() == 0:
            return
        preds = preds[mask]
        target = target[mask]
        for i in range(self.num_classes):
            getattr(self, f"confusion_matrix_{i}")[0, 0] += torch.sum((preds[:, i] == 1) & (target[:, i] == 1))
            getattr(self, f"confusion_matrix_{i}")[0, 1] += torch.sum((preds[:, i] == 1) & (target[:, i] == 0))
            getattr(self, f"confusion_matrix_{i}")[1, 0] += torch.sum((preds[:, i] == 0) & (target[:, i] == 1))
            getattr(self, f"confusion_matrix_{i}")[1, 1] += torch.sum((preds[:, i] == 0) & (target[:, i] == 0))

        self.n_preds += torch.sum(preds).to(torch.long)
        self.n_samples += target.size(0)

    def compute(self):
        mccs = {}
        for i in range(self.num_classes):
            # skip if no samples with the class as their true label
            if self.skip_non_existing and getattr(self, f"confusion_matrix_{i}")[0, 0] + getattr(self, f"confusion_matrix_{i}")[1, 0] == 0:
                continue
            tp = getattr(self, f"confusion_matrix_{i}")[0, 0]
            tn = getattr(self, f"confusion_matrix_{i}")[1, 1]
            fp = getattr(self, f"confusion_matrix_{i}")[0, 1]
            fn = getattr(self, f"confusion_matrix_{i}")[1, 0]
            mcc = (tp * tn - fp * fn) / torch.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) + 1e-12)
            mccs[f"class_{self.class_names[i]}_mcc"] = mcc.item()

            mccs['macro_average_mcc'] = sum(mccs.values()) / len(mccs)

            mccs['average_num_preds'] = self.n_preds / self.n_samples
        return mccs

