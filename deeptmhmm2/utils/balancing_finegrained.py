"""
Utils for balancing batches. Explicitly control budget per experimental class.
"""
import torch
import numpy as np
from torch.utils.data import BatchSampler, SubsetRandomSampler, Dataset, Sampler, WeightedRandomSampler
import torch.distributed as dist
from typing import List, Iterator
import random
from collections import Counter

class BalancedBatchSampler(BatchSampler):
    def __init__(
            self, 
            dataset, 
            experimental_batch_size=None, 
            experimental_class_budgets=None,
            alphafold_dataset=None,
            uniprot_dataset=None,
            alphafold_batch_size=None,
            alphafold_class_budgets=None,
            uniprot_batch_size=None,
            merge_groups= {'M/R/F': ['M+F', 'M+R', 'M+R+F'], 'M/S/T': ['M+S', 'M+T'], 'S/T': ['S', 'T']},
            gradient_accumulation_steps=1,
            seed=42,
            rebalance_tmcounts_alphafold: str= None,
            ):
        """
        Balances batches across different datasets and protein types. Performs batch sampling with predefined budgets for each class/data source. Minority classes
        are sampled with replacement until the majority class is exhausted.

        Experimental and AlphaFold data can be sampled with either:
        1. Fixed budget for all protein types (using experimental_batch_size/alphafold_batch_size) OR
        2. Custom budgets per protein type (using experimental_class_budgets/alphafold_class_budgets)
        
        UniProt data is sampled with weighted random sampling by membrane type. If alphafold_dataset and/or uniprot_dataset are not None, the datasets are meant to be combined as
        ```
        combined_dataset = torch.utils.data.ConcatDataset([experimental_dataset, alphafold_dataset, uniprot_dataset])
        ```
        before passing them (and the `BalancedBatchSampler`) to the `DataLoader`. You need to do this yourself, and ensure this order is maintained when concatenating.

        We want to use gradient accumulation to make batches processable, but still require batches to be balanced according to the budgets.
        Therefore we pass the gradient accumulation steps to the sampler, which then splits each fixed-budget batch into `gradient_accumulation_steps` smaller batches
        that are returned in sequence.

        Parameters
        ----------
        dataset : Dataset
            Dataset with the experimental data. Needs to have attribute `protein_type_labels`.
        experimental_batch_size : int, optional
            Total batch size for the experimental data. Will be divided equally among class types.
            Either this or experimental_class_budgets must be provided.
        experimental_class_budgets : dict, optional
            Dictionary mapping class names to their respective budgets.
            Either this or experimental_batch_size must be provided.
        alphafold_dataset : Dataset, optional
            Dataset with the AlphaFold data. Needs to have attribute `protein_type_labels`. If `rebalance_tmcounts_alphafold` is set, also needs to have attribute `segments_counts`.
        uniprot_dataset : Dataset, optional
            Dataset with the UniProt data. Needs to have attribute `membrane_type_labels`.
        alphafold_batch_size : int, optional
            Total batch size for the AlphaFold data. Will be divided equally among class types.
            Either this or alphafold_class_budgets must be provided if alphafold_dataset is not None.
        alphafold_class_budgets : dict, optional
            Dictionary mapping class names to their respective budgets for AlphaFold data.
            Either this or alphafold_batch_size must be provided if alphafold_dataset is not None.
        uniprot_batch_size : int, optional
            Batch size for the UniProt data.
        gradient_accumulation_steps : int, optional
            Number of gradient accumulation steps. If > 1, each batch will be returned as `gradient_accumulation_steps` smaller batches.
        seed : int, optional
            Seed for the random number generator.
        rebalance_tmcounts_alphafold : str, optional
            Whether to rebalance the AlphaFold dataset based on the number of transmembrane segments. If "inverse", we sample each number of segments
            based on the inverse of the number of samples with that number of segments. If "sqrt", we sample each number of segments based on the square 
            root of the number of samples with that number of segments.
            This is useful if our AlphaFold support dataset is imbalanced
            in terms of the number of segments. Default is False.
        """
        self.experimental_dataset = dataset
        self.alphafold_dataset = alphafold_dataset
        self.uniprot_dataset = uniprot_dataset
        self.experimental_class_indices = self._get_class_indices_prot(self.experimental_dataset, merge_groups=merge_groups)
        self.alphafold_class_indices = self._get_class_indices_prot(self.alphafold_dataset, merge_groups=merge_groups, ignore_rf=True) if self.alphafold_dataset is not None else None
        self.uniprot_indices = list(range(len(self.uniprot_dataset))) if self.uniprot_dataset is not None else None
        
        if self.uniprot_dataset is not None:
            # we also include the experimental set memtype weights here to get the counts right
            if type(self.uniprot_dataset.membrane_type_labels[0]) == int:
                # simple case, one label per sample
                labels, counts = np.unique(
                    self.uniprot_dataset.membrane_type_labels + self.experimental_dataset.membrane_type_labels,
                    return_counts=True
                    )
                weights = 1/counts
                self.uniprot_weights = [weights[labels == l][0] for l in self.uniprot_dataset.membrane_type_labels]
            elif type(self.uniprot_dataset.membrane_type_labels[0]) == list:
                labels = self.uniprot_dataset.membrane_type_labels + self.experimental_dataset.membrane_type_labels
                label_counts = Counter(label for sublist in labels for label in sublist)
                weights = {label: 1/count for label, count in label_counts.items()}

                # Assign the highest possible weight to each sequence based on the labels it carries
                sequence_weights = []
                for label_list in self.uniprot_dataset.membrane_type_labels:
                    if label_list:  # Ensure the list is not empty
                        max_weight = max(weights[label] for label in label_list)
                        sequence_weights.append(max_weight)
                    else:
                        raise ValueError("Empty membrane type label list for UniProt dataset - this should not happen. All sequences should have at least one label.")

                self.uniprot_weights = sequence_weights

            else:
                raise ValueError("Unknown membrane type label format")

        else:
            self.uniprot_weights = None
        
        # Handle experimental budgets
        if experimental_batch_size is None and experimental_class_budgets is None:
            raise ValueError("Either experimental_batch_size or experimental_class_budgets must be provided")
        
        if experimental_class_budgets is not None:
            print("Using user defined experimental class budgets.")
            # Verify all classes are in the budget dictionary
            for cls in self.experimental_class_indices.keys():
                if cls not in experimental_class_budgets:
                    raise ValueError(f"Class {cls} not found in experimental_class_budgets")
            self.experimental_budgets = experimental_class_budgets
            experimental_batch_size = sum(experimental_class_budgets.values())
        else:
            # Use original approach of dividing evenly
            num_exp_classes = len(self.experimental_class_indices)
            if experimental_batch_size % num_exp_classes != 0:
                raise ValueError(f"Experimental batch size {experimental_batch_size} must be divisible by number of experimental classes {num_exp_classes}")
            per_class_budget = experimental_batch_size // num_exp_classes
            self.experimental_budgets = {cls: per_class_budget for cls in self.experimental_class_indices.keys()}
        
        # Handle AlphaFold budgets
        if self.alphafold_dataset is not None:
            if alphafold_batch_size is None and alphafold_class_budgets is None:
                raise ValueError("Either alphafold_batch_size or alphafold_class_budgets must be provided when alphafold_dataset is not None")
            
            if alphafold_class_budgets is not None:
                # Verify all classes are in the budget dictionary
                for cls in self.alphafold_class_indices.keys():
                    if cls not in alphafold_class_budgets:
                        raise ValueError(f"Class {cls} not found in alphafold_class_budgets")
                self.alphafold_budgets = alphafold_class_budgets
                alphafold_batch_size = sum(alphafold_class_budgets.values())
            else:
                # Use original approach of dividing evenly
                num_af_classes = len(self.alphafold_class_indices)
                if alphafold_batch_size % num_af_classes != 0:
                    raise ValueError(f"AlphaFold batch size {alphafold_batch_size} must be divisible by number of AlphaFold classes {num_af_classes}")
                per_class_budget = alphafold_batch_size // num_af_classes
                self.alphafold_budgets = {cls: per_class_budget for cls in self.alphafold_class_indices.keys()}
        else:
            self.alphafold_budgets = None
            alphafold_batch_size = 0
        
        self.uniprot_budget = uniprot_batch_size if uniprot_batch_size is not None else None
        
        if rebalance_tmcounts_alphafold is not None and alphafold_dataset is not None:
            self.alphafold_weights = {}
            # compute the inverse frequency of the number of segments for each sample
            segments_counts = np.array(self.alphafold_dataset.segments_counts)
            for cls in self.alphafold_class_indices:
                class_indices = self.alphafold_class_indices[cls]
                class_counts = segments_counts[class_indices]
                num_segments, num_samples = np.unique(class_counts, return_counts=True)
                weights = 1/num_samples if rebalance_tmcounts_alphafold == "inverse" else np.sqrt(num_samples) if rebalance_tmcounts_alphafold == "sqrt" else None
                self.alphafold_weights[cls] =  [weights[num_segments == n][0] for n in class_counts]

        self.gradient_accumulation_steps = gradient_accumulation_steps
        # ensure that the batch size is divisible by the gradient accumulation steps
        total_batch_size = experimental_batch_size + alphafold_batch_size + (uniprot_batch_size if uniprot_batch_size is not None else 0)
        if total_batch_size % self.gradient_accumulation_steps != 0:
            raise ValueError(f"Total batch size {total_batch_size} must be divisible by gradient accumulation steps {self.gradient_accumulation_steps}")
        self.subbatch_size = total_batch_size // self.gradient_accumulation_steps

        self.seed = seed
        self.rng = random.Random(self.seed)

        self.experimental_iterators = self.get_random_iterator_dict(self.experimental_class_indices)

        if rebalance_tmcounts_alphafold and self.alphafold_dataset is not None:
            # just do random sampling with replacement based on the segment-count weights computed before.
            self.random_sampling_alphafold = True
        else:
            # iterate each group to the end.
            self.alphafold_iterators = self.get_random_iterator_dict(self.alphafold_class_indices) if self.alphafold_class_indices is not None else None
            self.random_sampling_alphafold = False
        # for mem we just do plain random equal frequency sampling with replacement.

        # count how many batches we have in total, based on the class with the largest number of samples divided by its budget
        need_batches = max([len(indices)//self.experimental_budgets[cls] for cls, indices in self.experimental_class_indices.items()])
        # how many subbatches do we need because of the gradient accumulation
        self.num_samples = need_batches * self.gradient_accumulation_steps

        # set offsets for the different datasets
        self.alphafold_offset = len(self.experimental_dataset)
        self.uniprot_offset = self.alphafold_offset + len(self.alphafold_dataset) if self.alphafold_dataset is not None else self.alphafold_offset

    def _get_class_indices_prot(self, dataset, merge_groups=None, ignore_rf=False):
        class_indices = {}
        for idx, class_label in enumerate(dataset.protein_type_labels):

            if class_label in ['M+F', 'M+R', 'M+R+F'] and ignore_rf:
                class_label = 'M'
            if merge_groups:
                for group_name, members in merge_groups.items():
                    if class_label in members:
                        class_label = group_name
                        break
            
            if class_label not in class_indices:
                class_indices[class_label] = []
            class_indices[class_label].append(idx)
        return class_indices
    
    def _uniprot_weighted_random_sampling(self):
        return self.rng.choices(self.uniprot_indices, weights=self.uniprot_weights, k=self.uniprot_budget)
    
    
    def _alphafold_weighted_random_sampling(self, class_indices, class_weights, budget):
        """Helper function to sample from a class (protein type) based on another stratification variable (e.g. segment counts)"""
        return self.rng.choices(class_indices, weights=class_weights, k=budget)


    def get_random_iterator_dict(self, input_dict):
        out = {}
        for key, indices in input_dict.items():
            out[key] = iter(self.rng.sample(indices, len(indices)))

        return out
    

    def __iter__(self):
        for i in range(self.num_samples):
            batch = []
            # add experimental data
            for cls, iterator in self.experimental_iterators.items():
                budget = self.experimental_budgets[cls]
                for _ in range(budget):
                    try:
                        batch.append(next(iterator))
                    
                    # reset iterator if exhausted
                    except StopIteration:
                        self.experimental_iterators[cls] = iter(self.rng.sample(self.experimental_class_indices[cls], len(self.experimental_class_indices[cls])))
                        batch.append(next(self.experimental_iterators[cls]))

            # add AF data if present
            if self.alphafold_class_indices is not None:
                if self.random_sampling_alphafold:
                    for cls in self.alphafold_class_indices:
                        budget = self.alphafold_budgets[cls]
                        samples = self._alphafold_weighted_random_sampling(self.alphafold_class_indices[cls], self.alphafold_weights[cls], budget)
                        batch.extend([x + self.alphafold_offset for x in samples])
                else:
                    for cls, iterator in self.alphafold_iterators.items():
                        budget = self.alphafold_budgets[cls]
                        for _ in range(budget):
                            try:
                                batch.append(next(iterator) + self.alphafold_offset)
                            except StopIteration:
                                self.alphafold_iterators[cls] = iter(self.rng.sample(self.alphafold_class_indices[cls], len(self.alphafold_class_indices[cls])))
                                batch.append(next(self.alphafold_iterators[cls]) + self.alphafold_offset)

            # add mem data if present
            if self.uniprot_indices is not None:
                batch.extend([x + self.uniprot_offset for x in self._uniprot_weighted_random_sampling()])

            # Split into gradient accumulation steps
            # NOTE when using lightning, logging with gradient accumulation steps
            # is handled so that only the last subbatch is logged.
            # To get a "nice" loss curve that includes all the losses, we
            # therefore need to make sure that the final subbatch contains the experimental 
            # samples. As we added these first to batch, yield in reverse order.
            for i in range(len(batch), 0, -self.subbatch_size):
                yield batch[i-self.subbatch_size:i]

    def __len__(self):
        return self.num_samples


class DistributedBalancedBatchSampler(BalancedBatchSampler):
    def __init__(
            self, 
            dataset, 
            experimental_batch_size=None,
            experimental_class_budgets=None,
            num_replicas=None, 
            rank=None,
            alphafold_dataset=None,
            uniprot_dataset=None,
            alphafold_batch_size=None,
            alphafold_class_budgets=None,
            uniprot_batch_size=None,
            merge_groups= {'M/R/F': ['M+F', 'M+R', 'M+R+F'], 'M/S/T': ['M+S', 'M+T'], 'S/T': ['S', 'T']},
            gradient_accumulation_steps=1,
            seed=42,
            rebalance_tmcounts_alphafold: str= None,
            ):
        """
        Balances batches across different datasets and protein types. Subsets data for each replica,
        then performs batch sampling with predefined budgets for each class/data source. Minority classes
        are sampled with replacement until the majority class is exhausted.

        Experimental and AlphaFold data can be sampled with either:
        1. Fixed budget for all protein types (using experimental_batch_size/alphafold_batch_size) OR
        2. Custom budgets per protein type (using experimental_class_budgets/alphafold_class_budgets)
        
        UniProt data is sampled with weighted random sampling by membrane type. If alphafold_dataset and/or uniprot_dataset are not None, the datasets are meant to be combined as
        ```
        combined_dataset = torch.utils.data.ConcatDataset([experimental_dataset, alphafold_dataset, uniprot_dataset])
        ```
        before passing them (and the `BalancedBatchSampler`) to the `DataLoader`. You need to do this yourself, and ensure this order is maintained when concatenating.

        We want to use gradient accumulation to make batches processable, but still require batches to be balanced according to the budgets.
        Therefore we pass the gradient accumulation steps to the sampler, which then splits each fixed-budget batch into `gradient_accumulation_steps` smaller batches
        that are returned in sequence.

        Parameters
        ----------
        dataset : Dataset
            Dataset with the experimental data. Needs to have attribute `protein_type_labels`.
        experimental_batch_size : int, optional
            Total batch size for the experimental data. Will be divided equally among class types.
            Either this or experimental_class_budgets must be provided.
        experimental_class_budgets : dict, optional
            Dictionary mapping class names to their respective budgets.
            Either this or experimental_batch_size must be provided.
        num_replicas : int, optional
            Number of replicas. Will be inferred from the distributed context if not provided.
        rank : int, optional
            Rank of the current replica.  Will be inferred from the distributed context if not provided.
        alphafold_dataset : Dataset, optional
            Dataset with the AlphaFold data. Needs to have attribute `protein_type_labels`. If `rebalance_tmcounts_alphafold` is True, also needs to have attribute `segments_counts`.
        uniprot_dataset : Dataset, optional
            Dataset with the UniProt data. Needs to have attribute `membrane_type_labels`.
        alphafold_batch_size : int, optional
            Total batch size for the AlphaFold data. Will be divided equally among class types.
            Either this or alphafold_class_budgets must be provided if alphafold_dataset is not None.
        alphafold_class_budgets : dict, optional
            Dictionary mapping class names to their respective budgets for AlphaFold data.
            Either this or alphafold_batch_size must be provided if alphafold_dataset is not None.
        uniprot_batch_size : int, optional
            Batch size for the UniProt data.
        gradient_accumulation_steps : int, optional
            Number of gradient accumulation steps. If > 1, each batch will be returned as `gradient_accumulation_steps` smaller batches.
        seed : int, optional
            Seed for the random number generator.
        rebalance_tmcounts_alphafold : str, optional
            Whether to rebalance the AlphaFold dataset based on the number of transmembrane segments. If "inverse", we sample each number of segments
            based on the inverse of the number of samples with that number of segments. If "sqrt", we sample each number of segments based on the square 
            root of the number of samples with that number of segments.
        """
        super().__init__(
            dataset=dataset, 
            experimental_batch_size=experimental_batch_size,
            experimental_class_budgets=experimental_class_budgets,
            alphafold_dataset=alphafold_dataset, 
            uniprot_dataset=uniprot_dataset, 
            alphafold_batch_size=alphafold_batch_size,
            alphafold_class_budgets=alphafold_class_budgets,
            uniprot_batch_size=uniprot_batch_size, 
            merge_groups=merge_groups,
            gradient_accumulation_steps=gradient_accumulation_steps,
            seed=seed,
            rebalance_tmcounts_alphafold=rebalance_tmcounts_alphafold,
        )

        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        if rank >= num_replicas or rank < 0:
            raise ValueError(
                f"Invalid rank {rank}, rank should be in the interval [0, {num_replicas - 1}]")

        self.num_replicas = num_replicas
        self.rank = rank

        # subset to current rank
        for class_label in self.experimental_class_indices:
            indices = self.experimental_class_indices[class_label]
            indices = indices[self.rank:len(indices):self.num_replicas]
            self.experimental_class_indices[class_label] = indices
            
        if self.alphafold_class_indices is not None:
            for class_label in self.alphafold_class_indices:
                indices = self.alphafold_class_indices[class_label]
                indices = indices[self.rank:len(indices):self.num_replicas]
                self.alphafold_class_indices[class_label] = indices
                
        if self.uniprot_indices is not None:
            self.uniprot_indices = self.uniprot_indices[self.rank:len(self.uniprot_indices):self.num_replicas]
            self.uniprot_weights = self.uniprot_weights[self.rank:len(self.uniprot_weights):self.num_replicas]

        if rebalance_tmcounts_alphafold and alphafold_dataset is not None:
            self.alphafold_weights = {k: v[self.rank:len(v):self.num_replicas] for k, v in self.alphafold_weights.items()}

        self.epoch = 0
        self.rng = random.Random(self.epoch)

        self.experimental_iterators = self.get_random_iterator_dict(self.experimental_class_indices)
        if rebalance_tmcounts_alphafold and alphafold_dataset is not None:
            self.random_sampling_alphafold = True
        else:
            self.alphafold_iterators = self.get_random_iterator_dict(self.alphafold_class_indices) if self.alphafold_class_indices is not None else None
            self.random_sampling_alphafold = False

        # count how many batches we have in total, based on the class with the largest number of samples divided by its budget
        if self.experimental_class_indices:
            need_batches = max([len(indices)//self.experimental_budgets[cls] for cls, indices in self.experimental_class_indices.items() if len(indices) > 0])
            # how many subbatches do we need because of the gradient accumulation
            self.num_samples = need_batches * self.gradient_accumulation_steps
        else:
            self.num_samples = 0

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.rng = random.Random(self.epoch)