import os
from hashlib import md5
from typing import Dict, Iterable, List, Tuple, Union
import json

import numpy as np
import pandas as pd
import torch

from .crf_config.base import CRFConfig

from tqdm.auto import tqdm


def parse_threeline_fasta(filepath: str) -> Tuple[List[str], List[str], List[str]]:
    """Parse a 3-line (>header, sequence, labels) fasta file.

    Parameters
    ----------
    filepath : str
        The path to the fasta file.

    Returns
    -------
    Tuple[List[str], List[str], List[str]]
        The identifiers, sequences and labels.
    """

    with open(filepath, 'r') as f:
        lines = f.read().splitlines()
        identifiers = lines[::3]
        sequences = lines[1::3]
        labels = lines[2::3]

    return identifiers, sequences, labels

def parse_twoline_fasta(filepath: str) -> Tuple[List[str], List[str]]:
    """Parse a 2-line (>header, sequence) fasta file.

    Parameters
    ----------
    filepath : str
        The path to the fasta file.

    Returns
    -------
    Tuple[List[str], List[str]]
        The identifiers and sequences.
    """

    with open(filepath, 'r') as f:
        lines = f.read().splitlines()
        identifiers = lines[::2]
        sequences = lines[1::2]

    return identifiers, sequences


def infer_protein_type(x):
    """Infer the type from the label string. We mainly use
    this for alphafold-mapped data. Curated data already has a type annotated.

    Parameters
    ----------
    x : str
        The label string.

    Returns
    -------
    str
        The inferred type. (B, M, M+R, M+F, M+R+F)

    Raises
    ------
    NotImplementedError
        If the type is not recognized.
    """
    if 'B' in x:
        return 'B'
    elif 'R' in x and 'F' in x and 'M' in x:
        return 'M+R+F'
    elif 'R' in x and 'M' in x:
        return 'M+R'
    elif 'F' in x and 'M' in x:
        return 'M+F'
    elif 'M' in x:
        return 'M'
    else:
        raise NotImplementedError(f'Unknown type for {x}')


def filter_transit_peptides(df: pd.DataFrame) -> pd.DataFrame:
    """Removes T samples and relaces TM TPs with U."""
    df = df.copy()
    df = df.loc[df['protein_type'] != 'T']
    for idx, row in df.loc[df['protein_type'] == 'M+T'].iterrows():
        if 'M' in row['label'] and 'R' in row['label'] and 'F' in row['label']:
            df.at[idx, 'protein_type'] = 'M+R+F'
        elif 'M' in row['label'] and 'R' in row['label']:
            df.at[idx, 'protein_type'] = 'M+R'
        elif 'M' in row['label'] and 'F' in row['label']:
            df.at[idx, 'protein_type'] = 'M+F'
        else:
            df.at[idx, 'protein_type'] = 'M'

        df.at[idx, 'label'] = row['label'].replace('>', 'U')
    
    
    return df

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


def prepare_data(
        data_dir: str, 
        split_file: str, 
        test_idx: Union[int, Iterable[int]], 
        valid_idx: Union[int, Iterable[int]],
        membrane_type_json: str = None,
        max_train_len: int = None,
        max_eval_len: int = 5000,
        filter_transit_peptides: bool = False,
        ) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str], List[str], List[str], List[str]]:
    """
    Load a collection of 3-line fasta files and split them into train, validation and test sets.

    Parameters
    ----------
    data_dir : str
        The directory where the fasta files are stored. Fasta files are expected to end in `.3line.fasta`.
    split_file : str
        The csv file that contains the assignment into folds. Sequence IDs that are not in the split file are ignored,
        even if they are present in the data_dir.
        The file needs to include the columns `ID` (str) and `fold` (int).
    test_idx : Union[int, Iterable[int]]
        The index of the test fold, or a list of indices of the test folds.
    valid_idx : Union[int, Iterable[int]]
        The index of the validation fold, or a list of indices of the validation folds.
    membrane_type_json : str (optional)
        The file that contains the membrane type labels. If not None, the membrane type labels are loaded from this file.
        We provide multilabel membrane type labels. JSON format is expected.
    max_train_len : int
        The maximum sequence length for the training set. If not None, sequences longer than this are excluded from the training set.
    filter_transit_peptides : bool
        Whether to filter transit peptides from the data. Transit peptides are sequences that are annotated with a `>` in the topology.
        Soluble proteins with TPs will be removed, membrane proteins will have their TP replaced with U.

    Returns
    -------
    List[str]
        The sequences of the training set.
    List[str]
        The type labels of the training set.
    List[str]
        The topology labels of the training set.
    List[str]
        The sequences of the validation set.
    List[str]
        The type labels of the validation set.
    List[str]
        The topology labels of the validation set.
    List[str]
        The sequences of the test set.
    List[str]
        The type labels of the test set.
    List[str]
        The topology labels of the test set.
    """

    # load the split file
    split_df = pd.read_csv(split_file)

    # load the fasta files
    all_identifiers = []
    all_sequences = []
    all_labels = []
    for filename in os.listdir(data_dir):
        if filename.endswith(".3line.fasta"):
            identifiers, sequences, labels = parse_threeline_fasta(os.path.join(data_dir, filename))
            for i, s, l in zip(identifiers, sequences, labels):
                assert len(s) == len(l), f'Length mismatch in {i}'
            all_identifiers.extend(identifiers)
            all_sequences.extend(sequences)
            all_labels.extend(labels)

    # build a dataframe
    df = pd.DataFrame({'identifier': all_identifiers, 'sequence': all_sequences, 'label': all_labels})
    
    # get ID and type from headers
    df['ID'] = df['identifier'].str.split('|').str[0].str[1:] # cut ">"
    df['protein_type'] = df['identifier'].str.split('|').str[1]

    if membrane_type_json is not None:
        print(f'Loading membrane types from {membrane_type_json}, ignoring membrane type labels in fasta headers.')
        membrane_type_dict = json.load(open(membrane_type_json)) # ID: [labels]
        df['membrane_type'] = df['ID'].map(membrane_type_dict)
        # replace nans with empty list
        df['membrane_type'] = df['membrane_type'].fillna('').apply(lambda x: x if isinstance(x, list) else [])
    else:
        df['membrane_type'] = df['identifier'].str.split('|').str[2]

    print(f'Loaded {len(df)} sequences.')
    
    # merge with the split file
    df = df.merge(split_df, right_on='AC', left_on='ID', how='inner')

    print(f'After splitting: {len(df)} sequences.')

    if filter_transit_peptides:
        df = filter_transit_peptides(df)
        print(f'After filtering transit peptides: {len(df)} sequences.')

    # split into train, validation and test
    if isinstance(test_idx, int):
        test_idx = [test_idx]
    if isinstance(valid_idx, int):
        valid_idx = [valid_idx]

    train_df = df[df['cluster'].isin(valid_idx + test_idx) == False]
    valid_df = df[df['cluster'].isin(valid_idx)]
    test_df = df[df['cluster'].isin(test_idx)]

    if max_train_len is not None:
        train_df = train_df[train_df['sequence'].str.len() <= max_train_len]
    if max_eval_len is not None:
        valid_df = valid_df[valid_df['sequence'].str.len() <= max_eval_len]
        test_df = test_df[test_df['sequence'].str.len() <= max_eval_len]

    # convert to lists
    train_ids = train_df['ID'].tolist()
    train_sequences = train_df['sequence'].tolist()
    train_protein_type_labels = train_df['protein_type'].tolist()
    train_membrane_type_labels = train_df['membrane_type'].tolist()
    train_topology_labels = train_df['label'].tolist()

    valid_ids = valid_df['ID'].tolist()
    valid_sequences = valid_df['sequence'].tolist()
    valid_protein_type_labels = valid_df['protein_type'].tolist()
    valid_membrane_type_labels = valid_df['membrane_type'].tolist()
    valid_topology_labels = valid_df['label'].tolist()

    test_ids = test_df['ID'].tolist()
    test_sequences = test_df['sequence'].tolist()
    test_protein_type_labels = test_df['protein_type'].tolist()
    test_membrane_type_labels = test_df['membrane_type'].tolist()
    test_topology_labels = test_df['label'].tolist()

    return (
        train_ids, train_sequences, train_protein_type_labels, train_membrane_type_labels, train_topology_labels,
        valid_ids, valid_sequences, valid_protein_type_labels, valid_membrane_type_labels, valid_topology_labels,
        test_ids, test_sequences, test_protein_type_labels, test_membrane_type_labels, test_topology_labels
    )




class TMProteinDataset(torch.utils.data.Dataset):
    def __init__(
            self, 
            embeddings_dir: str, 
            sequences: List[str],
            membrane_type_labels: List[str] | List[List[str]],
            protein_type_labels: List[str],
            topology_labels: List[str],
            simplification_dict: Dict[str, str],
            membrane_type_dict: Dict[str, int],
            protein_type_dict: Dict[str, int],
            crf_config: CRFConfig,
            ids: List[str] = None,
            labels_cache_dir = None,
            dataset_id: int = None,
            relax_segments: int = 0,
            relax_globular: bool = False,
            ):
        """
        A dataset for training the CRF model.
        
        Parameters
        ----------
        embeddings_dir : str
            The directory where the embeddings are stored.
        sequences : List[str]
            The amino acid sequences.
        membrane_type_labels : List[str] | List[List[str]]
            The membrane type labels. Needs to be the same length as sequences.
            A list of strings if the membrane type classification is a multiclass problem, 
            or a list of lists if it is a multilabel problem.
        protein_type_labels: List[str].
            The protein type labels. Needs to be the same length as sequences.
        topology_labels : List[str]
            The topology labels. Needs to be the same length as sequences.
        simplification_dict : Dict[str, str]
            A dictionary that maps the topology labels to a simplified version that is modeled by the CRF.
            We assume that the topology labels are describing individual membranes, this dict allows us to
            map the individual membranes to the same "standard" 2-side membrane.
        membrane_type_dict : Dict[str, int]
            A dictionary that maps the membrane type labels to integers.
        protein_type_dict : Dict[str, int]
            A dictionary that maps the protein type labels to integers.
        crf_config : CRFConfig
            The CRF configuration. When loading the data, labels are validated with the CRF's `validate_labels` method.
        ids : List[str]
            The identifiers of the sequences. Provide optional to print when validating data format.
        labels_cache_dir : str
            The directory where the label matrices are stored. If not None, the label matrices are cached in this directory.
            Label matrices with many unknown positions can be slow to generate, so caching can speed up training.
        dataset_id : int
            The id of the dataset. If not None, the dataset id is returned with each sample. This is useful when
            multiple datasets are combined, and we need to disentangle the batch samples later.
        relax_segments: int
            By how many positions to relax the segments (=uncertainty around start/end). Default is 0.
            This is used to generate the label matrix.
        relax_globular: bool
            Whether to use globular (non-TM) relaxation. If True, we allow the model to decide which of the non-membrane
            states to use for the whole sequence. Default is False.
            
        """
        super().__init__()

        assert len(sequences) == len(membrane_type_labels)
        assert len(sequences) == len(topology_labels)

        self.embeddings_dir = embeddings_dir

        self.sequences = sequences
        self.protein_type_labels = protein_type_labels
        self.membrane_type_labels = membrane_type_labels
        self.topology_labels = topology_labels

        # this can be used for stratifying
        self.segments_counts = np.array([count_segments(l, ['M', 'B']) for l in topology_labels])

        self.num_membrane_classes = len(set(membrane_type_dict.values())) -1 if -1 in membrane_type_dict.values() else len(set(membrane_type_dict.values()))
        self.is_membrane_type_multilabel = isinstance(membrane_type_labels[0], list)

        self.simplification_dict = simplification_dict
        self.membrane_type_label_to_int = membrane_type_dict
        self.protein_type_label_to_int = protein_type_dict
        self.crf_config = crf_config
        self.labels_cache_dir = labels_cache_dir

        self.dataset_id = dataset_id
        self.relax_segments: int = relax_segments
        self.relax_globular: bool = relax_globular

        self.simple_topology_labels = []
        for i, l in enumerate(topology_labels):
            l_simple = self.simplify_topology_string(l)
            try:
                self.crf_config.validate_labels(l_simple)
            except ValueError as e:
                if ids is not None:
                    print(f'Error in sequence {ids[i]}')
                    # print(l)
                print(e)
                import ipdb; ipdb.set_trace()
                
            self.simple_topology_labels.append(l_simple)

        if ids is not None:
            self.ids=ids

        # self._check_embeddings()
        
    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        """
        Retrieves the item at the given index. Computes the
        multi-tag label matrix for the topology sequence using the CRF configuration.
        If a label matrix is already cached, it is loaded from the cache directory.
        For all-unknown sequences, no label matrix is computed, and an all-0 matrix is returned
        instead. We handle these all-0 matrices in the loss calculation, where they are explicitly
        ignored.

        Args:
            idx (int): The index of the item to retrieve.

        Returns:
            tuple: A tuple containing the following elements:
                - embeddings (torch.Tensor): The embeddings for the sequence. Shape (L, D).
                - membrane_type (int): The membrane type label.
                - protein_type (int): The protein type label.
                - label_matrix (torch.Tensor): The label matrix for training. Shape (L, C).
                - label_simple (torch.Tensor): The simple label sequence for computing performance. Shape (L,).
                - mask (torch.Tensor): The mask for the embeddings. Shape (L,).
                - dataset_id (int): The dataset id. Only returned if `self.dataset_id` is not `None`.

        Raises:
            FileNotFoundError: If the sequence hash for the given sequence is not found in the embeddings directory.
        """
        # 1. convert
        topology_str = self.topology_labels[idx]
        topo_hash = md5(topology_str.encode()).digest().hex()
        sequence = self.sequences[idx]
        seq_hash = md5(sequence.encode()).digest().hex()

        simple_topology_str = self.simple_topology_labels[idx]

        # shortcut for uniprot no-topology samples.
        if set(simple_topology_str) == {'U'}:
            label_matrix = np.zeros((len(simple_topology_str), len(self.crf_config.crf_states)))

        # the label matrix for training.
        elif self.labels_cache_dir is not None:
            if os.path.isfile(f'{self.labels_cache_dir}/{topo_hash}.pt'):
                try:
                    label_matrix = torch.load(f'{self.labels_cache_dir}/{topo_hash}.pt', weights_only=False)
                except:
                    label_matrix = self.crf_config.get_multi_tag_label_matrix(simple_topology_str, relax=self.relax_segments, relax_globular=self.relax_globular, alphafold_u_mode=self.dataset_id == 1)
                    torch.save(label_matrix, f'{self.labels_cache_dir}/{topo_hash}.pt')
            else:
                label_matrix = self.crf_config.get_multi_tag_label_matrix(simple_topology_str, relax=self.relax_segments, relax_globular=self.relax_globular, alphafold_u_mode=self.dataset_id == 1)
                torch.save(label_matrix, f'{self.labels_cache_dir}/{topo_hash}.pt')
        else:
            label_matrix = self.crf_config.get_multi_tag_label_matrix(simple_topology_str, relax=self.relax_segments, relax_globular=self.relax_globular, alphafold_u_mode=self.dataset_id == 1)

        # the simple label sequence for computing performance.
        label_simple = self.crf_config.get_label_array(simple_topology_str)

        if self.is_membrane_type_multilabel:
            # make a multihot vector
            membrane_type = torch.zeros(self.num_membrane_classes)
            for l in self.membrane_type_labels[idx]:
                label_int = self.membrane_type_label_to_int[l]
                if label_int == -1: # labels we set to ignore.
                    continue
                membrane_type[label_int] = 1
        else:
            membrane_type = self.membrane_type_label_to_int[self.membrane_type_labels[idx]]
        protein_type = self.protein_type_label_to_int[self.protein_type_labels[idx]]

        try:
            embeddings = torch.load(os.path.join(self.embeddings_dir, f'{seq_hash}.pt'), weights_only=False)
        except FileNotFoundError:
            raise FileNotFoundError(f'Could not find sequence hash {seq_hash} for {sequence[:20]}... in {self.embeddings_dir}.')

        mask = torch.from_numpy(np.ones(embeddings.shape[0]))

        assert embeddings.shape[0] == len(label_matrix), f'Length mismatch for {sequence[:20]}...'

        if self.dataset_id is not None:
            return embeddings, membrane_type, protein_type, torch.from_numpy(label_matrix), torch.from_numpy(label_simple), mask, self.dataset_id
        else:
            return embeddings, membrane_type, protein_type, torch.from_numpy(label_matrix), torch.from_numpy(label_simple), mask


    @staticmethod
    def collate_fn(batch: List[Tuple[torch.Tensor, int | torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):

        if len(batch[0]) == 7:
            embeddings, membrane_type_labels, protein_type_labels, label_matrix, label_simple, masks, dataset_ids = zip(*batch)
            embeddings = torch.nn.utils.rnn.pad_sequence(embeddings, batch_first=True)
            label_matrix = torch.nn.utils.rnn.pad_sequence(label_matrix, batch_first=True)
            label_simple = torch.nn.utils.rnn.pad_sequence(label_simple, batch_first=True)
            masks = torch.nn.utils.rnn.pad_sequence(masks, batch_first=True)
            if type(membrane_type_labels[0]) == int:
                membrane_type_labels = torch.LongTensor(membrane_type_labels) # (batch_size,)
            else:
                membrane_type_labels = torch.stack(membrane_type_labels) # (batch_size, num_classes)
            protein_type_labels = torch.LongTensor(protein_type_labels)
            dataset_ids = torch.LongTensor(dataset_ids)

            return embeddings, membrane_type_labels, protein_type_labels, label_matrix, label_simple, masks, dataset_ids
        
        else:
            embeddings, membrane_type_labels, protein_type_labels, label_matrix, label_simple, masks = zip(*batch)
            embeddings = torch.nn.utils.rnn.pad_sequence(embeddings, batch_first=True)
            label_matrix = torch.nn.utils.rnn.pad_sequence(label_matrix, batch_first=True)
            label_simple = torch.nn.utils.rnn.pad_sequence(label_simple, batch_first=True)
            masks = torch.nn.utils.rnn.pad_sequence(masks, batch_first=True)
            if type(membrane_type_labels[0]) == int:
                membrane_type_labels = torch.LongTensor(membrane_type_labels)
            else:
                membrane_type_labels = torch.stack(membrane_type_labels)
            protein_type_labels = torch.LongTensor(protein_type_labels)


            return embeddings, membrane_type_labels, protein_type_labels, label_matrix, label_simple, masks



    def simplify_topology_string(self, topology_str: str) -> str:
        """
        Simplifies the topology string by mapping the labels to the simplified version 
        using the simplification dictionary.

        Parameters
        ----------
        topology_str : str
            The topology string.

        Returns
        -------
        str
            The simplified topology string.
        """
    
        return ''.join([self.simplification_dict[x] for x in topology_str])
    


    def _check_embeddings(self, progess_bar: bool = True):
        """
        Checks if all embeddings are available.
        """
        for seq in tqdm(self.sequences, disable=not progess_bar, desc='Checking embeddings'):
            seq_hash = md5(seq.encode()).digest().hex()
            try:
                torch.load(os.path.join(self.embeddings_dir, f'{seq_hash}.pt'))
            except FileNotFoundError:
                raise FileNotFoundError(f'Could not find sequence hash {seq_hash} for {seq[:20]}... in {self.embeddings_dir}.')



