"""
A container class to hold the CRF config.
"""
from typing import List, Tuple, Dict, Any, Union
import numpy as np
import torch
from abc import ABC, abstractmethod

class CRFConfig(ABC):

    def __init__(self):
        self.label_to_int: Dict[str, int] = None
        self.crf_states: Dict[str, int] = None
        self.allowed_start_states: List[int] = None
        self.allowed_end_states: List[int] = None
        self.allowed_state_transitions: List[Tuple[int, int]] = None
        self.use_start_end_transitions: bool = None

        self.num_emissions = len(self.label_to_int)

        self._validate()

    def _validate(self):
        """
        Validate that the CRF config is valid.
        """
        # validate that ints are unique
        assert len(set(self.label_to_int.values())) == len(self.label_to_int.values())

    @abstractmethod
    def convert_crf_states_to_labels(self, labels: np.ndarray) -> np.ndarray:
        """
        Convert CRF states back to simple labels.
        
        Parameters
        ----------
        labels: np.ndarray
            A 1D array of CRF state integers.

        Returns
        -------
        np.ndarray
            A 1D array of simple label integers.
        """
        raise NotImplementedError
    

    @abstractmethod
    def get_sequence_type_from_labels(self, labels: Union[np.ndarray, List[int]]) -> int:
        """
        Infer the sequence type from the label sequence.

        Parameters
        ----------
        labels: Union[np.ndarray, List[int]]
            A list of labels.

        Returns
        -------
        int
            The sequence type.
        """
        raise NotImplementedError
    
    @abstractmethod
    def get_label_array(self, topology_str: str) -> np.ndarray:
        """
        Converts string into a numpy array of integers that represent the labels.
        We use this for metrics.
        """

        raise NotImplementedError

    @abstractmethod
    def get_multi_tag_label_matrix(self, topology_string: str, relax: int = 0, relax_globular: bool = False, alphafold_u_mode: bool = False) -> np.ndarray:
        """
        Get a matrix of shape (len(topology_str), len(self.crf_states)) that has a 1 in each position
        where the topology string allows for a segment position of the corresponding type. 

        Parameters
        ----------
        topology_str : str
            A string that denotes the topology.
        relax : int, optional
            If >0, we "relax" the positions of annotated segments by this amount. This means that we allow the segment to start
            relax positions earlier, and end relax positions later. This can be used if the segment label is not considered to be 
            perfectly accurate, by default 0
        relax_globular : bool, optional
            If True, globular/non-membrane proteins are "relaxed" in the sense that we leave it to the model to decide which of the
            non-membrane states to use for the whole sequence, by default False.
        alphafold_u_mode : bool, optional
            If True, we apply special handling for U regions. Used for AlphaFold samples.
        
        Returns
        -------
        np.ndarray
            A matrix of shape (len(topology_str), len(self.crf_states)) that has a 1 in each position
            where the topology string allows for a segment position of the corresponding type.
        """
        raise NotImplementedError
    
    @abstractmethod
    def tile_emissions(self, emissions: torch.tensor) -> torch.tensor:
        """
        Broadcast type emissions to all related labels.

        Parameters
        ----------
        emissions : torch.tensor
            A tensor of shape (batch_size, seq_len, any).

        Returns
        -------
        torch.tensor
            A tensor of shape (batch_size, seq_len, num_emissions).
        """
        raise NotImplementedError
    

    @staticmethod
    def _get_unique_consecutive_segments(x: List[Any]) -> Tuple[List[Any], List[int], List[int]]:
        '''
        Get repeated segments of same values together with their start and end.
        NOTE the returned end is meant for indexing as [:end] .
        '''
        from itertools import groupby
        values = []
        starts = []
        ends = []

        pos = 0
        for k,g in groupby(x):
            values.append(k)
            starts.append(pos)
            length = sum(1 for _ in g)
            ends.append(pos+length)
            pos += length

        return values, starts, ends