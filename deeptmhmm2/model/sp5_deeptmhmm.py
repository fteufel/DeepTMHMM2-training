"""
This is largely based on the DeepTMHMM model architecture.
It additionally uses convolutions like SignalP5.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, List, Optional

from ..utils.crf_config.base import CRFConfig
from .attention_pooling import AttentionPoolingModel
from .multi_tag_crf import CRF


class SP5DeepTMHMM(nn.Module):
    def __init__(self,
                 embedding_size: int,
                 lstm_hidden_size: int,
                 clf_hidden_size: int,
                 dropout_em: float,
                 dropout_attn: float,
                 dropout_conv1: float,
                 dropout_conv2: float,
                 crf_config: CRFConfig,
                 num_membrane_classes: int,
                 membrane_head_inputs: str = 'embedding',
                 n_filters = 512,
                 filter_size_in = 3,
                 filter_size_out = 5,
                 ):
        """
        Parameters
        ----------
        embedding_size : int
            Size of the input embeddings.
        lstm_hidden_size : int
            Size of the LSTM hidden layer.
        clf_hidden_size : int
            Size of the classifier hidden layer.
        dropout_em : float
            Dropout probability of the emissions (lstm output)
        dropout_attn : float
            Dropout probability of the attention pooling input for
            the membrane type classifier.
        dropout_conv1: float
            Dropout probability of the first convolutional layer.
        dropout_conv2: float
            Dropout probability of the second convolutional layer.
        crf_config : CRFConfig
            Configuration for the CRF.
        num_membrane_classes : int
            Number of membrane types.
        membrane_head_inputs : str, optional
            Inputs for the membrane type classifier. Can be 'embedding', 'lstm' or 'both'.
            By default 'embedding'.
        n_filters : int, optional
            Number of filters for the convolutional layers, by default 32.
        filter_size_in : int, optional
            Filter size for the first convolutional layer, by default 3.
        filter_size_out : int, optional
            Filter size for the second convolutional layer, by default 5.
        """
        super(SP5DeepTMHMM, self).__init__()

        # configure NN

        # initialize model variables
        num_tags = len(crf_config.crf_states)
        self.embedding_size = embedding_size
        self.lstm_hidden_size = lstm_hidden_size
        self.clf_hidden_size = clf_hidden_size

        if self.lstm_hidden_size % 2 != 0:
            raise ValueError(f"lstm_hidden_size must be divisible by 2 (bidirectional LSTM), got {self.lstm_hidden_size}")

        self.conv1 = nn.Conv1d(in_channels=embedding_size, out_channels=n_filters,
                            kernel_size=filter_size_in, stride=1, padding=filter_size_in // 2)  # in:20, out=32
        self.bi_lstm = nn.LSTM(n_filters,
                               self.lstm_hidden_size//2,
                               num_layers=1,
                               bidirectional=True,
                               batch_first=True)
        self.conv2 = nn.Conv1d(in_channels=self.lstm_hidden_size, out_channels=n_filters * 2, kernel_size=filter_size_out,
                            stride=1, padding=filter_size_out // 2)  # (128,64)


        self.input_dropout = nn.Dropout(p=dropout_em)
        self.conv1_dropout = nn.Dropout(p=dropout_conv1)
        self.conv2_dropout = nn.Dropout(p=dropout_conv2)

        self.hidden_to_labels = nn.Linear(self.lstm_hidden_size, crf_config.num_emissions)


        # configure CRF - predicting topology.
        self.allowed_transitions = crf_config.allowed_state_transitions
        self.allowed_start_states = crf_config.allowed_start_states
        self.allowed_end_states = crf_config.allowed_end_states

        self.crf = CRF(
            num_tags, 
            batch_first = True,
            init_weight = 0.1, 
            allowed_transitions = crf_config.allowed_state_transitions, 
            allowed_start = crf_config.allowed_start_states, 
            allowed_end = crf_config.allowed_end_states,
            include_start_end_transitions = crf_config.use_start_end_transitions,
            constrain_every = True)
        
        self.simplify_labels = crf_config.convert_crf_states_to_labels_batch
        self.infer_types_from_topologies = crf_config.get_sequence_type_from_labels_batch
        self._tile_emissions = crf_config.tile_emissions


        if membrane_head_inputs == 'lstm':
            membrane_input_size = self.lstm_hidden_size
        elif membrane_head_inputs == 'embedding':
            membrane_input_size = self.embedding_size
        elif membrane_head_inputs == 'both':
            membrane_input_size = self.lstm_hidden_size + self.embedding_size
        else:
            raise ValueError(f"Invalid membrane_head_inputs: {membrane_head_inputs}")

        # configure attention pooling - predicting membrane type.
        self.membrane_type_model = AttentionPoolingModel(
            input_dim = membrane_input_size,
            mlp_dim = self.clf_hidden_size,
            output_dim = num_membrane_classes,
            dropout = dropout_attn,
        )
        self.membrane_head_inputs = membrane_head_inputs

        self.flatten_parameters()


    def flatten_parameters(self):
        self.bi_lstm.flatten_parameters()


    def _get_network_emissions(self, embeddings, mask, return_lstm_out: bool = False):
        """Run LSTM and broadcast emissions.

        Parameters
        ----------
        embeddings : torch.Tensor
            Embeddings of the input sequences.
        mask : torch.Tensor
            Mask of the input sequences indicating which positions are valid.
        return_lstm_out : bool, optional
            Whether to return the LSTM output, by default False.

        Returns
        -------
        torch.Tensor
            Emissions of the CRF.
        torch.Tensor, optional
            LSTM output. Only if return_lstm_out is True.
        """
        x = embeddings
        x = self.input_dropout(x)
        x = nn.functional.relu(self.conv1(x.permute(0, 2, 1))).permute(0, 2, 1)
        x = self.conv1_dropout(x)
        packed_embeddings = nn.utils.rnn.pack_padded_sequence(x, mask.sum(dim=1).cpu(), batch_first=True, enforce_sorted=False)
        bi_lstm_out_packed, _ = self.bi_lstm(packed_embeddings)
        bi_lstm_out, _ = nn.utils.rnn.pad_packed_sequence(bi_lstm_out_packed, batch_first=True)
        x = nn.functional.relu(self.conv2(bi_lstm_out.permute(0, 2, 1))).permute(0, 2, 1)

        bi_lstm_out = self.conv2_dropout(bi_lstm_out)
        emissions = self.hidden_to_labels(bi_lstm_out)
        emissions = self._tile_emissions(emissions)

        if return_lstm_out:
            return emissions, bi_lstm_out
        else:
            return emissions


    def forward(
            self, 
            embeddings: torch.Tensor, 
            mask: torch.Tensor, 
            labels: torch.Tensor = None, 
            membrane_type_labels: torch.Tensor = None, 
            compute_marginals: bool = False,
            return_emissions: bool = False,
            ) -> Tuple[List[np.ndarray], List[int], torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Forward pass of the model. We return losses in un-reduced form to allow for tracking of losses per class.

        Parameters
        ----------
        embeddings : torch.Tensor
            Embeddings of the input sequences.
        mask : torch.Tensor
            Mask of the input sequences indicating which positions are valid.
        labels : torch.Tensor, optional
            Labels of the input sequences, by default None. If provided, the loss will be computed.
            Must be provided if type_labels are provided.
        membrane_type_labels : torch.Tensor, optional
            Labels of the membrane types, by default None. If provided, the loss will be computed.
            Must be provided if labels are provided.
        compute_marginals : bool, optional
            Whether to compute the marginal probabilities, by default False.

        Returns
        -------
        List[List[int]]
            Predicted residue labels. Simplified, i.e. converted to the original label space.
        List[int]
            Predicted protein type labels. Inferred from the predicted residue labels.
        torch.Tensor
            Predicted membrane type probabilities.
        Optional[torch.Tensor]
            Loss of the CRF. Only if labels are provided. Shape: (batch_size,)
        Optional[torch.Tensor]
            Loss of the membrane type classifier. Only if type_labels are provided. Shape: (batch_size,)
        Optional[torch.Tensor]
            Marginal probabilities. Only if compute_marginals is True.
        """

        emissions, bi_lstm_out = self._get_network_emissions(embeddings, mask, return_lstm_out=True)

        # These outputs are for performance, not for training
        with torch.no_grad():
            paths = self.crf.decode(emissions, mask.byte()) # List[List[int]]
            simple_paths = self.simplify_labels(paths)

            prot_type_preds = self.infer_types_from_topologies(simple_paths)

        if self.membrane_head_inputs == 'embedding':
            mem_type_probs = self.membrane_type_model(embeddings, mask)
        elif self.membrane_head_inputs == 'lstm':
            mem_type_probs = self.membrane_type_model(bi_lstm_out, mask)
        elif self.membrane_head_inputs == 'both':
            # concatenate embeddings and lstm output along feature dimension
            emb_lstm = torch.cat([embeddings, bi_lstm_out], dim=-1)
            mem_type_probs = self.membrane_type_model(emb_lstm, mask)
        else:
            raise ValueError(f"Invalid membrane_head_inputs: {self.membrane_head_inputs}")

        outs = (simple_paths, paths, prot_type_preds, mem_type_probs)

        if labels is not None:
            # save some memory - exclude samples without any labels (=uniprot)
            selection = ~(labels==0).all(dim=(1,2)) # all 
            emissions = emissions[selection]
            labels = labels[selection]
            mask = mask[selection]
            if len(labels) > 0:
                loss_crf = self.crf(emissions, tag_bitmap=labels, mask=mask, reduction='none') * -1
            else:
                loss_crf = torch.zeros_like(labels) # if we just return an empty tensor, we get a logging problem.

            # handle multiclass and multi-label classification
            if membrane_type_labels.dim() == 1:
                loss_clf = nn.functional.cross_entropy(mem_type_probs, membrane_type_labels, reduction='none', ignore_index=-1)
            elif membrane_type_labels.dim() == 2:
                # exclude samples without any labels
                mem_type_probs_flat = mem_type_probs[membrane_type_labels.sum(dim=-1) > 0].flatten()
                membrane_type_labels_flat = membrane_type_labels[membrane_type_labels.sum(dim=-1) > 0].flatten()
                
                loss_clf = nn.functional.binary_cross_entropy_with_logits(
                    mem_type_probs_flat,
                    membrane_type_labels_flat,
                    reduction='none')
            outs = outs + (loss_crf, loss_clf)
            if loss_crf.sum() > 1000000:
                
                for i in range(labels.size(0)):
                    print(f'Sample {i} has loss {self.crf(emissions[[i]], tag_bitmap=labels[[i]], mask=mask[[i]]).item()}')

                self.check_label_against_crf(labels, mask)

        if compute_marginals:
            marginals = self.crf.compute_marginal_probabilities(emissions, mask, truncate=False)
            marginals_viterbi = self.crf.posterior_viterbi(marginals, mask)
            simple_marginal_paths = self.simplify_labels(marginals_viterbi)
            outs = outs + (marginals, marginals_viterbi, simple_marginal_paths)

        if return_emissions:
            outs = outs + (emissions,)

        return outs

    def check_label_against_crf(self, labels: torch.Tensor, mask: torch.Tensor):
        """
        Check if the labels are valid according to the CRF.

        Parameters
        ----------
        labels : torch.Tensor
            Labels to check.

        Returns
        -------
        bool
            Whether the labels are valid.
        """
        for i in range(labels.size(0)):

            is_ok = True
            label = labels[i][mask[i]==1]
            # get states from multihot matrix
            position, state = torch.where(label==1)

            # case 1 - no ambiguous positions
            if len(position) == label.shape[0]:
                # iterate label, check if every transition is in CRF
                for j in range(1, len(state)):
                    if (state[j-1], state[j]) not in self.allowed_transitions:
                        print(f"Sample {i} invalid transition: {state[j-1]} -> {state[j]}")
                        is_ok = False
            else:
                for pos in torch.unique(position):
                    if pos == 0:
                        continue
                    states = state[position==pos]
                    previous_states = state[position==pos-1]
                    # we need at least 1 valid transition from previous state to current state
                    valid_transition = False
                    for s_now in states:
                        for s_prev in previous_states:
                            if (s_prev.item(), s_now.item()) in self.allowed_transitions:
                                valid_transition = True
                                break
                        if valid_transition:
                            break
                    if not valid_transition:
                        print(f"Sample {i} no valid transition at pos {pos}: {previous_states.cpu().numpy().tolist()} -> {states.cpu().numpy().tolist()}")
                        is_ok = False


            if is_ok:
                print(f"Sample {i} is OK")