"""
Precompute embeddings for all sequences in the dataset.
"""

import hydra
from omegaconf import DictConfig
from hashlib import md5
from esm import pretrained
import torch
import os
from deeptmhmm2.utils.dataset import prepare_data
from tqdm.auto import tqdm
from typing import List

def hash_aa_string(string):
    return md5(string.encode()).digest().hex()

@hydra.main(version_base=None, config_path="../conf", config_name="config")
def run_experiment(cfg : DictConfig) -> None:

    (
        train_ids,
        train_sequences, 
        train_protein_type_labels,
        train_membrane_type_labels,
        train_topology_labels,
        valid_ids,
        valid_sequences,
        valid_protein_type_labels,
        valid_membrane_type_labels,
        valid_topology_labels,
        test_ids,
        test_sequences,
        test_protein_type_labels,
        test_membrane_type_labels,
        test_topology_labels,
    ) = prepare_data(cfg.data.fasta_dir, cfg.data.split, test_idx=cfg.data.test_idx, valid_idx=cfg.data.valid_idx)

    esm_model, esm_alphabet = pretrained.load_model_and_alphabet('esm2_t33_650M_UR50D')
    repr_layers = 33

    with torch.no_grad():
        if torch.cuda.is_available():
            esm_model = esm_model.cuda()

        batch_converter = esm_alphabet.get_batch_converter()
        
        def make_embeddings(sequences: List[str]) -> None:
            for idx, seq in enumerate(tqdm(sequences)):

                if os.path.isfile(f'{cfg.data.embeddings_dir}/{hash_aa_string(seq)}.pt'):
                    print("Already processed sequence")
                    continue
                                
                seqs = list([("seq", s) for s in [seq]])
                labels, strs, toks = batch_converter(seqs)
                repr_layers_list = [
                    (i + esm_model.num_layers + 1) % (esm_model.num_layers + 1) for i in range(repr_layers+1)
                ]

                out = None
                if torch.cuda.is_available():
                    toks = toks.to(device="cuda", non_blocking=True)

                minibatch_max_length = toks.size(1)

                tokens_list = []
                end = 0
                while end <= minibatch_max_length:
                    start = end
                    end = start + 1022
                    if end <= minibatch_max_length:
                        # we are not on the last one, so make this shorter
                        end = end - 300
                    tokens = esm_model(toks[:, start:end], repr_layers=repr_layers_list, return_contacts=False)["representations"][33]
                    tokens_list.append(tokens)

                out = torch.cat(tokens_list, dim=1).cpu()

                # set nan to zeros
                out[out!=out] = 0.0

                res = out.transpose(0,1)[1:-1] 
                seq_embedding = res[:,0]

                output_file = open(f'{cfg.data.embeddings_dir}/{hash_aa_string(seq)}.pt', 'wb')
                torch.save(seq_embedding, output_file)
                output_file.close()

        print("Starting to generate embeddings")
        make_embeddings(train_sequences)
        make_embeddings(valid_sequences)
        make_embeddings(test_sequences)

        if cfg.data.use_alphafold:
            import pandas as pd
            for f in cfg.data.alphafold_files:
                df = pd.read_csv(f)
                make_embeddings(df['tseq'].tolist())

        if cfg.data.use_uniprot:
            from deeptmhmm2.utils.dataset import parse_twoline_fasta
            import json
            for f in cfg.data.uniprot_files:
                if f.endswith('.fasta'):
                    print('Loading from fasta - multiclass')
                    h, s = parse_twoline_fasta(f)
                    headers, sequences = zip(*[(h_, s_) for h_, s_ in zip(h, s) if len(s_) <= cfg.data.max_len])
                    make_embeddings(sequences)
                elif f.endswith('.json'):
                    print('Loading from json - multilabel')
                    data = json.load(open(f))
                    seqs = []
                    for k in data['sequences']:
                        if len(data['sequences'][k]) <= cfg.data.max_len:
                            seqs.append(data['sequences'][k])
                    make_embeddings(seqs)
                else:
                    raise ValueError(f"Unknown file format {f} for UniProt data")
            make_embeddings(seqs)


if __name__ == "__main__":
    run_experiment()
