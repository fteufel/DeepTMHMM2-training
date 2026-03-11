"""
Data loading wrapped as Lightning DataModule.
"""
import lightning as L
import torch
import pandas as pd
import json
import os

from .dataset import prepare_data, TMProteinDataset, infer_protein_type, parse_twoline_fasta
from .balancing_finegrained import BalancedBatchSampler, DistributedBalancedBatchSampler

class ExperimentalMembraneDataModule(L.LightningDataModule):
    def __init__(self, cfg, crf_config):
        """
        DataModule for training. Loads experimental data,
        AlphaFold data (optional) and UniProt data (optional).
        Sets up a distributed sampler with balanced batches.

        Parameters
        ----------
        cfg : OmegaConf.DictConfig
            Configuration object.
        crf_config : deeptmhmm2.utils.crf.CRFConfig
            CRF configuration object.        
        """

        super().__init__()
        self.cfg = cfg
        self.crf_config = crf_config



    def setup(self, stage=None):
        print('Loading experimental data')
        # set up the data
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
        ) = prepare_data(
            self.cfg.data.fasta_dir, 
            self.cfg.data.split, 
            test_idx=self.cfg.data.test_idx, 
            valid_idx=self.cfg.data.valid_idx,
            membrane_type_json=self.cfg.data.membrane_type_json,
            max_train_len=self.cfg.data.max_len,
        )

        if self.cfg.data.labels_cache_dir is not None:
            os.makedirs(self.cfg.data.labels_cache_dir, exist_ok=True)


        self.train_dataset = TMProteinDataset(
            embeddings_dir=self.cfg.data.embeddings_dir,
            sequences=train_sequences,
            protein_type_labels=train_protein_type_labels,
            membrane_type_labels=train_membrane_type_labels,
            topology_labels=train_topology_labels,
            simplification_dict=self.cfg.side_label_mapping,
            membrane_type_dict=self.cfg.membrane_types,
            protein_type_dict=self.crf_config.type_label_to_int,
            crf_config=self.crf_config,
            ids=train_ids,
            labels_cache_dir=self.cfg.data.labels_cache_dir,
            dataset_id=0,
            )
        self.valid_dataset = TMProteinDataset(
            embeddings_dir=self.cfg.data.embeddings_dir,
            sequences=valid_sequences,
            protein_type_labels=valid_protein_type_labels,
            membrane_type_labels=valid_membrane_type_labels,
            topology_labels=valid_topology_labels,
            simplification_dict=self.cfg.side_label_mapping,
            membrane_type_dict=self.cfg.membrane_types,
            protein_type_dict=self.crf_config.type_label_to_int,
            crf_config=self.crf_config,
            ids=valid_ids,
            labels_cache_dir=self.cfg.data.labels_cache_dir,
            dataset_id=0,
        )
        self.test_dataset = TMProteinDataset(
            embeddings_dir=self.cfg.data.embeddings_dir,
            sequences=test_sequences,
            protein_type_labels=test_protein_type_labels,
            membrane_type_labels=test_membrane_type_labels,
            topology_labels=test_topology_labels,
            simplification_dict=self.cfg.side_label_mapping,
            membrane_type_dict=self.cfg.membrane_types,
            protein_type_dict=self.crf_config.type_label_to_int,
            crf_config=self.crf_config,
            ids=test_ids,
            labels_cache_dir=self.cfg.data.labels_cache_dir,
            dataset_id=0,
        )

        # load the AlphaFold data, combine with regular training data.
        if self.cfg.data.use_alphafold:
            print("Loading AlphaFold data")
            dfs = []
            for f in self.cfg.data.alphafold_files:
                df = pd.read_csv(f)
                dfs.append(df)
            df = pd.concat(dfs)
            
            # need to replace u with U
            topology_labels = df['label'].apply(lambda x: x.replace('u', 'U')).tolist()

            if type(train_membrane_type_labels[0]) == str:
                # multiclass - 1 label per protein
                membrane_type_labels = ['None' for _ in range(len(df))],
            elif type(train_membrane_type_labels[0]) == list:
                # multilabel - multiple labels per protein. Set empty list instead of the 'None' label
                membrane_type_labels = [[] for _ in range(len(df))]
            else:
                raise ValueError(f"Unknown membrane type labels format {type(train_membrane_type_labels)}")
                
            self.af_train_dataset = TMProteinDataset(
                embeddings_dir=self.cfg.data.embeddings_dir,
                sequences=df['tseq'].tolist(),
                protein_type_labels=df['label'].apply(infer_protein_type).tolist(),
                membrane_type_labels=membrane_type_labels,
                topology_labels=topology_labels,
                simplification_dict=self.cfg.side_label_mapping,
                membrane_type_dict=self.cfg.membrane_types,
                protein_type_dict=self.crf_config.type_label_to_int,
                crf_config=self.crf_config,
                ids=df['target'].tolist(),
                labels_cache_dir=self.cfg.data.labels_cache_dir,
                dataset_id=1,
                relax_segments=self.cfg.data.relax_alphafold_segments,
            )
        else:
            self.af_train_dataset = None

        if self.cfg.data.use_uniprot:
            print("Loading UniProt data")
            memtype_labels = []
            seqs = []
            headers = [] # for debugging IDs

            for f in self.cfg.data.uniprot_files:
                if f.endswith('.fasta'):
                    print('Loading from fasta - multiclass')
                    h, s = parse_twoline_fasta(f)
                    headers, sequences = zip(*[(h_, s_) for h_, s_ in zip(h, s) if len(s_) <= self.cfg.data.max_len])
                    for h in headers:
                        #>A0A097QT14|A-a|Archaebacterial membrane
                        memtype_labels.append(h.split('|')[-1])
                    seqs.extend(sequences)
                    headers.extend(headers)
                elif f.endswith('.json'):
                    print('Loading from json - multilabel')
                    data = json.load(open(f))
                    for k in data['sequences']:
                        if len(data['sequences'][k]) <= self.cfg.data.max_len:
                            seqs.append(data['sequences'][k])
                            memtype_labels.append(data['labels'][k])
                            headers.append(k)

                else:
                    raise ValueError(f"Unknown file format {f} for UniProt data")
                # headers = []
                # seqs = []
                # h, s = parse_twoline_fasta(f)
                # # train max len
                # h, s = zip(*[(h_, s_) for h_, s_ in zip(h, s) if len(s_) <= self.cfg.data.max_len])
                # headers.extend(h)
                # seqs.extend(s)

            # make U for whole protein length
            topology_labels = []
            for seq in seqs:
                topology_labels.append('U' * len(seq))
            # memtypes = []
            # for h in headers:
            #     #>A0A097QT14|A-a|Archaebacterial membrane
            #     memtypes.append(h.split('|')[-1])
            self.up_train_dataset = TMProteinDataset(
                embeddings_dir=self.cfg.data.embeddings_dir,
                sequences=seqs,
                protein_type_labels=['None' for _ in range(len(seqs))],
                membrane_type_labels=memtype_labels,
                topology_labels=topology_labels,
                simplification_dict=self.cfg.side_label_mapping,
                membrane_type_dict=self.cfg.membrane_types,
                protein_type_dict=self.crf_config.type_label_to_int,
                crf_config=self.crf_config,
                ids=headers,
                labels_cache_dir=self.cfg.data.labels_cache_dir,
                dataset_id=2,
                relax_globular=self.cfg.data.relax_globular_sides,
            )
        else:
            self.up_train_dataset = None

    def train_dataloader(self):
        if torch.distributed.is_initialized():
            batch_sampler = DistributedBalancedBatchSampler(
                self.train_dataset,
                self.cfg.training.experimental_batch_size,
                self.cfg.training.experimental_class_budgets if "experimental_class_budgets" in self.cfg.training else None,
                alphafold_dataset = self.af_train_dataset,
                uniprot_dataset = self.up_train_dataset,
                alphafold_batch_size = self.cfg.training.af_batch_size if self.cfg.data.use_alphafold else None,
                uniprot_batch_size = self.cfg.training.up_batch_size if self.cfg.data.use_uniprot else None,
                merge_groups=self.cfg.training.sampling_merge_groups,
                gradient_accumulation_steps=self.cfg.training.grad_accumulation_steps,
                rebalance_tmcounts_alphafold=self.cfg.training.alphafold_rebalancing,
            )
        else:
            batch_sampler = BalancedBatchSampler(
                self.train_dataset,
                self.cfg.training.experimental_batch_size,
                self.cfg.training.experimental_class_budgets if "experimental_class_budgets" in self.cfg.training else None,
                alphafold_dataset = self.af_train_dataset,
                uniprot_dataset = self.up_train_dataset,
                alphafold_batch_size = self.cfg.training.af_batch_size if self.cfg.data.use_alphafold else None,
                uniprot_batch_size = self.cfg.training.up_batch_size if self.cfg.data.use_uniprot else None,
                merge_groups=self.cfg.training.sampling_merge_groups,
                gradient_accumulation_steps=self.cfg.training.grad_accumulation_steps,
                rebalance_tmcounts_alphafold=self.cfg.training.alphafold_rebalancing
            )

        datasets = [self.train_dataset]
        if self.cfg.data.use_alphafold:
            datasets.append(self.af_train_dataset)
        if self.cfg.data.use_uniprot:
            datasets.append(self.up_train_dataset)
        train_dataset = torch.utils.data.ConcatDataset(datasets)
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_sampler=batch_sampler, shuffle=False, collate_fn=self.train_dataset.collate_fn, num_workers=self.cfg.training.num_workers)
        return train_loader

    def val_dataloader(self):
        valid_loader = torch.utils.data.DataLoader(self.valid_dataset, batch_size=self.cfg.training.val_batch_size, shuffle=False, collate_fn=self.valid_dataset.collate_fn, num_workers=self.cfg.training.num_workers)
        return valid_loader
    
    def test_dataloader(self):
        test_loader = torch.utils.data.DataLoader(self.test_dataset, batch_size=self.cfg.training.val_batch_size, shuffle=False, collate_fn=self.test_dataset.collate_fn, num_workers=self.cfg.training.num_workers)
        return test_loader
    
    def predict_dataloader(self):
        # use this to run train set without any sampling for now. 
        # So that we can dump test predictions to file.
        test_loader = torch.utils.data.DataLoader(self.train_dataset, batch_size=self.cfg.training.val_batch_size, shuffle=False, collate_fn=self.train_dataset.collate_fn, num_workers=self.cfg.training.num_workers)
        return test_loader