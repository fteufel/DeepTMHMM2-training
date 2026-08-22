# DeepTMHMM2

This repository contains the codebase for training DeepTMHMM2 models for transmembrane topology and membrane type prediction.

If you are looking for the DeepTMHMM2 prediction tool rather than the development codebase, please see [DeepTMHMM2](https://github.com/fteufel/DeepTMHMM2).

## Overview

- [Data](#data)
- [Training](#training)
- [Evaluation](#evaluation)


## Data

The repo provides all datasets used for training, as well as the scripts for datasets that can be queried directly from UniProt.

### Training datasets - experimental topology annotations

[data/split_reduced/fasta/](data/split_reduced/fasta/) contains experimental data in 3-line fasta format:
- alpha.3line.fasta: Alpha-helical transmembrane proteins (PDBTM/OPM + manual review/curation)
- beta.3line.fasta: Beta-barrel transmembrane proteins (PDBTM/OPM + manual review/curation)
- soluble.3line.fasta: Soluble proteins (derived from the UniProt query)
- sp.3line.fasta:  SP-only proteins (derived from the SignalP 6.0 dataset, TM proteins removed)
- tp.3line.fasta: Proteins with transit peptides (derived from the UniProt query)

[data/split_reduced/all_split.csv](data/split_reduced/all_split.csv) contains the split assignments for all proteins. Protein IDs that are not listed in this file were removed by homology reduction to 20% max pairwise sequence identity.


### Training datasets - AFDB and ESMAtlas

Annotated structural alignment hits from AFDB and ESMAtlas that are maximum 20% identical to experimental data are provided in [data/afdb_esmatlas/](data/afdb_esmatlas/).




### UniProt query scripts
- [data/prepare_soluble/download_uniprot.py](data/prepare_soluble/download_uniprot.py): Queries soluble non-membrane proteins.
- [data/prepare_transit_peptides/download_uniprot.py](data/prepare_transit_peptides/download_uniprot.py): Queries proteins with transit peptides and produces topology annotation labels.
- [data/prepare_uniprot_memtypes/download_uniprot.py](data/prepare_uniprot_memtypes/download_uniprot.py): Queries transmembrane proteins without experimental topology, but available membrane type annotations.
- [data/prepare_uniprot_memtypes/download_locations_of_experimental_tms.py](data/prepare_uniprot_memtypes/download_locations_of_experimental_tms.py): Queries the UniProt membrane type localizations for all proteins contained in the PDBTM/OPM dataset, and reconciles any eventual mismatches between OPM and UniProt-derived membrane type annotations.

It is not necessary to run the above scripts. The outputs as used in the manuscript are provided:

- [data/prepare_uniprot_memtypes/memtype_labels_for_experimental.json](data/prepare_uniprot_memtypes/memtype_labels_for_experimental.json): membrane type labels for the proteins in `alpha.3line.fasta` and `beta.3line.fasta`.
- [data/prepare_uniprot_memtypes/uniprot_membrane_proteins_multilabel.json](data/prepare_uniprot_memtypes/uniprot_membrane_proteins_multilabel.json): Membrane proteins with membrane type labels but no experimental topology, maximum 20% identical to experimental data.



### Benchmarking data (predictions)

[data/benchmark_methods/](data/benchmark_methods/) contains the predictions used for performance evaluation in the manuscript.

To compute benchmark performance, run
```bash
python scripts/benchmark_supp.py # extended supplementary benchmark
python scripts/benchmark_main.py # cross-validation common sets benchmark
python scripts/benchmark_memtype.py # membrane type prediction benchmark
```

## Training

Install the package and its requirements:
```bash
pip install -e .
```


DeepTHMM2 topology models are trained using the following commands configured by hydra. See [the config](conf/config.yaml) for more information on the hyperparameters. Note that the topology models were trained with cross-validation and hyperparameter search over all five folds. 

As the first step, ESM-2 embeddings need to be computed and stored. This can be done using the following script:
```bash
python scripts/precompute_embeddings.py
```

To train five models, use the following command that loads the hyperparameters from hydra and set the val/test indices to iterate the folds:
```bash
python scripts/train.py data.valid_idx=0 data.test_idx=1  hydra.job.name=t1v0
```

DeepTMHMM2 membrane type models are trained using the following command.
```bash
# topology and memtype model use a lot of shared infrastructure. 
# We only need to change a small number of hparams compared to the topology model.
config='training.max_epochs=5 training.lr=1E-04 data.use_uniprot=True data.use_alphafold=False model.hidden_dim=512 training.grad_accumulation_steps=1 training.experimental_class_budgets=null'
python scripts/train_membrane_classifier.py $config data.valid_idx=0 data.test_idx=1 hydra.job.name=t1v0
```

## Evaluation

The training scripts save model checkpoints and predictions on the test and validation sets. These files can be used to compute performance metrics. You will have to update the `DEEPTM_PREDS` variable in the scripts to point to the model outputs you want to evaluate.

```bash
# topology cross-validation and main benchmarks
python scripts/benchmark_main.py
# additional topology models
python scripts/benchmark_supp.py
# membrane type cross-validation
python scripts/benchmark_memtype.py
