import hydra
from omegaconf import DictConfig, OmegaConf
from lightning import Trainer
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint
import lightning as L
import os
import pandas as pd

from deeptmhmm2.utils.datamodule import ExperimentalMembraneDataModule
from deeptmhmm2.model.lightning_membrane_type_model import MembraneTypeClassifier

EARLY_STOPPING = False

@hydra.main(version_base=None, config_path="../conf", config_name="config")
def run_experiment(cfg : DictConfig) -> None:
    # print(OmegaConf.to_yaml(cfg))

    L.seed_everything(123)


    crf_config = hydra.utils.instantiate(cfg.crf_config)

    # set up the data
    dm = ExperimentalMembraneDataModule(cfg, crf_config)

    # set up the model
    print("Loading model")
    model = MembraneTypeClassifier(
        embedding_dim=cfg.model.embedding_dim,
        dropout_em=cfg.model.dropout_em,
        clf_hidden_dim=cfg.model.clf_hidden_dim,
        learning_rate=cfg.training.lr,
        num_membrane_classes = len(set(cfg.membrane_types.values())) -1 if -1 in cfg.membrane_types.values() else len(set(cfg.membrane_types.values())),
        memtype_is_multilabel= cfg.data.membrane_type_json is not None,
        membrane_class_names = {v: k for k, v in cfg.membrane_types.items()} if not hasattr(cfg, "membrane_class_names") else cfg.membrane_class_names,
    )

    # set up the trainer
    callbacks = []

    last_checkpoint_callback = ModelCheckpoint(
        monitor='step',  # Specify the metric to monitor
        mode='max',  # Specify the direction to monitor
        save_top_k=1,  # Save the best checkpoint only
        dirpath = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir,
        # filename='last'
    )
    callbacks.append(last_checkpoint_callback)


    if cfg.training.wandb:
        wandb_logger = WandbLogger(project=cfg.training.wandb_project, log_model=False,  name =hydra.core.hydra_config.HydraConfig.get().job.name)
    trainer = Trainer(
        max_epochs=cfg.training.max_epochs,
        accelerator='auto', #auto cpu
        devices=cfg.training.devices,
        precision=cfg.training.precision,
        check_val_every_n_epoch = 1,
        logger=wandb_logger if cfg.training.wandb else None,
        use_distributed_sampler=False, # already handled in datamodule.
        accumulate_grad_batches=cfg.training.grad_accumulation_steps,
        log_every_n_steps=5,
        val_check_interval=cfg.training.val_check_interval,
        callbacks=callbacks,
        gradient_clip_val=cfg.training.clip_grad_norm,
    )

    if cfg.training.wandb:
        # need to do this after the trainer is created, else bugged in distributed mode.
        if trainer.global_rank == 0:
            wandb_logger.experiment.config.update(OmegaConf.to_container(cfg, resolve=True))

    trainer.fit(model, dm)

    if EARLY_STOPPING:
        best_val_score = checkpoint_callback.best_model_score
        best_model_path = checkpoint_callback.best_model_path
        best_model = model.__class__.load_from_checkpoint(best_model_path)

        metrics = trainer.test(best_model, datamodule=dm)
        metrics_df = pd.DataFrame(metrics).T
        metrics_df.to_csv(os.path.join(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir, 'metrics.csv'), index=True)

        # dump preds in 3-line format
        # save_predictions(dm, trainer, best_model, os.path.join(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir, 'preds'), save_marginals=True, to_save=['val', 'test'])

    last_model_path = last_checkpoint_callback.best_model_path
    last_model = model.__class__.load_from_checkpoint(last_model_path)
    trainer.test(last_model, datamodule=dm)
    out_path = os.path.join(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir, 'last_preds')
    os.makedirs(out_path, exist_ok=True)

    # test set predictions
    print("Predicting on test set")
    preds = trainer.predict(last_model, dm.test_dataloader())
    
    import torch
    preds = torch.cat(preds)
    if  cfg.data.membrane_type_json is not None:
        preds = preds.sigmoid()
    else:
        preds = preds.softmax(dim=-1)
    
    colnames = [x + '_logit' for x in cfg.membrane_class_names.values()]
    preds_df = pd.DataFrame(preds.cpu().numpy(), columns=colnames, index=dm.test_dataset.ids)
    preds_df['true_labels'] = dm.test_dataset.membrane_type_labels

    # Expand true labels to multihot columns
    all_labels = list(cfg.membrane_class_names.values())
    multihot_df = pd.DataFrame(
        0, index=preds_df.index, columns=[f"{label}_true" for label in all_labels]
    )
    # Use the dataset's label-to-classname mapping logic
    for idx, labels in enumerate(dm.test_dataset.membrane_type_labels):
        for label in labels:
            # Convert label to int if needed, then to class name
            membrane_type = dm.test_dataset.membrane_type_label_to_int[label]
            label_name = cfg.membrane_class_names[membrane_type] if membrane_type != -1 else 'unknown'
            col = f"{label_name}_true"
            if col in multihot_df.columns:
                multihot_df.iloc[idx, multihot_df.columns.get_loc(col)] = 1

    preds_df = pd.concat([preds_df, multihot_df], axis=1)
    preds_df.to_csv(os.path.join(out_path, 'test_preds.csv'), index=True)


    # validation set predictions
    print("Predicting on validation set")
    preds_val = trainer.predict(last_model, dm.val_dataloader())
    preds_val = torch.cat(preds_val)
    if  cfg.data.membrane_type_json is not None:
        preds_val = preds_val.sigmoid()
    else:
        preds_val = preds_val.softmax(dim=-1)

    colnames_val = [x + '_logit' for x in cfg.membrane_class_names.values()]
    preds_val_df = pd.DataFrame(preds_val.cpu().numpy(), columns=colnames_val, index=dm.valid_dataset.ids)
    preds_val_df['true_labels'] = dm.valid_dataset.membrane_type_labels

    # Expand true labels to multihot columns
    multihot_val_df = pd.DataFrame(
        0, index=preds_val_df.index, columns=[f"{label}_true" for label in all_labels]
    )
    for idx, labels in enumerate(dm.valid_dataset.membrane_type_labels):
        for label in labels:
            membrane_type = dm.valid_dataset.membrane_type_label_to_int[label]
            label_name = cfg.membrane_class_names[membrane_type] if membrane_type != -1 else 'unknown'
            col = f"{label_name}_true"
            if col in multihot_val_df.columns:
                multihot_val_df.iloc[idx, multihot_val_df.columns.get_loc(col)] = 1

    preds_val_df = pd.concat([preds_val_df, multihot_val_df], axis=1)
    preds_val_df.to_csv(os.path.join(out_path, 'val_preds.csv'), index=True)

    if cfg.training.wandb:
        import wandb
        wandb.finish()




if __name__ == "__main__":
    run_experiment()
