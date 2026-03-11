import hydra
from omegaconf import DictConfig, OmegaConf
from lightning import Trainer
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint
import lightning as L
import os
import pandas as pd

from deeptmhmm2.utils.datamodule import ExperimentalMembraneDataModule
from deeptmhmm2.utils.pred_utils import save_predictions


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def run_experiment(cfg : DictConfig) -> None:
    # print(OmegaConf.to_yaml(cfg))

    L.seed_everything(123)


    crf_config = hydra.utils.instantiate(cfg.crf_config)
    # pd.DataFrame.from_dict(crf_config.crf_states, orient='index').to_csv('crf_states.tsv', sep='\t')

    # set up the data
    dm = ExperimentalMembraneDataModule(cfg, crf_config)

    # use this to cache labels before doing anything else
    # dm.setup()
    # dm.train_dataloader()
    # from tqdm.auto import tqdm
    # for idx, batch in tqdm(enumerate(dm.train_dataloader())):
    #     pass

    # set up the model
    print("Loading model")
    model = hydra.utils.instantiate(
        cfg.model, 
        crf_config=crf_config, 
        learning_rate=cfg.training.lr,
        num_membrane_classes = len(set(cfg.membrane_types.values())) -1 if -1 in cfg.membrane_types.values() else len(set(cfg.membrane_types.values())),
        _convert_="partial")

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

    last_model_path = last_checkpoint_callback.best_model_path
    last_model = model.__class__.load_from_checkpoint(last_model_path)
    trainer.test(last_model, datamodule=dm)
    out_path = os.path.join(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir, 'last_preds')
    os.makedirs(out_path, exist_ok=True)
    save_predictions(dm, trainer, last_model, out_path, save_marginals=True, to_save=['val', 'test'])

    if cfg.training.wandb:
        import wandb
        wandb.finish()




if __name__ == "__main__":
    run_experiment()
