from typing import Dict

import lightning as L
import torch
from torchmetrics import MetricCollection
from .attention_pooling import AttentionPoolingModelWithLoss

from ..utils.metrics import  OneVsAllMatthewsCorrCoef, MultiLabelMatthewsCorrCoef


class MembraneTypeClassifier(L.LightningModule):
    def __init__(self,
                 embedding_dim: int,
                 dropout_em: int,
                 clf_hidden_dim: int,
                 num_membrane_classes: int,
                 learning_rate=1e-3,
                 membrane_class_names: Dict[int, str | int] | None = None,
                 memtype_is_multilabel: bool = False,
                ):
        """
        Parameters
        ----------
        embedding_dim : int
            Size of the input embeddings.
        clf_hidden_dim : int
            Size of the classifier hidden layer.
        dropout_em : float
            Dropout rate for the emissions.
        num_membrane_classes : int
            Number of membrane types.
        learning_rate : float
            Learning rate.
        memtype_is_multilabel : bool
            Whether the membrane type classifier is multilabel or not. If True, we use
            MultiLabelMatthewsCorrCoef, otherwise OneVsAllMatthewsCorrCoef. The model itself
            does not care, always returns raw logits, and for the loss uses the target shape to infer
            the loss function.
        """
        super().__init__()

        self.save_hyperparameters()

        self.learning_rate = learning_rate

        self.predict_marginals = False

        self.model = AttentionPoolingModelWithLoss(
            input_dim=embedding_dim,
            mlp_dim=clf_hidden_dim,
            output_dim=num_membrane_classes,
            dropout=dropout_em
        )
        
        # we wrap everything in MetricCollection as it allows us to clone() with a prefix.
        if memtype_is_multilabel:
            metrics = MetricCollection([
                MultiLabelMatthewsCorrCoef(num_classes=num_membrane_classes, class_names=membrane_class_names),
            ])
        else:
            metrics = MetricCollection([
                # we need to ignore the -1 here because of globular/secreted proteins
                OneVsAllMatthewsCorrCoef(num_classes=num_membrane_classes, ignore_index=-1, class_names=membrane_class_names),
            ])

        self.clf_train_metrics = metrics.clone(prefix='memtypes/train_exp_')
        self.clf_val_metrics = metrics.clone(prefix='memtypes/val_exp_')
        self.clf_test_metrics = metrics.clone(prefix='memtypes/test_exp_')

        self.clf_train_metrics_up = metrics.clone(prefix='memtypes/train_up_')



    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        return optimizer


    def training_step(self, train_batch, batch_idx):

        embeddings, membrane_type_labels, protein_type_labels, label_matrix, label_simple, mask, dataset_id = train_batch

        mem_type_probs, loss = self.model(
            embeddings, 
            mask, 
            membrane_type_labels
            )
                
        # we split the batch for computing metrics.
        exp_samples = dataset_id == 0
        af_samples = dataset_id == 1
        up_samples = dataset_id == 2

        if exp_samples.any():
            self.clf_train_metrics.update(
                mem_type_probs[exp_samples],
                membrane_type_labels[exp_samples]
                )

        if up_samples.any():
            self.clf_train_metrics.update(
                mem_type_probs[up_samples],
                membrane_type_labels[up_samples]
                )


        
        self.log('losses/train_loss', loss.sum())
        # self.log_dict(clf_metrics)

        # import ipdb; ipdb.set_trace()

        return loss.sum()

    def validation_step(self, val_batch, batch_idx):

        embeddings, membrane_type_labels, protein_type_labels, label_matrix, label_simple, mask, dataset_id = val_batch

        mem_type_probs, loss = self.model(
            embeddings, 
            mask, 
            membrane_type_labels
            )

        if not (membrane_type_labels==-1).all():
            self.clf_val_metrics.update(mem_type_probs, membrane_type_labels)
        self.log('losses/val_loss', loss.sum(), sync_dist=True)


        return loss


    def test_step(self, test_batch, batch_idx):

        embeddings, membrane_type_labels, protein_type_labels, label_matrix, label_simple, mask, dataset_id = test_batch

        mem_type_probs, loss = self.model(
            embeddings, 
            mask, 
            membrane_type_labels
            )

        
        if not (membrane_type_labels==-1).all():
            self.clf_test_metrics.update(mem_type_probs, membrane_type_labels)

        return loss.sum()
    

    def on_train_epoch_end(self):
        self.clf_train_metrics_up.reset()


    def on_validation_epoch_end(self):

        metrics = self.clf_val_metrics.compute()
        self.log_dict(metrics, sync_dist=True)
        self.clf_val_metrics.reset()

        metrics = self.clf_train_metrics.compute()
        self.log_dict(metrics, sync_dist=True)
        self.clf_train_metrics.reset()

        metrics = self.clf_train_metrics_up.compute()
        self.log_dict(metrics, sync_dist=True)
        self.clf_train_metrics_up.reset()


    def on_test_epoch_end(self):


        metrics = self.clf_test_metrics.compute()
        self.log_dict(metrics, sync_dist=True)
        self.clf_test_metrics.reset()



    def predict_step(self, test_batch, batch_idx):

        embeddings, membrane_type_labels, protein_type_labels, label_matrix, label_simple, mask, dataset_id = test_batch

        
        mem_type_probs, loss= self.model(
            embeddings, 
            mask, 
            membrane_type_labels,
            )
        
                
        return mem_type_probs