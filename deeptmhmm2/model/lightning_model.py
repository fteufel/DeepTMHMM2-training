from typing import Dict

import lightning as L
import torch
from torchmetrics import MetricCollection

from ..utils.crf_config.base import CRFConfig
from ..utils.metrics import MembraneMetrics, LossPerType
from .sp5_deeptmhmm import SP5DeepTMHMM

class DeepTM(L.LightningModule):
    def __init__(self,
                 embedding_dim: int,
                 hidden_dim: int,
                 crf_config: CRFConfig,
                 dropout_em: int,
                 dropout_attn: int,
                 dropout_conv1: int,
                 dropout_conv2: int,
                 n_filters: int,
                 filter_size_in: int,
                 filter_size_out: int,
                 num_layers: int,
                 membrane_head_inputs: str,
                 clf_hidden_dim: int,
                 num_membrane_classes: int,
                 accuracy_min_segment_overlaps: Dict[int, int],
                 learning_rate=1e-3,
                 clf_loss_scale=0, # no memtype prediction if 0.
                ):
        """
        Parameters
        ----------
        embedding_dim : int
            Size of the input embeddings.
        hidden_dim : int
            Size of the LSTM hidden layer.
        clf_hidden_dim : int
            Size of the classifier hidden layer.
        dropout_em : float
            Dropout rate for the emissions.
        dropout_attn : float
            Dropout rate for the attention inputs of the
            membrane classifier.
        dropout_conv1 : float
            Dropout rate for the first convolutional layer. 
            Only used in the SP5 model.
        dropout_conv2 : float
            Dropout rate for the second convolutional layer.
            Only used in the SP5 model.
        n_filters : int
            Number of filters in the convolutional layers.
            Only used in the SP5 model.
        filter_size_in : int
            Size of the input filter in the convolutional layers.
            Only used in the SP5 model.
        filter_size_out : int
            Size of the output filter in the convolutional layers.
            Only used in the SP5 model.
        num_layers : int
            Number of layers in the LSTM/Transformer.
        membrane_head_inputs : str
            Inputs for the membrane classifier.
        crf_config : CRFConfig
            Configuration for the CRF.
        num_membrane_classes : int
            Number of membrane types.
        accuracy_min_segment_overlaps : Dict[int, int]
            Minimum segment overlaps for computing accuracy.
        learning_rate : float
            Learning rate.
        clf_loss_scale : float
            Scaling factor for the classifier loss when computing the total loss.
        memtype_is_multilabel : bool
            Whether the membrane type classifier is multilabel or not. If True, we use
            MultiLabelMatthewsCorrCoef, otherwise OneVsAllMatthewsCorrCoef. The model itself
            does not care, always returns raw logits, and for the loss uses the target shape to infer
            the loss function.
        """
        super().__init__()

        self.save_hyperparameters()

        self.learning_rate = learning_rate
        self.clf_loss_scale = clf_loss_scale

        self.predict_marginals = False

        self.model = SP5DeepTMHMM(
            embedding_size=embedding_dim, 
            lstm_hidden_size=hidden_dim,
            clf_hidden_size=clf_hidden_dim,
            crf_config=crf_config,
            num_membrane_classes=num_membrane_classes,
            dropout_em=dropout_em,
            dropout_attn=dropout_attn,
            dropout_conv1=dropout_conv1,
            dropout_conv2=dropout_conv2,
            membrane_head_inputs=membrane_head_inputs,
            n_filters=n_filters,
            filter_size_in=filter_size_in,
            filter_size_out=filter_size_out,
            )
        
        # we wrap everything in MetricCollection as it allows us to clone() with a prefix.
        
        metrics = MetricCollection(
            MembraneMetrics(
                num_classes = len(set(crf_config.type_label_to_int.values())) - 1, # we ignore the 'None' class
                unknown_tokens = [crf_config.type_label_to_int['None']],
                minimum_segment_overlaps=accuracy_min_segment_overlaps,
                class_names=crf_config.type_int_to_label,
                unpaired_mode='start_or_end'
                )
        )

        self.tm_train_metrics = metrics.clone(prefix='tm/train_exp_')
        self.tm_val_metrics = metrics.clone(prefix='tm/val_exp_')
        self.tm_test_metrics = metrics.clone(prefix='tm/test_exp_')

        self.tm_train_metrics_af = metrics.clone(prefix='tm/train_af_')

        metrics = MetricCollection(
            LossPerType(
            num_classes = len(set(crf_config.type_label_to_int.values())) - 1, # we ignore the 'None' class
            unknown_token = crf_config.type_label_to_int['None'],
            class_names=crf_config.type_int_to_label
            )
        )
        self.tm_val_losses = metrics.clone(prefix='losses/val_exp_')

        # for prediction postprocessing
        self.ints_to_str_fn = crf_config.get_string_from_labels
        # self.topology_ints_to_str = crf_config.int_to_label


    def configure_optimizers(self):

        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        return optimizer



    def training_step(self, train_batch, batch_idx):

        embeddings, membrane_type_labels, protein_type_labels, label_matrix, label_simple, mask, dataset_id = train_batch

        simple_paths, full_paths, protein_type_preds, mem_type_probs, loss_crf, loss_clf = self.model(
            embeddings, 
            mask, 
            label_matrix, 
            membrane_type_labels
            )
        
        # we split the batch for computing metrics.
        exp_samples = dataset_id == 0
        af_samples = dataset_id == 1
        up_samples = dataset_id == 2

        if exp_samples.any():
            self.tm_train_metrics.update(
                [p for i, p in enumerate(protein_type_preds) if exp_samples[i]],
                protein_type_labels[exp_samples],
                [p for i, p in enumerate(simple_paths) if exp_samples[i]],
                label_simple[exp_samples],
                mask[exp_samples]
                )
            # self.clf_train_metrics.update(
            #     mem_type_probs[exp_samples],
            #     membrane_type_labels[exp_samples]
            #     )

        if af_samples.any():
            self.tm_train_metrics_af.update(
                [p for i, p in enumerate(protein_type_preds) if af_samples[i]],
                protein_type_labels[af_samples],
                [p for i, p in enumerate(simple_paths) if af_samples[i]],
                label_simple[af_samples],
                mask[af_samples]
                )
            
        # if up_samples.any():
        #     self.clf_train_metrics.update(
        #         mem_type_probs[up_samples],
        #         membrane_type_labels[up_samples]
        #         )


        tm_metrics = self.tm_train_metrics.compute()
        af_metrics = self.tm_train_metrics_af.compute()

        # clf_metrics = self.clf_train_metrics(mem_type_probs, membrane_type_labels)
        loss = (loss_crf.sum() + self.clf_loss_scale * loss_clf.sum()) if self.clf_loss_scale > 0 else loss_crf.sum()
        
        self.log('losses/train_crf_loss', loss_crf.sum())
        self.log('losses/train_clf_loss', loss_clf.sum())
        self.log('losses/train_loss', loss)
        # self.log_dict(tm_metrics) # logging with tiny batch sizes is too noisy.
        # self.log_dict(af_metrics)
        # self.log_dict(clf_metrics)

        return loss

    def validation_step(self, val_batch, batch_idx):

        embeddings, membrane_type_labels, protein_type_labels, label_matrix, label_simple, mask, dataset_id = val_batch

        simple_paths, full_paths, protein_type_preds, mem_type_probs, loss_crf, loss_clf = self.model(
            embeddings, 
            mask, 
            label_matrix, 
            membrane_type_labels
            )

        loss = loss_crf.sum() + self.clf_loss_scale * loss_clf.sum()
        # NOTE we can have nan if we happen to process a batch of non-membrane proteins
        if torch.isnan(loss_clf.sum()):
            loss = loss_crf.sum()

        self.tm_val_metrics.update(protein_type_preds, protein_type_labels, simple_paths, label_simple, mask)
        self.tm_val_losses.update(loss_crf, protein_type_labels)

        # if not (membrane_type_labels==-1).all():
        #     self.clf_val_metrics.update(mem_type_probs, membrane_type_labels)
        self.log('losses/val_loss', loss, sync_dist=True)
        self.log('losses/val_crf_loss', loss_crf.sum(), sync_dist=True)
        if not torch.isnan(loss_clf.sum()):
            self.log('losses/val_clf_loss', loss_clf.sum(), sync_dist=True)


        return loss


    def test_step(self, test_batch, batch_idx):

        embeddings, membrane_type_labels, protein_type_labels, label_matrix, label_simple, mask, dataset_id = test_batch

        simple_paths, full_paths, protein_type_preds, mem_type_probs, loss_crf, loss_clf = self.model(
            embeddings, 
            mask, 
            label_matrix, 
            membrane_type_labels
            )

        loss = loss_crf.sum() + self.clf_loss_scale * loss_clf.sum()
        
        self.tm_test_metrics.update(protein_type_preds, protein_type_labels, simple_paths, label_simple, mask)
        # if not (membrane_type_labels==-1).all():
        #     self.clf_test_metrics.update(mem_type_probs, membrane_type_labels)
        self.log('losses/test_loss', loss, sync_dist=True)
        self.log('losses/test_crf_loss', loss_crf.sum(), sync_dist=True)
        if not torch.isnan(loss_clf.sum()):
            self.log('losses/test_clf_loss', loss_clf.sum(), sync_dist=True)

        return loss
    

    def on_train_epoch_end(self):
        # NOTE we already log these metrics in the training step.
        # metrics = self.tm_train_metrics.compute()
        # self.log_dict(metrics, sync_dist=True)
        self.tm_train_metrics.reset()
        self.tm_train_metrics_af.reset()
        # self.clf_train_metrics_up.reset()


    def on_validation_epoch_end(self):
        metrics = self.tm_val_metrics.compute()
        recalls = self.tm_val_metrics.MembraneMetrics.compute_recalls()
        precisions = self.tm_val_metrics.MembraneMetrics.compute_precisions()
        self.log_dict(metrics, sync_dist=True)
        self.log_dict({'val_recalls/'+ k : v for k, v in recalls.items()}, sync_dist=True)
        self.log_dict({'val_precisions/'+ k : v for k, v in precisions.items()}, sync_dist=True)
        self.tm_val_metrics.reset()

        losses = self.tm_val_losses.compute()
        self.log_dict(losses, sync_dist=True)
        self.tm_val_losses.reset()

        # metrics = self.clf_val_metrics.compute()
        # self.log_dict(metrics, sync_dist=True)
        # self.clf_val_metrics.reset()

        # NOTE we also run our train metrics at these intervals
        metrics = self.tm_train_metrics.compute()
        recalls = self.tm_train_metrics.MembraneMetrics.compute_recalls()
        precisions = self.tm_train_metrics.MembraneMetrics.compute_precisions()
        self.log_dict(metrics, sync_dist=True)
        self.log_dict({'train_recalls/'+ k : v for k, v in recalls.items()}, sync_dist=True)
        self.log_dict({'train_precisions/'+ k : v for k, v in precisions.items()}, sync_dist=True)
        self.tm_train_metrics.reset()

        # metrics = self.clf_train_metrics.compute()
        # self.log_dict(metrics, sync_dist=True)
        # self.clf_train_metrics.reset()

        metrics = self.tm_train_metrics_af.compute()
        self.log_dict(metrics, sync_dist=True)
        self.tm_train_metrics_af.reset()

        # metrics = self.clf_train_metrics_up.compute()
        # self.log_dict(metrics, sync_dist=True)
        # self.clf_train_metrics_up.reset()



    def on_test_epoch_end(self):
        metrics = self.tm_test_metrics.compute()
        self.log_dict(metrics, sync_dist=True)
        self.tm_test_metrics.reset()

        # metrics = self.clf_test_metrics.compute()
        # self.log_dict(metrics, sync_dist=True)
        # self.clf_test_metrics.reset()



    def predict_step(self, test_batch, batch_idx):

        embeddings, membrane_type_labels, protein_type_labels, label_matrix, label_simple, mask, dataset_id = test_batch

        if self.predict_marginals:
            simple_paths, full_paths, protein_type_preds, mem_type_probs, loss_crf, loss_clf, marginals, marginals_viterbi, simple_marginal_paths, emissions = self.model(
                embeddings, 
                mask, 
                label_matrix, 
                membrane_type_labels,
                compute_marginals=True,
                return_emissions=True
                )
            # convert simple paths to strings
            str_out = []
            for path in simple_paths:
                # str_out.append(''.join([self.ints_to_str_fn(i) for i in path]))
                str_out.append(self.ints_to_str_fn(path))
            str_out_marginal  = []
            for path in simple_marginal_paths:
                str_out_marginal.append(self.ints_to_str_fn(path))
                
            return str_out, full_paths, marginals, marginals_viterbi, str_out_marginal, emissions
        
        else:
            simple_paths, protein_type_preds, mem_type_probs, loss_crf, loss_clf, emissions = self.model(
                embeddings, 
                mask, 
                label_matrix, 
                membrane_type_labels,
                return_emissions=True
                )
        
            # convert simple paths to strings
            str_out = []
            for path in simple_paths:
                # str_out.append(''.join([self.ints_to_str_fn(i) for i in path]))
                str_out.append(self.ints_to_str_fn(path))
                
            return str_out