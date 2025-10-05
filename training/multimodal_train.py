import os, torch, copy
from tqdm import tqdm
import utils.scheduler as sc
from utils.functions import count_parameters, save
from sklearn.metrics import accuracy_score, top_k_accuracy_score
from sklearn.metrics import precision_score, precision_recall_curve, average_precision_score, f1_score, recall_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import time


## Training dual-modal fusions.

# def train_multi_track_acc(model, architect, criterion, optimizer, scheduler, dataloaders, dataset_sizes, device, num_epochs, 
#                             parallel, logger, args, init_acc=0.0, status='_search'):

#     best_genotype = None
#     best_acc = init_acc
#     best_epoch = 0

#     best_test_acc = init_acc
#     best_test_epoch = 0

#     top1_train = []
#     top5_train = []
#     top1_test = []
#     top5_test = []

#     failsafe = True
#     cont_overloop = 0
#     while failsafe:
#         for epoch in range(num_epochs):
            
#             logger.info('Epoch: {}'.format(epoch))            
#             logger.info("EXP: {}".format(args.save) )

#             phases = []
#             if status == 'search':
#                 phases = ['train', 'dev']
#             else:
#                 phases = ['train', 'test']
            
#             # Each epoch has a training and validation phase
#             for phase in phases:
#                 if phase == 'train':
#                     if not isinstance(scheduler, sc.LRCosineAnnealingScheduler):
#                         scheduler.step()
#                     if architect is not None:
#                         architect.log_learning_rate(logger)
#                     model.train()  # Set model to training mode
#                     list_preds = [] 
#                     list_label = []
                            
#                 elif phase == 'dev':
#                     if status == 'eval':
#                         if not isinstance(scheduler, sc.LRCosineAnnealingScheduler):
#                             scheduler.step()
#                     model.train()
#                     list_preds = [] 
#                     list_label = [] 
                            
#                 else:
#                     model.eval()  # Set model to evaluate mode
#                     list_preds = [] 
#                     list_label = []                    
            
#                 running_loss = 0.0
#                 with tqdm(dataloaders[phase]) as t:
#                     for data in dataloaders[phase]:                                    
#                         audio, image, rf, label = data[0], data[1], data[2], data[3]
        
#                         if 'audio' in args.name:
#                             audio = audio.to(device).float()
#                         if 'visual' in args.name:
#                             image = image.to(device).float()
#                         if 'rf' in args.name:
#                             rf = rf.to(device).float()
#                         label = label.to(device).float()

#                         if status == 'search' and (phase == 'dev' or phase == 'test'):
#                             if 'audio' in args.name and 'visual' in args.name:
#                                 _input = (audio, image)  # Correct order for audio and visual
#                             elif 'audio' in args.name and 'rf' in args.name:
#                                 _input = (audio, rf)  # Correct order for audio and RF
#                             elif 'visual' in args.name and 'rf' in args.name:
#                                 _input = (image, rf)  # Correct order for visual and RF
#                             architect.step(_input, label, logger)
        
#                         optimizer.zero_grad()
        
#                         with torch.set_grad_enabled(phase == 'train' or (phase == 'dev' and status == 'eval')):
#                             if 'audio' in args.name and 'visual' in args.name:
#                                 _input = (audio, image)  # Correct order for audio and visual
#                             elif 'audio' in args.name and 'rf' in args.name:
#                                 _input = (audio, rf)  # Correct order for audio and RF
#                             elif 'visual' in args.name and 'rf' in args.name:
#                                 _input = (image, rf)  # Correct order for visual and RF

#                             output = model(_input)
                            
#                             if isinstance(output, (tuple, list)):
#                                 output = output[0]
                                                         
#                             loss = criterion(output, label)  
#                             preds_th = output

#                             if phase == 'train' or (phase == 'dev' and status == 'eval'):
#                                 if isinstance(scheduler, sc.LRCosineAnnealingScheduler):
#                                     scheduler.step()
#                                     scheduler.update_optimizer(optimizer)
#                                 loss.backward()  
#                                 optimizer.step()
                            
#                             list_preds.append(preds_th.cpu())
#                             list_label.append(label.cpu()) 

#                         running_loss += loss.item() * label.size(0)
#                         batch_pred_th = preds_th.data.cpu()
#                         batch_true = label.data.cpu().numpy()
#                         batch_pred_th = batch_pred_th.round()
#                         batch_acc = accuracy_score(batch_pred_th.numpy(), batch_true) * 100                  
#                         postfix_str = 'batch_loss: {:.03f}, batch_acc: {:.03f}'.format(loss.item(), batch_acc)
#                         t.set_postfix_str(postfix_str)
#                         t.update()
                            
#                 epoch_loss = running_loss / dataset_sizes[phase]
                
#                 y_pred = torch.cat(list_preds, dim=0)
#                 y_true = torch.cat(list_label, dim=0)
                
#                 y_score = y_pred.clone()
#                 y_pred = y_pred.round()
#                 epoch_acc = accuracy_score(y_true.detach().numpy(), y_pred.detach().numpy()) * 100  
#                 top5 = top_k_accuracy_score(y_true.detach().numpy(), y_score.detach().numpy(),k=5) * 100
                              
#                 logger.info('{} Loss: {:.4f}, Acc: {:.4f}, Top-5-Acc: {:.4f}'.format(
#                     phase, epoch_loss, epoch_acc, top5))
                
#                 if(phase == 'train'):
#                     top1_train.append(epoch_acc)
#                     top5_train.append(top5)
#                 elif(phase == 'test'):
#                     top1_test.append(epoch_acc)
#                     top5_test.append(top5)
                
#                 if parallel:
#                     num_params = 0
#                     for reshape_layer in model.module.reshape_layers:
#                         num_params += count_parameters(reshape_layer)

#                     num_params += count_parameters(model.module.fusion_net)
#                     logger.info("Fusion Model Params: {}".format(num_params) )

#                     genotype = model.module.genotype()
#                 else:
#                     num_params = 0
#                     genotype = 0

#                 logger.info(str(genotype))

#                 if phase == 'train' and epoch_loss != epoch_loss:
#                     logger.info("Nan loss during training, escaping")
#                     model.eval()              
#                     return best_acc
                
#                 if phase == 'dev':
#                     if epoch_acc > best_acc:
#                         print("Updating the best_dev_acc")
#                         best_epoch = epoch
#                         best_acc = epoch_acc

#                 if phase == 'test':
#                     if epoch_acc > best_test_acc:
#                         print("Updating the best_test_acc")
#                         best_test_acc = epoch_acc
#                         best_test_genotype = copy.deepcopy(genotype)
#                         best_test_epoch = epoch
                    
#                         if parallel:
#                             save(model.module, os.path.join(args.save, args.name+'.pt'))
#                         else:
#                             save(model, os.path.join(args.save, args.name+'.pt'))
                        
#                         print("Best saved")

#             file_name = "epoch_{}".format(epoch)
#             file_name = os.path.join(args.save, "architectures", file_name)

#             logger.info("Current best dev Acc: {}, at training epoch: {}".format(best_acc, best_epoch) )
#             logger.info("Current best test Acc: {}, at training epoch: {}".format(best_test_acc, best_test_epoch) )

#         if best_acc != best_acc and num_epochs == 1 and cont_overloop < 1:
#             failsafe = True
#             logger.info('Recording a NaN Acc, training for one more epoch.')
#         else:
#             failsafe = False
            
#         cont_overloop += 1
    
#     if best_acc != best_acc:
#         best_acc = 0.0

#     if status == 'search':
#         return best_acc, best_genotype
#     else:
#         return best_test_acc,  top1_train, top5_train, top1_test, top5_test

### --------------------------------------------------------------------------
## Training tri-modal fusions.
def train_multi_track_acc(model, architect, criterion, optimizer, scheduler, dataloaders, dataset_sizes, device, num_epochs, 
                          parallel, logger, args, init_acc=0.0, status='_search'):
    """Trains and evaluates a multi-modal fusion model.

    This function implements the training loop for a tri-modal (audio, visual, RF)
    fusion model. It handles training, validation, and model saving based on
    performance on the validation/test set. It supports both standard training
    ('eval' status) and neural architecture search ('search' status).

    Args:
        model (nn.Module): The multi-modal fusion model to be trained.
        architect (Architect or None): The architecture optimizer for NAS.
        criterion: The loss function.
        optimizer: The optimizer for the model's weights.
        scheduler: The learning rate scheduler.
        dataloaders (dict): A dictionary of dataloaders for 'train', 'dev'/'test'.
        dataset_sizes (dict): A dictionary of dataset sizes for 'train', 'dev'/'test'.
        device (torch.device): The device to train on.
        num_epochs (int): The total number of epochs for training.
        parallel (bool): A flag indicating if the model is wrapped in DataParallel.
        logger: The logger for recording training progress.
        args: Command-line arguments.
        init_acc (float, optional): The initial best accuracy. Defaults to 0.0.
        status (str, optional): The training status, 'search' or 'eval'.
            Defaults to '_search'.

    Returns:
        tuple: Depending on `status`:
            - If 'search': (best_acc, best_genotype)
            - If 'eval': (best_test_acc, top1_train, top5_train, top1_test, top5_test)
    """
    best_genotype = None
    best_acc = init_acc
    best_epoch = 0
    best_test_acc = init_acc
    best_test_epoch = 0
    top1_train, top5_train, top1_test, top5_test = [], [], [], []

    for epoch in range(num_epochs):
        logger.info(f'Epoch: {epoch}')
        logger.info(f"EXP: {args.save}")

        phases = ['train', 'dev'] if status == 'search' else ['train', 'test']
        
        for phase in phases:
            model.train() if phase == 'train' else model.eval()

            list_preds, list_label = [], []
            running_loss = 0.0

            with tqdm(dataloaders[phase], desc=f"{phase} phase") as t:
                for data in t:
                    audio, image, rf, label = data
                    _input = (image.to(device).float(), audio.to(device).float(), rf.to(device).float())
                    label = label.to(device).float()

                    optimizer.zero_grad()

                    with torch.set_grad_enabled(phase == 'train'):
                        output = model(_input)
                        if isinstance(output, (tuple, list)):
                            output = output[0]

                        loss = criterion(output, label)
                        
                        if phase == 'train':
                            loss.backward()
                            optimizer.step()

                        list_preds.append(output.cpu())
                        list_label.append(label.cpu())

                    running_loss += loss.item() * image.size(0)
                    batch_acc = accuracy_score(label.cpu().numpy(), output.cpu().detach().round().numpy()) * 100
                    t.set_postfix_str(f'batch_loss: {loss.item():.03f}, batch_acc: {batch_acc:.03f}')

            epoch_loss = running_loss / dataset_sizes[phase]
            y_pred = torch.cat(list_preds, dim=0)
            y_true = torch.cat(list_label, dim=0)
            
            y_score = y_pred.clone()
            y_pred_rounded = y_pred.round()
            epoch_acc = accuracy_score(y_true.detach().numpy(), y_pred_rounded.detach().numpy()) * 100
            top5 = top_k_accuracy_score(y_true.detach().numpy(), y_score.detach().numpy(), k=5) * 100

            logger.info(f'{phase} Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}, Top-5-Acc: {top5:.4f}')

            if phase == 'train':
                top1_train.append(epoch_acc)
                top5_train.append(top5)
            elif phase == 'test':
                top1_test.append(epoch_acc)
                top5_test.append(top5)

            if phase == 'dev' and epoch_acc > best_acc:
                best_epoch, best_acc = epoch, epoch_acc
                logger.info(f"Updated best dev accuracy: {best_acc:.4f}")

            if phase == 'test' and epoch_acc > best_test_acc:
                logger.info(f"Updated best test accuracy: {epoch_acc:.4f}")
                best_test_acc, best_test_epoch = epoch_acc, epoch
                model_to_save = model.module if parallel else model
                save(model_to_save, os.path.join(args.save, f"{args.name}.pt"))
                logger.info("Best model saved.")

        logger.info(f"Current best dev Acc: {best_acc}, at epoch: {best_epoch}")
        logger.info(f"Current best test Acc: {best_test_acc}, at epoch: {best_test_epoch}")

    return (best_acc, best_genotype) if status == 'search' else (best_test_acc, top1_train, top5_train, top1_test, top5_test)

def plot_and_save_confusion_matrix(cm, labels, filename):
    """Generates, plots, and saves a confusion matrix.

    Args:
        cm (np.ndarray): The confusion matrix to plot.
        labels (list[str]): The labels for the classes.
        filename (str): The path to save the plot image.
    """
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, 
                annot_kws={"size": 16, "weight": "bold"}, linewidths=.5, square=True)
    plt.xlabel('Predicted Class', fontsize=14, weight='bold')
    plt.ylabel('True Class', fontsize=14, weight='bold')
    plt.xticks(np.arange(len(labels)) + 0.5, labels, fontsize=12, weight='bold', rotation=0)
    plt.yticks(np.arange(len(labels)) + 0.5, labels, fontsize=12, weight='bold', rotation=0)
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    plt.close()

def test_multi_track_acc(model, criterion, dataloaders, device, phase='test', warmup_iters=5, cm_filename='confusion_matrix_multi.png'):
    """Evaluates a multi-modal model and computes detailed performance metrics.

    This function runs the model on a test or validation set, calculating
    accuracy, precision, recall, F1-score, and average prediction time. It also
    generates and saves a confusion matrix plot. This version is specifically
    for tri-modal models.

    Args:
        model (nn.Module): The model to be evaluated.
        criterion: The loss function.
        dataloaders (dict): A dictionary of dataloaders.
        device (torch.device): The device to run evaluation on.
        phase (str, optional): The dataset phase to use (e.g., 'test'). Defaults to 'test'.
        warmup_iters (int, optional): Number of initial batches to skip for
            timing calculations. Defaults to 5.
        cm_filename (str, optional): Filename for the saved confusion matrix plot.
            Defaults to 'confusion_matrix_multi.png'.

    Returns:
        dict: A dictionary containing the computed performance metrics.
    """
    model.eval()
    list_preds, list_label, prediction_times = [], [], []

    with tqdm(dataloaders[phase], desc=f"{phase} phase") as t:
        for i, data in enumerate(t):
            audio, image, rf, label = data
            _input = (image.to(device).float(), audio.to(device).float(), rf.to(device).float())
            label = label.to(device).float()

            start_time = time.time()
            with torch.no_grad():
                output = model(_input)
                if isinstance(output, (tuple, list)):
                    output = output[-1]
            end_time = time.time()

            if i >= warmup_iters:
                prediction_times.append(end_time - start_time)

            list_preds.append(output.cpu())
            list_label.append(label.cpu()) 

    y_pred = torch.cat(list_preds, dim=0)
    y_true = torch.cat(list_label, dim=0)
    
    y_score = y_pred.clone()
    y_pred_rounded = y_pred.round()

    # Calculate metrics
    top1_acc = accuracy_score(y_true.numpy(), y_pred_rounded.numpy()) * 100
    top5_acc = top_k_accuracy_score(y_true.numpy(), y_score.numpy(), k=5) * 100
    precision = precision_score(y_true.numpy(), y_pred_rounded.numpy(), pos_label=0)
    avg_precision = average_precision_score(y_true.numpy(), y_score.numpy(), pos_label=0)
    recall = recall_score(y_true.numpy(), y_pred_rounded.numpy(), pos_label=0)
    f1 = f1_score(y_true.numpy(), y_pred_rounded.numpy(), pos_label=0)
    f1_macro = f1_score(y_true.numpy(), y_pred_rounded.numpy(), average='macro')
    avg_pred_time = np.mean(prediction_times) if prediction_times else float('nan')

    # Plot and save confusion matrix
    cm = confusion_matrix(y_true.numpy(), y_pred_rounded.numpy())
    print(f"Confusion Matrix:\n{cm}")
    plot_and_save_confusion_matrix(cm, ['Drone', 'Non-Drone'], cm_filename)
    
    return {
        'top-1_acc': top1_acc, 'top-5_acc': top5_acc, 'precision': precision,
        'average_precision': avg_precision, 'recall': recall, 'f1_score': f1,
        'f1_macro': f1_macro, 'avg_prediction_time': avg_pred_time
    }

class Architect(object):
    """Manages the optimization of a model's architecture in a NAS context.

    This class handles the backward pass and optimization step for the
    architectural parameters of a model, separate from the model's weights.

    Args:
        model (nn.Module): The model with architectural parameters to be optimized.
        args (argparse.Namespace): Command-line arguments, including weight decay.
        criterion: The loss function used to evaluate the architecture.
        optimizer: The optimizer for the architectural parameters.
    """
    def __init__(self, model, args, criterion, optimizer):
        self.network_weight_decay = args.weight_decay
        self.criterion = criterion
        self.model = model
        self.optimizer = optimizer
    
    def log_learning_rate(self, logger):
        """Logs the current learning rate of the architecture optimizer."""
        lr = self.optimizer.param_groups[0]['lr']
        logger.info(f"Architecture Learning Rate: {lr}")
    
    def step(self, input_valid, target_valid, logger):
        """Performs a single optimization step for the architecture.

        This involves a forward pass on the validation data, a backward pass to
        compute gradients for the architectural parameters, and an optimizer step.

        Args:
            input_valid (torch.Tensor): The input data from the validation set.
            target_valid (torch.Tensor): The corresponding labels.
            logger: The logger for recording information.
        """
        self.optimizer.zero_grad()
        self._backward_step(input_valid, target_valid)
        self.optimizer.step()

    def _backward_step(self, input_valid, target_valid):
        """Computes the loss and performs the backward pass."""
        logits = self.model(input_valid)
        loss = self.criterion(logits, target_valid)
        loss.backward()
