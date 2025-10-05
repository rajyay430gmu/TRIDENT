import os, torch, copy
from tqdm import tqdm
import utils.scheduler as sc
from utils.functions import count_parameters, save
from sklearn.metrics import accuracy_score, top_k_accuracy_score
from sklearn.metrics import precision_score,precision_recall_curve, average_precision_score, f1_score, recall_score, confusion_matrix
import time 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, accuracy_score, average_precision_score, recall_score, f1_score, top_k_accuracy_score
from tqdm import tqdm
import time


def train_uni_track_acc(model, architect, criterion, optimizer, scheduler, dataloaders, dataset_sizes, device, num_epochs, 
                                parallel, logger, args, init_acc=0.0, status='_search', modal_num=0):
    """Trains and evaluates a unimodal model, tracking accuracy and saving the best model.

    This function handles the complete training loop, including training and validation
    phases. It is designed to work in two main modes: 'search' for neural
    architecture search, where an `architect` updates the model structure, and
    'eval' for standard training of a fixed architecture.

    Args:
        model (nn.Module): The model to be trained.
        architect (Architect or None): The architecture optimizer for NAS.
        criterion: The loss function.
        optimizer: The optimizer for the model's weights.
        scheduler: The learning rate scheduler.
        dataloaders (dict): A dictionary of dataloaders for 'train', 'dev'/'test'.
        dataset_sizes (dict): A dictionary of dataset sizes for 'train', 'dev'/'test'.
        device (torch.device): The device to train on (e.g., 'cuda' or 'cpu').
        num_epochs (int): The total number of epochs to train.
        parallel (bool): A flag indicating if the model is wrapped in DataParallel.
        logger: The logger for recording training progress.
        args: Command-line arguments.
        init_acc (float, optional): The initial best accuracy. Defaults to 0.0.
        status (str, optional): The training status, 'search' or 'eval'.
            Defaults to '_search'.
        modal_num (int, optional): The index of the modality's data in the
            dataloader's output tuple. Defaults to 0.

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

    failsafe = True
    cont_overloop = 0
    while failsafe:
        for epoch in range(num_epochs):
            logger.info(f'Epoch: {epoch}')
            logger.info(f"EXP: {args.save}")

            phases = ['train', 'dev'] if status == 'search' else ['train', 'test']
            
            for phase in phases:
                if phase == 'train':
                    if not isinstance(scheduler, sc.LRCosineAnnealingScheduler):
                        scheduler.step()
                    if architect is not None:
                        architect.log_learning_rate(logger)
                    model.train()
                else:
                    model.eval()

                list_preds, list_label = [], []
                running_loss = 0.0

                with tqdm(dataloaders[phase]) as t:
                    for data in dataloaders[phase]:
                        image, label = data[modal_num], data[-1]
                        image, label = image.to(device).float(), label.to(device).float()

                        if status == 'search' and phase in ['dev', 'test']:
                            architect.step(image, label, logger)
        
                        optimizer.zero_grad()
        
                        with torch.set_grad_enabled(phase == 'train' or (phase == 'dev' and status == 'eval')):
                            output = model(image)[-1]
                            if isinstance(output, (tuple, list)):
                                output = output[-1]
                                                         
                            loss = criterion(output, label)
                            preds_th = output

                            if phase == 'train' or (phase == 'dev' and status == 'eval'):
                                if isinstance(scheduler, sc.LRCosineAnnealingScheduler):
                                    scheduler.step()
                                    scheduler.update_optimizer(optimizer)
                                loss.backward()
                                optimizer.step()
                            
                            list_preds.append(preds_th.cpu())
                            list_label.append(label.cpu())

                        running_loss += loss.item() * image.size(0)
                        batch_pred_th = preds_th.data.cpu().round()
                        batch_true = label.data.cpu().numpy()
                        batch_acc = accuracy_score(batch_true, batch_pred_th.numpy()) * 100
                        t.set_postfix_str(f'batch_loss: {loss.item():.03f}, batch_acc: {batch_acc:.03f}')
                        t.update()
                            
                epoch_loss = running_loss / dataset_sizes[phase]
                
                y_pred = torch.cat(list_preds, dim=0)
                y_true = torch.cat(list_label, dim=0)
                
                y_score = y_pred.clone()
                y_pred = y_pred.round()
                epoch_acc = accuracy_score(y_true.detach().numpy(), y_pred.detach().numpy()) * 100
                top5 = top_k_accuracy_score(y_true.detach().numpy(), y_score.detach().numpy(), k=5) * 100
                              
                logger.info(f'{phase} Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}, Top-5-Acc: {top5:.4f}')
                
                if phase == 'train':
                    top1_train.append(epoch_acc)
                    top5_train.append(top5)
                elif phase == 'test':
                    top1_test.append(epoch_acc)
                    top5_test.append(top5)
                
                genotype = model.module.genotype() if parallel else 0
                logger.info(str(genotype))

                if phase == 'train' and epoch_loss != epoch_loss:
                    logger.info("NaN loss during training, escaping")
                    return best_acc
                
                if phase == 'dev' and epoch_acc > best_acc:
                    best_epoch, best_acc = epoch, epoch_acc
                    logger.info(f"Updated best_dev_acc to {best_acc:.4f}")

                if phase == 'test' and epoch_acc > best_test_acc:
                    logger.info(f"Updating best_test_acc to {epoch_acc:.4f}")
                    best_test_acc, best_test_epoch = epoch_acc, epoch
                    best_test_genotype = copy.deepcopy(genotype)
                    
                    model_to_save = model.module if parallel else model
                    save(model_to_save, os.path.join(args.save, f'{args.name}.pt'))
                    logger.info("Best model saved")

            logger.info(f"Current best dev Acc: {best_acc}, at epoch: {best_epoch}")
            logger.info(f"Current best test Acc: {best_test_acc}, at epoch: {best_test_epoch}")

        if best_acc != best_acc and num_epochs == 1 and cont_overloop < 1:
            failsafe, cont_overloop = True, cont_overloop + 1
            logger.info('Recording a NaN Acc, training for one more epoch.')
        else:
            failsafe = False
    
    if best_acc != best_acc: best_acc = 0.0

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

def test_uni_track_acc(model, criterion, dataloaders, device, phase='test', status='eval', modal_num=0, warmup_iters=5, cm_filename='confusion_matrix.png'):
    """Evaluates a unimodal model and computes detailed performance metrics.

    This function runs the model on a test or validation set, calculating
    accuracy, precision, recall, F1-score, and average prediction time. It also
    generates and saves a confusion matrix plot.

    Args:
        model (nn.Module): The model to be evaluated.
        criterion: The loss function.
        dataloaders (dict): A dictionary of dataloaders.
        device (torch.device): The device to run evaluation on.
        phase (str, optional): The dataset phase to use (e.g., 'test'). Defaults to 'test'.
        status (str, optional): The evaluation status. Defaults to 'eval'.
        modal_num (int, optional): The index of the modality's data in the
            dataloader's output tuple. Defaults to 0.
        warmup_iters (int, optional): Number of initial batches to skip for
            timing calculations. Defaults to 5.
        cm_filename (str, optional): Filename for the saved confusion matrix plot.
            Defaults to 'confusion_matrix.png'.

    Returns:
        dict: A dictionary containing the computed performance metrics.
    """
    model.eval()
    list_preds, list_label, prediction_times = [], [], []

    print(f"Number of samples in the {phase} dataset: {len(dataloaders[phase].dataset)}")

    with tqdm(dataloaders[phase], desc=f"{phase} phase") as t:
        for i, data in enumerate(t):
            image, label = data[modal_num], data[-1]
            image, label = image.to(device).float(), label.to(device).float()

            start_time = time.time()
            with torch.no_grad():
                output = model(image)[-1]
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