import numpy as np

class LRCosineAnnealingScheduler():
    """Implements a cosine annealing learning rate scheduler with restarts.

    This scheduler adjusts the learning rate following a cosine curve between a
    maximum and minimum value over a specified period. It supports "restarts,"
    where the annealing period is multiplied by a factor after completion.

    Attributes:
        eta_min (float): The minimum learning rate.
        eta_max (float): The maximum learning rate.
        Ti (int): The initial number of epochs for the first restart cycle.
        Tcur (float): The current epoch within the restart cycle.
        nbpe (int): The number of batches per epoch.
        iteration_counter (float): The total number of iterations processed.
        eta (float): The current learning rate.
        Tm (int): The multiplier for the restart period.
    """

    def __init__(self, eta_max, eta_min, Ti, Tmultiplier, num_batches_per_epoch):
        """Initializes the LRCosineAnnealingScheduler.

        Args:
            eta_max (float): The maximum learning rate.
            eta_min (float): The minimum learning rate.
            Ti (int): The initial number of epochs for the first restart cycle.
            Tmultiplier (int): The factor by which to multiply Ti after each
                restart.
            num_batches_per_epoch (int): The number of batches in a training
                epoch.
        """
        self.eta_min = eta_min
        self.eta_max = eta_max
        self.Ti = Ti
        self.Tcur = 0.0
        self.nbpe = num_batches_per_epoch
        self.iteration_counter = 0.0
        self.eta = eta_max
        self.Tm = Tmultiplier

    def _compute_rule(self):
        """Computes the learning rate based on the cosine annealing formula."""
        self.eta = self.eta_min + 0.5 * (self.eta_max - self.eta_min) * (1 + np.cos(np.pi * self.Tcur / self.Ti))
        return self.eta

    def step(self):
        """Performs a single step of the scheduler, updating the learning rate.

        This method should be called after each batch. When a cycle completes,
        it resets the counters and scales the cycle length for the next restart.

        Returns:
            float: The newly computed learning rate.
        """
        self.Tcur = self.iteration_counter / self.nbpe
        self.iteration_counter = self.iteration_counter + 1.0
        eta = self._compute_rule()

        if eta <= self.eta_min + 1e-10:
            self.Tcur = 0
            self.Ti = self.Ti * self.Tm
            self.iteration_counter = 0

        return eta

    def update_optimizer(self, optimizer):
        """Updates the learning rate of the associated optimizer.

        Args:
            optimizer (torch.optim.Optimizer): The optimizer whose learning rate
                needs to be updated.
        """
        state_dict = optimizer.state_dict()
        for param_group in state_dict['param_groups']:
            param_group['lr'] = self.eta
        optimizer.load_state_dict(state_dict)

class FixedScheduler():
    """A scheduler that maintains a constant learning rate.

    This class provides a fixed learning rate throughout the training process,
    serving as a baseline or for scenarios where learning rate decay is not
    desired.

    Attributes:
        lr (float): The constant learning rate.
    """

    def __init__(self, lr):
        """Initializes the FixedScheduler.

        Args:
            lr (float): The learning rate to be held constant.
        """
        self.lr = lr

    def step(self):
        """Returns the constant learning rate.

        This method is called at each step but does not change the learning rate.

        Returns:
            float: The constant learning rate.
        """
        return self.lr

    def update_optimizer(self, optimizer):
        """Updates the learning rate of the associated optimizer.

        Args:
            optimizer (torch.optim.Optimizer): The optimizer whose learning rate
                needs to be updated to the fixed value.
        """
        state_dict = optimizer.state_dict()
        for param_group in state_dict['param_groups']:
            param_group['lr'] = self.lr
        optimizer.load_state_dict(state_dict)