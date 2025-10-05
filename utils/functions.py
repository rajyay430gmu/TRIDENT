import torch
import numpy as np

def str_config(config):
    """Converts a model's layer configuration into a descriptive string.

    This function takes a list of tuples, where each tuple represents a layer's
    parameters (e.g., filter count, kernel size), and serializes it into a
    single underscore-separated string.

    Args:
        config (list of tuple): A list where each tuple defines a layer's
            configuration.

    Returns:
        str: A string representing the model's configuration.
    """
    config_string = ""
    for tpl in config:
        tpl_str = "-".join(str(x) for x in tpl)
        config_string += tpl_str + "_"

    config_string = config_string.rstrip("_")
    return(config_string)



def count_parameters(model):
    """Calculates the total number of trainable parameters in a PyTorch model.

    This function iterates through all named parameters in the model, ignoring
    any auxiliary parameters, and computes the total count.

    Args:
        model (torch.nn.Module): The PyTorch model whose parameters are to be
            counted.

    Returns:
        int: The total number of trainable parameters.
    """
    return np.sum(np.prod(v.size()) for name, v in model.named_parameters() if "auxiliary" not in name)


def save(model, model_path):
    """Saves a PyTorch model's state dictionary to a specified file path.

    Args:
        model (torch.nn.Module): The PyTorch model to be saved.
        model_path (str): The file path where the model's state dictionary
            will be saved.
    """
    torch.save(model.state_dict(), model_path)
