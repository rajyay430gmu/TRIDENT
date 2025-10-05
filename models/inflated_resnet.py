import torch
from .resnet.bottleneck import Bottleneck3D
from .resnet.resnet import ResNet, model_urls

import torch.utils.model_zoo as model_zoo

def inflated_resnet(name, **kwargs):
    """Creates a 3D ResNet model with weights inflated from a 2D counterpart.

    This function constructs a 3D ResNet using 3D bottleneck blocks and
    configures it based on the specified ResNet variant name.

    Args:
        name (str): The name of the ResNet variant (e.g., 'resnet10',
            'resnet18', 'resnet34').
        **kwargs: Additional keyword arguments passed to the `ResNet` constructor.

    Returns:
        ResNet: An instance of the 3D ResNet model.

    Raises:
        NotImplementedError: If the specified `name` is not supported.
    """
    list_block = [Bottleneck3D, Bottleneck3D, Bottleneck3D, Bottleneck3D]
    
    if name == 'resnet10':
        list_layers = [1, 1, 1, 1]
    elif name == 'resnet18':
        list_layers = [2, 2, 2, 2]
    elif name == 'resnet34':
        list_layers = [3, 4, 6, 3]
    else:
        raise NotImplementedError

    # Create the model
    model = ResNet(list_block,
                   list_layers,
                   **kwargs)

    return model

def _inflate_weight(w, new_temporal_size, inflation='center'):
    """Inflates a 2D convolution weight tensor to a 3D weight tensor.

    This is done by repeating the 2D weights along a new temporal dimension.

    Args:
        w (torch.Tensor): The 2D weight tensor.
        new_temporal_size (int): The desired size of the temporal dimension.
        inflation (str, optional): The inflation method. 'center' places the
            weights in the middle frame, while 'mean' averages them across
            all frames. Defaults to 'center'.

    Returns:
        torch.Tensor: The inflated 3D weight tensor.
    """
    w_up = w.unsqueeze(2).repeat(1, 1, new_temporal_size, 1, 1)
    if inflation == 'center':
        w_up = central_inflate_3D_conv(w_up)
    elif inflation == 'mean':
        w_up /= new_temporal_size
    return w_up


def central_inflate_3D_conv(w):
    """Performs central inflation on a 3D convolution weight tensor.

    It zeros out all temporal frames except for the central one, effectively
    making the 3D convolution act like a 2D convolution on the center frame.

    Args:
        w (torch.Tensor): The 3D weight tensor, typically already repeated
            along the temporal dimension.

    Returns:
        torch.Tensor: The centrally inflated 3D weight tensor.
    """
    new_temporal_size = w.size(2)
    middle_timestep = int(new_temporal_size / 2.)
    before, after = list(range(middle_timestep)), list(range(middle_timestep + 1, new_temporal_size))
    if len(before) > 0:
        w[:, :, before] = torch.zeros_like(w[:, :, before])
    if len(after):
        w[:, :, after] = torch.zeros_like(w[:, :, after])
    return w


def _update_pretrained_weights(model, pretrained_W, inflation='center'):
    """Updates a pre-trained state dictionary by inflating 2D weights to 3D.

    This function iterates through a pre-trained 2D model's state dictionary,
    inflates the convolutional weights for use in a 3D model, and discards
    mismatched layers (like the fully connected classifier).

    Args:
        model (nn.Module): The target 3D model.
        pretrained_W (dict): The state dictionary from the pre-trained 2D model.
        inflation (str, optional): The inflation method ('center' or 'mean').
            Defaults to 'center'.

    Returns:
        dict: An updated state dictionary suitable for the 3D model.
    """
    pretrained_W_updated = pretrained_W.copy()
    model_dict = model.state_dict()
    for k, v in pretrained_W.items():
        if k in model_dict.keys():
            if len(model_dict[k].shape) == 5:
                new_temporal_size = model_dict[k].size(2)
                v_updated = _inflate_weight(v, new_temporal_size, inflation)
            else:
                v_updated = v

            if isinstance(v, torch.autograd.Variable):
                pretrained_W_updated.update({k: v_updated.data})
            else:
                pretrained_W_updated.update({k: v_updated})
        elif "fc.weight" in k or "fc.bias" in k:
            pretrained_W_updated.pop(k, None)
        else:
            print('{} cannot be init with Imagenet weights'.format(k))

    model_dict.update(pretrained_W_updated)
    return model_dict


def _keep_only_existing_keys(model, pretrained_weights_inflated):
    """Filters a state dictionary to keep only keys present in the model.

    Args:
        model (nn.Module): The model defining the target keys.
        pretrained_weights_inflated (dict): The state dictionary to be filtered.

    Returns:
        dict: A filtered state dictionary containing only keys that exist
              in the model's state_dict.
    """
    model_dict = model.state_dict()
    for k, v in model_dict.items():
        if k in pretrained_weights_inflated.keys():
            model_dict[k] = pretrained_weights_inflated[k]
    return model_dict


def load_pretrained_2D_weights(arch, model, inflation):
    """Loads pre-trained 2D ImageNet weights into a 3D model.

    This function orchestrates the process of fetching pre-trained 2D weights,
    inflating them to 3D, and loading them into the specified 3D model.

    Args:
        arch (str): The architecture name of the pre-trained 2D model
            (e.g., 'resnet50').
        model (nn.Module): The target 3D model instance.
        inflation (str): The inflation method to use ('center' or 'mean').
    """
    pretrained_weights = model_zoo.load_url(model_urls[arch])
    pretrained_weights_inflated = _update_pretrained_weights(model, pretrained_weights, inflation)
    model.load_state_dict(pretrained_weights_inflated)
    print(f"---> Imagenet initialization - 3D from 2D (inflation = {inflation})")
