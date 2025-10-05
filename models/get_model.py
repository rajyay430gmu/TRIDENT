from .unimodel_seq import Visual_ResNet, Visual_MobileNet
from .unimodel_audio import Audio_Net, GP_VGG

def get_model(name, n_classes, m=None):
    """A factory function to create and return a specified model instance.

    This function acts as a single point of entry for creating different
    unimodal models used in the TRIDENT framework. It simplifies model
    instantiation by mapping a string name to the corresponding model class.

    Args:
        name (str): The name of the model to create. Supported names include
            'resnet', 'mobilenet', 'lenet', and 'vgg'.
        n_classes (int): The number of output classes for the model's
            classifier.
        m (int or None, optional): A parameter required for ResNet models,
            typically representing the depth or variant. Defaults to None.

    Returns:
        torch.nn.Module: An instance of the requested model.

    Raises:
        ValueError: If the model `name` is not recognized or if `m` is not
            provided for a ResNet model.
    """
    if name.startswith('resnet'):
        if m is None:
            raise ValueError("Parameter 'm' is required for ResNet models.")
        return Visual_ResNet(name=name, n_classes=n_classes, m=m)
    elif name.startswith('mobilenet'):
        return Visual_MobileNet(n_classes=n_classes)
    elif name.startswith('lenet'):
        return Audio_Net(n_classes=n_classes)
    elif name.startswith('vgg'):
        return GP_VGG(n_classes=n_classes)
    else:
        raise ValueError(f"Unknown model name: {name}")
