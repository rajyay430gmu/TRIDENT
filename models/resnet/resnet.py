import torch.nn as nn
import math
import torch

model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
}

K_1st_CONV = 3


class ResNet(nn.Module):
    """A generic ResNet implementation for processing 3D (spatio-temporal) data.

    This class builds a ResNet architecture from a given list of block types and
    layer configurations. It is designed to be flexible, allowing for a mix of
    2D and 3D convolutions by dynamically reshaping the input tensor.
    """
    def __init__(self, list_block, layers, **kwargs):
        """Initializes the ResNet model.

        Args:
            list_block (list[nn.Module]): A list of block classes
                (e.g., Bottleneck3D) to be used for each layer.
            layers (list[int]): A list of integers specifying the number of
                blocks in each of the four layers.
            **kwargs: Additional keyword arguments (not currently used).
        """
        self.inplanes = 64
        self.input_dim = 4
        super(ResNet, self).__init__()
        self._first_conv()
        self.relu = nn.ReLU(inplace=True)
        self.list_channels = [64, 128, 256, 512]
        self.layer1 = self._make_layer(list_block[0], self.list_channels[0], layers[0])
        self.layer2 = self._make_layer(list_block[1], self.list_channels[1], layers[1], stride=2)
        self.layer3 = self._make_layer(list_block[2], self.list_channels[2], layers[2], stride=2)
        self.layer4 = self._make_layer(list_block[3], self.list_channels[3], layers[3], stride=2)
        self.out_dim = 5

        # Initialize weights
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Conv2d)):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, (nn.BatchNorm3d, nn.BatchNorm2d)):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _first_conv(self):
        """Initializes the first convolutional layer of the network."""
        self.conv1 = nn.Conv2d(3, 64,
                               kernel_size=(7, 7),
                               stride=(2, 2),
                               padding=(3, 3),
                               bias=False)
        self.maxpool = nn.MaxPool2d(kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
        self.bn1 = nn.BatchNorm2d(64)
        self.input_dim = 4

    def _make_layer(self, block, planes, blocks, stride=1, dilation=1):
        """Builds a ResNet layer composed of multiple residual blocks.

        Args:
            block (nn.Module): The class of the residual block to use.
            planes (int): The number of output channels for the blocks.
            blocks (int): The number of blocks to stack in this layer.
            stride (int, optional): The stride for the first block, used for
                downsampling. Defaults to 1.
            dilation (int, optional): The dilation rate for convolutions.
                Defaults to 1.

        Returns:
            nn.Sequential: A sequential container of the created blocks.
        """
        downsample = None

        # Adapt stride for 3D convolutions
        stride_3d = (1, stride, stride)

        if stride != 1 or self.inplanes != planes * block.expansion:
            conv, batchnorm = nn.Conv3d, nn.BatchNorm3d
            downsample = nn.Sequential(
                conv(self.inplanes, planes * block.expansion,
                     kernel_size=1, stride=stride_3d, bias=False, dilation=dilation),
                batchnorm(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride_3d, downsample, dilation))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def get_feature_maps(self, x):
        """Performs the forward pass and returns intermediate feature maps.

        Args:
            x (torch.Tensor): The input tensor of shape (B, C, T, H, W).

        Returns:
            tuple: A tuple containing the feature maps from each of the four
                   ResNet layers (fm1, fm2, fm3, final_fm).
        """
        B, C, T, W, H = x.size()

        # Reshape for initial 2D convolution
        x = transform_input(x, self.input_dim, T=T)

        # First convolution
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # Layer 1
        x = transform_input(x, self.layer1[0].input_dim, T=T)
        x = self.layer1(x)
        fm1 = x

        # Layer 2
        x = transform_input(x, self.layer2[0].input_dim, T=T)
        x = self.layer2(x)
        fm2 = x

        # Layer 3
        x = transform_input(x, self.layer3[0].input_dim, T=T)
        x = self.layer3(x)
        fm3 = x

        # Layer 4
        x = transform_input(x, self.layer4[0].input_dim, T=T)
        x = self.layer4(x)
        final_fm = transform_input(x, self.out_dim, T=T)

        return fm1, fm2, fm3, final_fm


def transform_input(x, dim, T=12):
    """Reshapes a tensor between 4D and 5D for mixed 2D/3D convolutions.

    This function reshapes the input tensor `x` to match the expected dimension
    `dim` of the next layer. It handles the conversion from 5D (B, C, T, H, W)
    to 4D (B*T, C, H, W) for 2D convolutions, and vice versa.

    Args:
        x (torch.Tensor): The input tensor.
        dim (int): The target number of dimensions (4 or 5).
        T (int, optional): The temporal length, required when converting from
            4D to 5D. Defaults to 12.

    Returns:
        torch.Tensor: The reshaped tensor.
    """
    diff = len(x.size()) - dim

    if diff > 0:  # 5D -> 4D
        B, C, T, W, H = x.size()
        x = x.transpose(1, 2).contiguous()
        x = x.view(-1, C, W, H)
    elif diff < 0:  # 4D -> 5D
        _, C, W, H = x.size()
        x = x.view(-1, T, C, W, H)
        x = x.transpose(1, 2)

    return x