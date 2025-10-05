import torch.nn as nn


class Bottleneck3D(nn.Module):
    """A 3D bottleneck block for ResNet architectures.

    This block is the fundamental building unit for deeper ResNet models,
    adapted for 3D (spatio-temporal) inputs. It consists of three 3D
    convolutional layers: a 1x1x1 conv to reduce channels, a 3x3x3 conv for
    feature extraction, and another 1x1x1 conv to restore channels. A residual
    connection is added from the input to the output.

    Attributes:
        expansion (int): The factor by which the number of channels is
            expanded in the final convolution of the block. Set to 4.
    """
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, dilation=1):
        """Initializes the Bottleneck3D block.

        Args:
            inplanes (int): The number of input channels.
            planes (int): The number of channels in the intermediate (3x3x3)
                convolution. The output channels will be `planes * self.expansion`.
            stride (tuple or int, optional): The stride for the 3x3x3 convolution.
                Used for spatial downsampling. Defaults to 1.
            downsample (nn.Module, optional): A module to be used to downsample
                the residual connection to match the output dimensions.
                Defaults to None.
            dilation (int, optional): The dilation rate for the 3x3x3 convolution.
                Defaults to 1.
        """
        super(Bottleneck3D, self).__init__()
        self.conv1 = nn.Conv3d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = nn.Conv3d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False, dilation=(1, dilation, dilation))
        self.bn2 = nn.BatchNorm3d(planes)
        self.conv3 = nn.Conv3d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm3d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.input_dim = 5
        self.dilation = dilation

    def forward(self, x):
        """Performs the forward pass through the bottleneck block.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor of the block.
        """
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out