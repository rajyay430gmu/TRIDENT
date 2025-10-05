import torch
import torch.nn as nn
import torch.nn.functional as F
from .inflated_resnet import inflated_resnet

class Visual_ResNet(nn.Module):
    """A model for sequential visual or RF data using an inflated 3D ResNet.

    This class wraps an inflated 3D ResNet, processing sequences of images
    (e.g., video frames or RF spectrograms). It extracts feature maps from
    intermediate layers of the ResNet and applies temporal pooling to the
    final feature map before classification.
    """
    def __init__(self, name, m=3, n_classes=2):
        """Initializes the Visual_ResNet model.

        Args:
            name (str): The name of the ResNet base architecture (e.g., 'resnet10').
            m (int, optional): The temporal dimension for the final average
                pooling layer. This should match the sequence length of the input.
                Defaults to 3 (for RF data). For visual data, 30 is typical.
            n_classes (int, optional): The number of output classes. Defaults to 2.
        """
        super(Visual_ResNet, self).__init__()
        self.cnn = inflated_resnet(name)
        self.avgpool_Tx7x7 = nn.AvgPool3d((m, 4, 4))
        self.D = 2048
        self.classifier = nn.Sequential(
            nn.Linear(self.D, n_classes-1),
            nn.Sigmoid()
        )

    def temporal_pooling(self, x):
        """Applies 3D average pooling to the feature map.

        Args:
            x (torch.Tensor): The input feature map from the CNN.

        Returns:
            torch.Tensor: The temporally pooled feature vector.
        """
        B, D, T, W, H = x.size()
        if self.D == D:
            final_representation = self.avgpool_Tx7x7(x)
            final_representation = final_representation.view(B, self.D)
            return final_representation
        else:
            print(f"Temporal pooling is not possible due to invalid channels dimensions: {self.D}, {D}")
            return None

    def forward(self, x):
        """Performs the forward pass through the inflated ResNet.

        Args:
            x (torch.Tensor): The input tensor of shape
                (batch, time, channels, width, height).

        Returns:
            tuple: A tuple containing intermediate feature maps (out_1 to out_4),
                   the pooled feature vector (out_5), and the final
                   classification output (out).
        """
        # Reshape input to (B, C, T, W, H) for 3D ResNet
        B, T, C, W, H = x.size()
        x = x.permute(0, 2, 1, 3, 4).contiguous()

        # Inflated ResNet feature extraction
        out_1, out_2, out_3, out_4 = self.cnn.get_feature_maps(x)

        # Temporal pooling
        out_5 = self.temporal_pooling(out_4)

        # Classifier
        out = self.classifier(out_5)

        return out_1, out_2, out_3, out_4, out_5, out.squeeze()

class GlobalPooling2D(nn.Module):
    """Performs global average pooling on a 2D feature map."""
    def __init__(self):
        super(GlobalPooling2D, self).__init__()

    def forward(self, x):
        """Applies global average pooling.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Pooled tensor.
        """
        x = x.view(x.size(0), x.size(1), -1)
        x = torch.mean(x, 2)
        x = x.view(x.size(0), -1)
        return x

class ConvBNReLU3D(nn.Module):
    """A basic 3D convolutional block: Conv3D -> BatchNorm3D -> ReLU6."""
    def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, padding=1):
        """Initializes the ConvBNReLU3D block.

        Args:
            in_planes (int): Number of input channels.
            out_planes (int): Number of output channels.
            kernel_size (int, optional): Kernel size. Defaults to 3.
            stride (int, optional): Stride. Defaults to 1.
            padding (int, optional): Padding. Defaults to 1.
        """
        super(ConvBNReLU3D, self).__init__()
        self.conv = nn.Conv3d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm3d(out_planes)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        """Performs the forward pass through the block.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        return self.relu(self.bn(self.conv(x)))


class Visual_MobileNet(nn.Module):
    """A lightweight 3D CNN for visual data, inspired by MobileNet.

    This model is composed of a series of 3D convolutional blocks
    (`ConvBNReLU3D`) designed for efficient processing of sequential data.
    """
    def __init__(self, n_classes=2):
        """Initializes the Visual_MobileNet model.

        Args:
            n_classes (int, optional): The number of output classes.
                Defaults to 2.
        """
        super(Visual_MobileNet, self).__init__()
        self.conv1 = ConvBNReLU3D(3, 32, stride=2)
        self.conv_blocks = nn.Sequential(
            ConvBNReLU3D(32, 64, stride=2),
            ConvBNReLU3D(64, 128, stride=2),
            ConvBNReLU3D(128, 128),
            ConvBNReLU3D(128, 256, stride=2),
            ConvBNReLU3D(256, 256),
            ConvBNReLU3D(256, 512, stride=2),
            *[ConvBNReLU3D(512, 512) for _ in range(5)],
            ConvBNReLU3D(512, 1024, stride=2),
            ConvBNReLU3D(1024, 1024)
        )
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(256, n_classes-1),
            nn.Sigmoid()
        )

    def forward(self, x):
        """Performs the forward pass through the 3D MobileNet-like architecture.

        Args:
            x (torch.Tensor): The input tensor of shape
                (batch, time, channels, width, height).

        Returns:
            tuple: A tuple containing intermediate feature maps (out_1 to out_5)
                   and the final classification output (out).
        """
        x = x.permute(0, 2, 1, 3, 4) 
        x = self.conv1(x)
        out_1 = self.conv_blocks[0](x)
        out_2 = self.conv_blocks[1](out_1)
        out_3 = self.conv_blocks[2](out_2)
        out_4 = self.conv_blocks[3](out_3)
        out_5 = self.conv_blocks[4](out_4)
        x = self.avg_pool(out_5)
        x = torch.flatten(x, 1)
        out = self.fc(x)
        return out_1, out_2, out_3, out_4, out_5, out.squeeze()



if __name__ == '__main__':

    model = Visual_ResNet()
    model = Visual_MobileNet()
    print(model(torch.rand(6, 30, 3, 112, 112))[-1])
