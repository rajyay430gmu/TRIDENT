import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class Identity(nn.Module):
    """An identity layer that passes its input through unchanged."""
    def forward(self, inputs):
        """Passes the input through unchanged.

        Args:
            inputs (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The unchanged input tensor.
        """
        return inputs

class Tensor1DLateralPadding(nn.Module):
    """Pads a 1D tensor on the right side with zeros.

    Args:
        pad (int): The amount of padding to add.
    """
    def __init__(self, pad):
        super(Tensor1DLateralPadding, self).__init__()
        self.pad = pad

    def forward(self, inputs):
        """Applies right-sided padding to the input tensor.

        Args:
            inputs (torch.Tensor): The input tensor of shape (batch, length).

        Returns:
            torch.Tensor: The padded tensor.
        """
        sz = inputs.size()
        padding = torch.autograd.Variable(torch.zeros(sz[0], self.pad), requires_grad=False)
        if inputs.is_cuda:
            padding = padding.cuda()

        padded = torch.cat((inputs, padding), 1)
        return padded

class ChannelPadding(nn.Module):
    """Pads a 4D tensor along the channel dimension with zeros.

    Args:
        pad (int): The number of zero-channels to add.
    """
    def __init__(self, pad):
        super(ChannelPadding, self).__init__()
        self.pad = pad

    def forward(self, inputs):
        """Applies channel padding to the input tensor.

        Args:
            inputs (torch.Tensor): The input tensor of shape
                (batch, channels, height, width).

        Returns:
            torch.Tensor: The tensor with padded channels.
        """
        sz = inputs.size()
        padding = torch.autograd.Variable(torch.zeros(sz[0], self.pad, sz[2], sz[3]), requires_grad=False)
        if inputs.is_cuda:
            padding = padding.cuda()

        padded = torch.cat((inputs, padding), 1)
        return padded

class GlobalPooling2D(nn.Module):
    """Performs global average pooling on a 2D feature map."""
    def __init__(self):
        super(GlobalPooling2D, self).__init__()

    def forward(self, x):
        """Applies global average pooling.

        Args:
            x (torch.Tensor): The input tensor of shape
                (batch, channels, height, width).

        Returns:
            torch.Tensor: The pooled tensor of shape (batch, channels).
        """
        x = x.view(x.size(0), x.size(1), -1)
        x = torch.mean(x, 2)
        x = x.view(x.size(0), -1)
        return x

class ReshapeInputLayer(nn.Module):
    """Reshapes and preprocesses an input tensor to a target shape.

    This layer uses pooling, interpolation, and a 1D convolution to transform
    the input tensor to a fixed channel and length dimension.

    Args:
        C_in (int): Number of input channels.
        C (int): Number of output channels.
        L (int): Target length of the output tensor.
        args (argparse.Namespace): Command-line arguments, including dropout rate.
    """
    def __init__(self, C_in, C, L, args):
        super(ReshapeInputLayer, self).__init__()
        self.C = C
        self.L = L
        self.conv = nn.Conv1d(C_in, self.C, 1, 1)
        self.bn = nn.BatchNorm1d(self.C)
        self.pool = nn.AdaptiveMaxPool2d((self.L, 1))
        self.dropout = nn.Dropout(args.drpt)

    def forward(self, x):
        """Applies the reshaping and preprocessing.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The transformed output tensor.
        """
        out = x.unsqueeze(-1)
        out = out.view(out.size(0), out.size(1), out.size(2), -1)

        # pool the spatial
        out = self.pool(out)
        out = out.view(out.size(0), out.size(1), -1)

        # interpolate the temporal
        out = F.interpolate(out, self.L)
        out = self.conv(out)
        out = self.bn(out)
        out = F.relu(out)
        out = self.dropout(out)

        return out

class Mish(nn.Module):
    """Implements the Mish activation function."""
    def __init__(self):
        super().__init__()

    def forward(self, x):
        """Applies the Mish activation function.

        Mish(x) = x * tanh(softplus(x))

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The activated tensor.
        """
        out = x * (torch.tanh(F.softplus(x)))
        return out 

class GlobalPooling1D(nn.Module):
    """Performs global average pooling on a 1D feature map."""
    def __init__(self):
        super(GlobalPooling1D, self).__init__()

    def forward(self, x):
        """Applies global average pooling.

        Args:
            x (torch.Tensor): The input tensor of shape (batch, channels, length).

        Returns:
            torch.Tensor: The pooled tensor of shape (batch, channels).
        """
        x = torch.mean(x, 2)
        return x

class Maxout(nn.Module):
    """Implements the Maxout activation function.

    Maxout partitions the output of a linear layer into groups and takes the
    maximum value from each group.

    Args:
        d (int): Input feature dimension.
        m (int): Output feature dimension.
        k (int): Number of linear pieces in each maxout unit (pool size).
    """
    def __init__(self, d, m, k):
        super(Maxout, self).__init__()
        self.d_in, self.d_out, self.pool_size = d, m, k
        self.lin = nn.Linear(d, m * k)

    def forward(self, inputs):
        """Applies the Maxout operation.

        Args:
            inputs (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The tensor after maxout activation.
        """
        shape = list(inputs.size())
        shape[-1] = self.d_out
        shape.append(self.pool_size)
        max_dim = len(shape) - 1
        out = self.lin(inputs)
        m, i = out.view(*shape).max(dim=max_dim)
        return m

class AlphaScalarMultiplication(nn.Module):
    """A layer that learns a scalar weight `alpha` to combine two tensors.

    It multiplies tensor `x` by `sigmoid(alpha)` and tensor `y` by
    `1 - sigmoid(alpha)`.

    Args:
        size_alpha_x (int): The feature dimension of tensor x.
        size_alpha_y (int): The feature dimension of tensor y.
    """
    def __init__(self, size_alpha_x, size_alpha_y):
        super(AlphaScalarMultiplication, self).__init__()
        self.size_alpha_x = size_alpha_x
        self.size_alpha_y = size_alpha_y
        self.alpha_x = nn.Parameter(torch.from_numpy(np.zeros((1), np.float32)))

    def forward(self, x, y):
        """Applies the learned scalar weighting.

        Args:
            x (torch.Tensor): The first input tensor.
            y (torch.Tensor): The second input tensor.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: The weighted tensors (x, y).
        """
        bsz = x.size()[0]
        factorx = torch.sigmoid(self.alpha_x.expand(bsz, self.size_alpha_x))
        factory = 1.0 - torch.sigmoid(self.alpha_x.expand(bsz, self.size_alpha_y))

        x = x * factorx
        y = y * factory

        return x, y

class AlphaVectorMultiplication(nn.Module):
    """A layer that learns a vector of weights to apply to a tensor.

    It performs element-wise multiplication of the input tensor with a learned
    weight vector `alpha`.

    Args:
        size_alpha (int): The size of the learned weight vector.
    """
    def __init__(self, size_alpha):
        super(AlphaVectorMultiplication, self).__init__()
        self.size_alpha = size_alpha
        self.alpha = nn.Parameter(torch.from_numpy(np.zeros((1, size_alpha), np.float32)))

    def forward(self, x):
        """Applies the learned vector weighting.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The weighted tensor.
        """
        bsz = x.size()[0]
        x = x * torch.sigmoid(self.alpha.expand(bsz, -1))

        return x

class WeightedCrossEntropyWithLogits(nn.Module):
    """A custom weighted binary cross-entropy loss.

    This loss function applies a specific weight to the positive class.

    Args:
        pos_weight (float): The weight to be applied to positive samples.
    """
    def __init__(self, pos_weight):
        super(WeightedCrossEntropyWithLogits, self).__init__()
        self.w = pos_weight

    def forward(self, logits, targets):
        """Calculates the weighted cross-entropy loss.

        Args:
            logits (torch.Tensor): The model's raw output (pre-sigmoid).
            targets (torch.Tensor): The ground truth labels (0 or 1).

        Returns:
            torch.Tensor: The computed mean loss.
        """
        q = [self.w] * logits.size()[0]
        q = torch.from_numpy(np.asarray(q, np.float32)).to(logits.device)

        x = torch.sigmoid(logits)
        z = targets

        L = q * z * -torch.log(x) + (1 - z) * -torch.log(1 - x)
        
        totloss = torch.mean(torch.mean(L))
        return totloss

class CellBlock(nn.Module):
    """A block within a NAS cell, consisting of two operations.

    This block takes two input tensors, applies a specified operation to each,
    and returns their sum. It also incorporates DropPath for regularization.

    Args:
        op1_type: The type of the first operation (see `CreateOp`).
        op2_type: The type of the second operation (see `CreateOp`).
        args (argparse.Namespace): Command-line arguments, including `planes`
            and `drop_path` probability.
    """
    def __init__(self, op1_type, op2_type, args):
        super(CellBlock, self).__init__()

        self.args = args
        self.op1 = CreateOp(op1_type, args.planes, args.planes)
        self.op2 = CreateOp(op2_type, args.planes, args.planes)

        self.op1_type = op1_type
        self.op2_type = op2_type

        self.dp1 = DropPath(1.0 - self.args.drop_path)
        self.dp2 = DropPath(1.0 - self.args.drop_path)

    def forward(self, x1, x2):
        """Performs the forward pass through the two operations.

        Args:
            x1 (torch.Tensor): The first input tensor.
            x2 (torch.Tensor): The second input tensor.

        Returns:
            torch.Tensor: The sum of the outputs of the two operations.
        """
        xa, xa_dropped = self.dp1(self.op1(x1))
        xb, xb_dropped = self.dp2(self.op2(x2), xa_dropped)
        return xa + xb

class Cell(nn.Module):
    """Represents a searchable cell in a Neural Architecture Search framework.

    This cell is used during the architecture search phase. It consists of
    several `CellBlock`s whose connections and operations are being optimized.
    The outputs of unused blocks are summed.

    Args:
        operation_labels (list): A list of possible operation names.
        configuration_indexes (list): A list defining the operations for each block.
        connections (list): A list defining the inputs for each block.
        args (argparse.Namespace): Command-line arguments.
    """
    def __init__(self, operation_labels, configuration_indexes, connections, args):
        super(Cell, self).__init__()

        self._args = args
        self._configuration = configuration_indexes
        self._connections = connections
        self._operation_labels = operation_labels
        self._planes = args.planes

        self.blocks, self.block_used = self._create_blocks()
        self.num_concatenations = len([bu for bu in self.block_used if not bu])

        self.bn = nn.BatchNorm2d(self._planes, eps=1e-3)

    def forward(self, x1, x2):
        """Performs the forward pass through the cell.

        Args:
            x1 (torch.Tensor): The first input tensor to the cell.
            x2 (torch.Tensor): The second input tensor to the cell.

        Returns:
            torch.Tensor: The output tensor of the cell.
        """
        block_outputs = list([x1, x2])

        # apply blocks according to the connections
        for block_index, block_connection in enumerate(self._connections):
            conn = self._conn(block_connection)
            block_outputs.append(self.blocks[block_index](block_outputs[conn[0]], block_outputs[conn[1]]))

        # check which blocks were not used and sum the outputs
        output = [block_output for b_i, block_output in enumerate(block_outputs[2:]) if not self.block_used[b_i]]
        output = sum(output)
        output = self.bn(output)

        return output

    def _conn(self, conn):
        return conn + 2

    def _create_blocks(self):
        """Initializes the CellBlocks based on the cell's configuration."""
        block_array = nn.ModuleList()
        block_used = len(self._connections) * [False]

        for b_i, block_conf in enumerate(self._configuration):
            op1_type = self._operation_labels[block_conf[0]]
            op2_type = self._operation_labels[block_conf[1]]
            block_array.append(CellBlock(op1_type, op2_type, self._args))

            block_connection = self._connections[b_i]
            if block_connection[0] >= 0:
                block_used[block_connection[0]] = True
            if block_connection[1] >= 0:
                block_used[block_connection[1]] = True

        return block_array, block_used


class FixedCell(nn.Module):
    """Represents a cell with a fixed, discovered architecture.

    This cell is used after the search phase. It concatenates the outputs of
    unused blocks and applies a dimensionality reduction layer.

    Args:
        operation_labels (list): A list of possible operation names.
        configuration_indexes (list): A list defining the operations for each block.
        connections (list): A list defining the inputs for each block.
        args (argparse.Namespace): Command-line arguments.
    """
    def __init__(self, operation_labels, configuration_indexes, connections, args):
        super(FixedCell, self).__init__()

        self._args = args
        self._configuration = configuration_indexes
        self._connections = connections
        self._operation_labels = operation_labels
        self._planes = args.planes

        self.blocks, self.block_used = self._create_blocks()
        self.num_concatenations = len([bu for bu in self.block_used if not bu])

        in_planes = self.num_concatenations * self._args.planes
        self.dim_reduc = nn.Sequential(
            nn.Conv2d(in_planes, self._args.planes, kernel_size=1, bias=False),
            nn.ReLU(),
            nn.BatchNorm2d(self._args.planes))

    def forward(self, x1, x2):
        """Performs the forward pass through the fixed cell.

        Args:
            x1 (torch.Tensor): The first input tensor to the cell.
            x2 (torch.Tensor): The second input tensor to the cell.

        Returns:
            torch.Tensor: The output tensor of the cell.
        """
        block_outputs = list([x1, x2])

        # apply blocks according to the connections
        for block_index, block_connection in enumerate(self._connections):
            conn = self._conn(block_connection)
            block_outputs.append(self.blocks[block_index](block_outputs[conn[0]], block_outputs[conn[1]]))

        # check which blocks were not used and concatenate the outputs
        output = [block_output for b_i, block_output in enumerate(block_outputs[2:]) if not self.block_used[b_i]]
        output = torch.cat(output, dim=1)
        output = self.dim_reduc(output)

        return output

    def _conn(self, conn):
        return conn + 2

    def _create_blocks(self):
        """Initializes the CellBlocks based on the cell's fixed configuration."""
        block_array = nn.ModuleList()
        block_used = len(self._connections) * [False]

        for b_i, block_conf in enumerate(self._configuration):
            op1_type = self._operation_labels[block_conf[0]]
            op2_type = self._operation_labels[block_conf[1]]
            block_array.append(CellBlock(op1_type, op2_type, self._args))

            block_connection = self._connections[b_i]
            if block_connection[0] >= 0:
                block_used[block_connection[0]] = True
            if block_connection[1] >= 0:
                block_used[block_connection[1]] = True

        return block_array, block_used

class FactorizedReduction(nn.Module):
    """Reduces spatial dimensions by a factor of 2 and adjusts channel count.

    This module uses two parallel paths with average pooling and 1x1 convolutions
    to efficiently reduce the feature map size while increasing the number of
    filters. This is a common technique in NAS-based architectures like ENAS.

    Args:
        in_planes (int): Number of input channels.
        out_planes (int): Number of output channels. Must be an even number.
        stride (int, optional): The stride for reduction. Defaults to 2.
    """
    def __init__(self, in_planes, out_planes, stride=2):
        super(FactorizedReduction, self).__init__()

        assert out_planes % 2 == 0, (
            "Need even number of filters when using this factorized reduction.")

        self.in_planes = in_planes
        self.out_planes = out_planes
        self.stride = stride

        if stride == 1:
            self.fr = nn.Sequential(
                nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_planes))
        else:
            self.path1 = nn.Sequential(
                nn.AvgPool2d(1, stride=stride),
                nn.Conv2d(in_planes, out_planes // 2, kernel_size=1, bias=False))

            self.path2 = nn.Sequential(
                nn.AvgPool2d(1, stride=stride),
                nn.Conv2d(in_planes, out_planes // 2, kernel_size=1, bias=False))
            self.bn = nn.BatchNorm2d(out_planes)

    def forward(self, x):
        """Applies the factorized reduction.

        Args:
            x (torch.Tensor): The input feature map.

        Returns:
            torch.Tensor: The reduced feature map.
        """
        if self.stride == 1:
            return self.fr(x)
        else:
            path1 = self.path1(x)

            # pad the right and the bottom, then crop to include those pixels
            path2 = F.pad(x, pad=(0, 1, 0, 1), mode='constant', value=0.)
            path2 = path2[:, :, 1:, 1:]
            path2 = self.path2(path2)

            out = torch.cat([path1, path2], dim=1)
            out = self.bn(out)
            return out

class PoolBranch(nn.Module):
    """A pooling branch consisting of a 1x1 conv followed by a pooling layer.

    Args:
        in_planes (int): Number of input channels.
        out_planes (int): Number of output channels.
        avg_or_max (str): The type of pooling, either 'avg' or 'max'.
    """
    def __init__(self, in_planes, out_planes, avg_or_max):
        super(PoolBranch, self).__init__()

        self.in_planes = in_planes
        self.out_planes = out_planes
        self.avg_or_max = avg_or_max

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_planes),
            nn.ReLU())

        if avg_or_max == 'avg':
            self.pool = torch.nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        elif avg_or_max == 'max':
            self.pool = torch.nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        else:
            raise ValueError("Unknown pool {}".format(avg_or_max))

    def forward(self, x):
        """Applies the 1x1 convolution and pooling.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        out = self.conv1(x)
        out = self.pool(out)
        return out

class ConvBranch(nn.Module):
    """A convolutional branch, optionally using separable convolutions.

    Args:
        in_planes (int): Number of input channels.
        out_planes (int): Number of output channels.
        kernel_size (int): The kernel size for the main convolution (3, 5, or 7).
        separable (bool, optional): If True, use depthwise separable
            convolutions. Defaults to False.
    """
    def __init__(self, in_planes, out_planes, kernel_size, separable=False):
        super(ConvBranch, self).__init__()
        assert kernel_size in [1, 3, 5, 7], "Kernel size must be 1, 3, 5 or 7"

        self.in_planes = in_planes
        self.out_planes = out_planes
        self.kernel_size = kernel_size
        self.separable = separable

        self.inp_conv1 = nn.Sequential(
            nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_planes),
            nn.ReLU())

        if separable:
            self.out_conv = nn.Sequential(
                SeparableConvOld(out_planes, out_planes, kernel_size=kernel_size, bias=False),
                nn.BatchNorm2d(out_planes),
                nn.ReLU())
        else:
            padding = (kernel_size - 1) // 2
            self.out_conv = nn.Sequential(
                nn.Conv2d(out_planes, out_planes, kernel_size=kernel_size,
                          padding=padding, bias=False),
                nn.BatchNorm2d(out_planes),
                nn.ReLU())

    def forward(self, x):
        """Applies the convolutional branch operations.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        out = self.inp_conv1(x)
        out = self.out_conv(out)
        return out

class SeparableConvOld(nn.Module):
    """A basic implementation of a depthwise separable convolution.

    It consists of a depthwise convolution followed by a pointwise convolution.

    Args:
        in_planes (int): Number of input channels.
        out_planes (int): Number of output channels.
        kernel_size (int): The kernel size for the depthwise convolution.
        bias (bool, optional): Whether to use a bias term. Defaults to False.
    """
    def __init__(self, in_planes, out_planes, kernel_size, bias=False):
        super(SeparableConvOld, self).__init__()
        padding = (kernel_size - 1) // 2
        self.depthwise = nn.Conv2d(in_planes, in_planes, kernel_size=kernel_size,
                                   padding=padding, groups=in_planes, bias=bias)
        self.pointwise = nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=bias)

    def forward(self, x):
        """Applies the separable convolution.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        out = self.depthwise(x)
        out = self.pointwise(out)
        return out

class SeparableConv(nn.Module):
    """A more complex separable convolution block.

    This block consists of two sequential separable convolutions, each followed
    by batch normalization and ReLU activation.

    Args:
        in_planes (int): Number of input channels.
        out_planes (int): Number of output channels.
        kernel_size (int): The kernel size for the depthwise convolutions.
        bias (bool, optional): Whether to use a bias term. Defaults to False.
    """
    def __init__(self, in_planes, out_planes, kernel_size, bias=False):
        super(SeparableConv, self).__init__()
        padding = (kernel_size - 1) // 2

        self.op = nn.Sequential(
            nn.Conv2d(in_planes, in_planes, kernel_size=kernel_size,
                      padding=padding, groups=in_planes, bias=bias),
            nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=bias),
            nn.BatchNorm2d(out_planes, eps=1e-3),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_planes, out_planes, kernel_size=kernel_size, stride=1,
                      padding=padding, groups=out_planes, bias=bias),
            nn.Conv2d(out_planes, out_planes, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(out_planes, eps=1e-3),
            nn.ReLU(inplace=False)
        )

    def forward(self, x):
        """Applies the sequential separable convolutions.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        out = self.op(x)
        return out

class IdentityModule(nn.Module):
    """An identity layer that passes its input through unchanged."""
    def forward(self, inputs):
        """Passes the input through.

        Args:
            inputs (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The unchanged input tensor.
        """
        return inputs

def CreateOp(conv_type, input_planes=64, output_planes=64):
    """A factory function to create different neural network operations.

    Based on `conv_type`, this function returns a specific convolutional or
    pooling module.

    Args:
        conv_type (int or str): The identifier for the desired operation.
            e.g., 0, 'I', '3x3 conv', '3x3 maxpool'.
        input_planes (int, optional): Number of input channels. Defaults to 64.
        output_planes (int, optional): Number of output channels. Defaults to 64.

    Returns:
        nn.Module: The created neural network operation module.

    Raises:
        NotImplementedError: If `conv_type` is not a valid identifier.
    """
    if conv_type == 0 or conv_type == 'I':
        inp_conv = nn.Sequential(
            nn.Conv2d(input_planes, output_planes, kernel_size=1, bias=False),
            nn.BatchNorm2d(output_planes),
            nn.ReLU())
        op = nn.Sequential(inp_conv, IdentityModule())
    elif conv_type == 1 or conv_type == '1x1 conv':
        op = ConvBranch(input_planes, output_planes, kernel_size=1, separable=False)
    elif conv_type == 2 or conv_type == '3x3 conv':
        op = ConvBranch(input_planes, output_planes, kernel_size=3, separable=False)
    elif conv_type == 3 or conv_type == '5x5 conv':
        op = ConvBranch(input_planes, output_planes, kernel_size=5, separable=False)
    elif conv_type == 4 or conv_type == '7x7 conv':
        op = ConvBranch(input_planes, output_planes, kernel_size=7, separable=False)
    elif conv_type == 5 or conv_type == '3x3 depthconv':
        op = ConvBranch(input_planes, output_planes, kernel_size=3, separable=True)
    elif conv_type == 6 or conv_type == '5x5 depthconv':
        op = ConvBranch(input_planes, output_planes, kernel_size=5, separable=True)
    elif conv_type == 7 or conv_type == '7x7 depthconv':
        op = ConvBranch(input_planes, output_planes, kernel_size=7, separable=True)
    elif conv_type == 8 or conv_type == '3x3 maxpool':
        op = PoolBranch(input_planes, output_planes, 'max')
    elif conv_type == 9 or conv_type == '3x3 avgpool':
        op = PoolBranch(input_planes, output_planes, 'avg')
    else:
        raise NotImplementedError(conv_type)

    return op

class AuxiliaryHead(nn.Module):
    """An auxiliary classifier head to provide intermediate supervision.

    This head is attached to an intermediate layer of a network during training
    to provide an additional loss signal, which can help with gradient flow.

    Args:
        num_classes (int): The number of output classes.
        filters (int, optional): The number of input filters from the main
            network. Defaults to 96.
    """
    def __init__(self, num_classes, filters=96):
        super(AuxiliaryHead, self).__init__()
        self.features = nn.Sequential(
            nn.AvgPool2d(5, stride=2, padding=0, count_include_pad=False),
            nn.Conv2d(filters, filters * 2, 1, bias=False),
            nn.BatchNorm2d(filters * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(filters * 2, filters * 6, 2, bias=False),
            nn.BatchNorm2d(filters * 6),
            nn.ReLU(inplace=True)
        )
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(filters * 6, num_classes)

    def forward(self, x):
        """Performs the forward pass through the auxiliary head.

        Args:
            x (torch.Tensor): The intermediate feature map from the main network.

        Returns:
            torch.Tensor: The output logits from the auxiliary classifier.
        """
        x = self.features(x)
        x = self.classifier(self.global_avg_pool(x).view(x.size(0), -1))
        return x

from random import random

class DropPath(nn.Module):
    """Implements DropPath regularization.

    DropPath stochastically drops entire paths (rather than individual neurons)
    during training. This is a form of structured dropout for architectures
    with parallel paths (e.g., in NAS cells or residual networks).

    Args:
        keep_prob (float, optional): The probability of keeping a path.
            Defaults to 0.9.
    """
    def __init__(self, keep_prob=0.9):
        super(DropPath, self).__init__()
        self.keep_prob = keep_prob

    def forward(self, x, other_dropped=False):
        """Applies DropPath to the input tensor.

        Args:
            x (torch.Tensor): The input tensor representing a path's output.
            other_dropped (bool, optional): A flag to prevent dropping
                consecutive paths. Defaults to False.

        Returns:
            tuple[torch.Tensor, bool]: A tuple containing the processed tensor
                and a boolean indicating if the path was dropped.
        """
        if self.training:
            p = random()
            if p <= self.keep_prob or other_dropped:
                return x / (self.keep_prob), False  # Inverted scaling
            else:
                return torch.zeros_like(x, requires_grad=False), True
        else:
            return x, False
