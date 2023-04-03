import pathmagic

import math
import torch
import torch.nn as nn

assert pathmagic

# some pytorch low-level memory management constant
# the minimal allocate memory size (Byte)
PYTORCH_MIN_ALLOCATE = 2 ** 9
# the minimal cache memory size (Byte)
PYTORCH_MIN_CACHE = 2 ** 20

ACT_FUNCS = ["leakyrelu", "relu", "hardswish", "hardsigmoid"]
POOL_OPS = ["maxpool2d", "avgpool2d", "adaptiveavgpool2d"]


def get_data_type_size(data_type):
    """
    Computes the size of the given data type in bytes.

    Args:
        data_type (type): The data type to compute the size for.

    Returns:
        int: The size of the data type in bytes.
    """
    size_map = {
        torch.float32: 4,
        torch.float64: 8,
        torch.float16: 2,
        torch.int8: 1,
        torch.int16: 2,
        torch.int32: 4,
        torch.int64: 8,
        torch.uint8: 1
    }
    if data_type in size_map:
        return size_map[data_type]
    else:
        raise ValueError(f"Unsupported data type: {data_type}")


def get_elements(module: nn.Module, elements_type):

    if elements_type.lower() == 'params':
        elements = list(module.parameters())

    elif elements_type.lower() == 'buffers':
        elements = list(module.buffers())

    else:
        raise ValueError(f"{elements_type.lower()} error element type!")

    return elements


def get_element_mem(tensor: torch.Tensor):

    element_size = tensor.element_size()
    fact_numel = tensor.storage().size()
    fact_memory_size = fact_numel * element_size

    # For any tensor PyTorch Allocate at least 512 Bytes, so we round up to a
    # multiple of 512
    memory_size = math.ceil(fact_memory_size / PYTORCH_MIN_ALLOCATE) \
        * PYTORCH_MIN_ALLOCATE

    return memory_size


def mem_size_estimator(module: nn.Module,
                       input_tensor: torch.Tensor,
                       output_tensor: torch.Tensor):

    # Get module params elements
    params = get_elements(module, 'params')
    params_mem = 0
    for param in params:

        # Get param memory
        params_mem += get_element_mem(param)

    # Get module buffers elements
    buffers = get_elements(module, 'buffers')
    buffers_mem = 0
    for buffer in buffers:

        # Get buffer memory
        buffers_mem += get_element_mem(param)

    # Get input and output memory size
    input_mem = get_element_mem(input_tensor[0])
    output_mem = get_element_mem(output_tensor)

    # Convert bytes to MegaBytes
    params_mem = params_mem / (1024**2)
    buffers_mem = buffers_mem / (1024**2)
    input_mem = input_mem / (1024**2)
    output_mem = output_mem / (1024**2)

    # Calculate model memory
    model_mem = params_mem + buffers_mem
    tot_mem = (input_mem - output_mem) + model_mem

    return model_mem, tot_mem


def rgetattr(module: nn.Module, attr: str):
    """Get the tensor submodule called attr from module."""
    for attr_i in attr.split("."):
        if not hasattr(module, attr_i):
            return None
        module = getattr(module, attr_i)
    assert isinstance(module, torch.Tensor)
    return module


def get_param_count(module: nn.Module, name: str, param: torch.Tensor):
    if name.endswith("_orig"):
        without_suffix = name[:-5]
        pruned_weights = rgetattr(module, f"{without_suffix}_mask")
        if pruned_weights is not None:
            parameter_count = torch.sum(pruned_weights)
            return parameter_count, without_suffix

    return param.nelement(), name


def mac_linear(module, input, output):

    # Get in/out channels
    input = input[0]
    c1 = input.shape[1]
    c2 = output.shape[1]

    # Get spatial feature size
    feature_size = tuple(input.shape[-2:])

    if len(feature_size) == 0:
        feature_size = (1, 1)

    w, h = feature_size

    # Calculate mac
    mac = (h * w) * (c1 + c2) + (c1 * c2)

    return mac


def mac_act(module, input, output):

    # Get in/out channels
    input = input[0]
    c1 = input.shape[1]
    c2 = output.shape[1]

    # Get spatial feature size
    # feature_size = tuple(input.shape[2:])
    feature_size = tuple(input.shape[-2:])

    if len(feature_size) == 0:
        feature_size = (1, 1)

    w, h = feature_size

    # Calculate mac
    mac = (h * w) * (c1 + c2) + (c1 * c2)

    return mac


def mac_bn(module, input, output):

    # Get in/out channels
    input = input[0]
    c1 = input.shape[1]
    c2 = output.shape[1]

    # Get spatial feature size
    feature_size = tuple(input.shape[-2:])
    w, h = feature_size

    if module.affine:
        lr_fts = 2
    else:
        lr_fts = 1

    # Calculate mac
    mac = (h * w) * (c1 + c2) + (c1 * c2)*lr_fts

    return mac


def mac_pool(module, input, output):

    # Get in/out channels
    input = input[0]
    c1 = input.shape[1]
    c2 = output.shape[1]

    # Get spatial feature size
    feature_size = tuple(input.shape[-2:])
    w, h = feature_size

    # Calculate mac
    mac = (h * w) * (c1 + c2) + (c1 * c2)

    return mac


def mac_conv(module, input, output):

    # Get in/out channels
    c1 = module.in_channels
    c2 = module.out_channels

    # Get spatial feature size
    input = input[0]
    feature_size = tuple(input.shape[-2:])
    w, h = feature_size

    # Get groups convolution
    g = module.groups

    # Calculate computational cost B
    B = (h * w * c1 * c2) / g

    # Calculate mac
    mac = (h * w * c1) + ((B * g) / c1) + (B / (h * w))

    return mac


def compute_macin(module, input, output):
    # MAC_conv = (C_in / G) x D^h_in x D^w_in x K_h x K_w x (C_out / G) x B
    # MAC_pool = (C_in / G) x (D^h_in / S) x (D^w_in / S) x B
    # MAC_bn = (2 x C_in x D^h_in x D^w_in x B) / G
    # MAC_act = C x D^h_in x D^w_in x B / G
    # MAC_fc = (C_in / G) x (C_out / G) x B

    # Getting the operation name
    op_name = module.__class__.__name__.lower()
    # print(f'[DEBUG] Operation Name: {op_name}')

    # Getting input
    input = input[0]

    # Getting the input tensor shape
    input_dims = torch.tensor(input.shape[2:])

    # Getting the input tensor data type
    data_type = input.dtype
    bit_depth = get_data_type_size(data_type)

    # Computing MAC_in
    if op_name == "conv2d":

        in_channels = module.in_channels
        out_channels = module.out_channels
        kernel_dims = torch.tensor(module.kernel_size)
        g = module.groups

        mac_in = (in_channels // g) * torch.prod(input_dims) \
            * torch.prod(kernel_dims) * (out_channels // g) * bit_depth

    elif op_name in POOL_OPS:
        in_channels = input.shape[1]

        if hasattr(module, 'groups'):
            g = module.num_groups
        else:
            g = 1

        if op_name == "adaptiveavgpool2d":
            s = 1
        else:
            s = module.stride

        # Getting height input size
        batch_size, num_channels, height, width = input.shape

        mac_in = (in_channels // g) * (torch.div(height, s)) \
            * (torch.div(width, s)) * bit_depth

    elif op_name == "batchnorm2d":

        in_channels = input.shape[1]
        g = module.weight.shape[0] // module.num_features
        g = torch.tensor(g)

        mac_in = (2 * in_channels * torch.prod(input_dims) * bit_depth)
        mac_in = torch.div(mac_in, g, rounding_mode='floor')

    elif op_name in ACT_FUNCS:

        in_channels = input.shape[1]

        if hasattr(module, 'groups'):
            g = module.num_groups
        else:
            g = 1

        mac_in = (in_channels * torch.prod(input_dims) * bit_depth)
        mac_in = torch.div(mac_in, g, rounding_mode='floor')

    elif op_name == "linear":
        in_channels = module.in_features
        out_channels = module.out_features

        if hasattr(module, 'groups'):
            g = module.groups
        else:
            g = 1

        mac_in = torch.div(in_channels, g) * torch.div(out_channels, g) \
            * bit_depth
    else:
        raise ValueError(f"Unsupported operation name: {op_name}")

    return mac_in.item()


def compute_macout(module, input, output):
    # MAC_out = C_out x D^2_out x B

    # Getting the operation name
    op_name = module.__class__.__name__.lower()
    # print(f'[DEBUG] Operation Name: {op_name}')

    # Getting the input tensor data type
    input = input[0]
    data_type = input.dtype
    bit_depth = get_data_type_size(data_type)

    # Computing MAC_in
    if op_name == "conv2d":
        out_channels = module.out_channels

    elif op_name in POOL_OPS:
        out_channels = input.shape[1]

    elif op_name == "batchnorm2d":
        out_channels = module.num_features

    elif op_name in ACT_FUNCS:
        out_channels = output.shape[1]

    elif op_name == "linear":
        out_channels = module.out_features

    else:
        raise ValueError(f"Unsupported operation name: {op_name}")

    # Getting the output dimensions
    output_dims = torch.tensor(output.shape[-2:])

    # Compute mac out
    mac_out = out_channels * torch.prod(output_dims) * bit_depth

    if isinstance(mac_out, torch.Tensor):
        mac_out = mac_out.item()

    return mac_out


def compute_macw(module, input, output):
    # D^2_out = D^h_out x D^w_out

    # MAC_conv = (K^2 x C_in / G) x (C_out / G) x (D^2_out) x B
    # MAC_bn = (4 x C / G) x B
    # MAC_act = (C / G) x D^h x D^w x B
    # MAC_fc = (C_in / G) x (C_out / G) x B

    # Getting the operation name
    op_name = module.__class__.__name__.lower()
    # print(f'[DEBUG] Operation Name: {op_name}')

    # Getting input
    input = input[0]

    # Getting the input tensor shape
    input_dims = torch.tensor(input.shape[2:])

    # Getting the input tensor data type
    data_type = input.dtype
    bit_depth = get_data_type_size(data_type)

    # Computing MAC_in
    if op_name == "conv2d":

        in_channels = module.in_channels
        out_channels = module.out_channels
        kernel_dims = torch.tensor(module.kernel_size)
        g = module.groups

        mac_w = torch.div((torch.prod(kernel_dims) * in_channels), g) * \
            torch.div(out_channels, g) * torch.prod(input_dims) * bit_depth

    elif op_name in POOL_OPS:
        mac_w = 0

    elif op_name == "batchnorm2d":

        in_channels = input.shape[1]
        output_channels = module.num_features
        g = module.weight.shape[0] // output_channels
        g = torch.tensor(g)

        mac_w = (torch.div(4 * in_channels, g, rounding_mode='floor')) \
            * bit_depth

    elif op_name in ACT_FUNCS:
        in_channels = input.shape[1]

        if hasattr(module, 'groups'):
            g = module.num_groups
        else:
            g = 1

        mac_w = (torch.div(in_channels, g, rounding_mode="floor")) * \
            torch.prod(input_dims) * bit_depth

    elif op_name == "linear":
        in_channels = module.in_features
        out_channels = module.out_features

        if hasattr(module, 'groups'):
            g = module.groups
        else:
            g = 1

        mac_w = (torch.div(in_channels, g, rounding_mode="floor")) * \
            (torch.div(out_channels, g, rounding_mode="floor")) * bit_depth

    else:
        raise ValueError(f"Unsupported operation name: {op_name}")

    if isinstance(mac_w, torch.Tensor):
        mac_w = mac_w.item()

    return mac_w


def mac_counter(op, module, input, output):
    mac = 0.0

    # DEBUGGING
    mac_in = compute_macin(module, input, output)
    mac_w = compute_macw(module, input, output)
    mac_out = compute_macout(module, input, output)

    # Computing the total mac complexity
    mac = mac_in + mac_w + mac_out

    return mac


def flops_act(module, input, output):
    # Formula = C x H x W
    # op_name = module.__class__.__name__.lower()
    # print(f'[DEBUG] Operation {op_name}')

    # Get the shape of the input tensor
    input_shape = list(input[0].size())
    return input_shape[1] * input_shape[2] * input_shape[3]


def flops_linear(module, input, output):
    # Formula --> (N_in x N_out) + bias
    input = input[0]
    input = torch.tensor(input.shape)
    output_dims = torch.tensor(output.shape[-2:])
    bias_flops = output_dims.shape[-1] if module.bias is not None else 0
    return torch.prod(input) * torch.prod(output_dims) + bias_flops


def flops_bn(module, input, output):
    # Formula --> 4 x C_in x D^w_out x D^h_out

    # Getting input channels and output size
    input = input[0]
    in_channels = input.shape[1]
    output_dims = torch.tensor(output.shape[-2:])

    # TODO: Check later
    # out_channels = module.num_features
    # if module.affine:
    #     batch_flops = 2 * in_channels * torch.prod(output_dims) \
    #         + 4 * out_channels
    # else:
    #     batch_flops = 4 * in_channels * torch.prod(output_dims)
    # return batch_flops

    return 4 * in_channels * torch.prod(output_dims)


def flops_pool(module, input, output):
    # Formula (avg pool) --> C_in x D^w_out x D^h_out x K_w x K_h
    # Formula (max pool) --> C_in x D^w_out x D^h_out x K_w x K_h x 2
    op_name = module.__class__.__name__.lower()

    # Getting the shape of the input tensor (D^h_out x D^w_out)
    output_dims = torch.tensor(output.shape[-2:])

    # Getting the input channels (C_in)
    input = input[0]
    in_channels = input.shape[1]

    # Computing flops for pool operation
    if op_name == "adaptiveavgpool2d":
        flops_pool = in_channels * torch.prod(output_dims)

    elif op_name == "avgpool2d" or op_name == "maxpool2d":
        # Getting the kernel size (K_w x K_h)
        kernel_dims = torch.tensor(module.kernel_size)

        flops_pool = in_channels * torch.prod(output_dims) \
            * torch.prod(kernel_dims)

    if op_name == "maxpool2d":
        flops_pool *= 2

    return flops_pool


def flops_conv(module, input, output):
    # Formula (C_in x C_out x K_w x K_h x D^w_in x D^h_in) / s^2 x g

    # Getting the input tensor
    input = input[0]

    # Getting the shape of the input tensor (D_w x D_h)
    input_dims = torch.tensor(input.shape[2:])

    # Getting the kernel size (K_w x K_h)
    kernel_dims = torch.tensor(module.kernel_size)

    # Getting the input and output channels (C_in x C_out)
    in_channels = module.in_channels
    out_channels = module.out_channels

    # Getting the stride
    stride = list(module.stride)
    stride = max(stride)

    # Getting the number of groups
    g = module.groups

    # Compute the FLOPs Convolution Groups formula
    conv_flops = in_channels * out_channels * torch.prod(kernel_dims) * \
        torch.prod(input_dims)
    conv_flops = conv_flops / ((stride ** 2) * g)

    return conv_flops


def flops_counter(op, module, input, output):
    flops = 0

    if op.lower() == 'conv':
        flops = flops_conv(module, input, output)

    elif op.lower() == 'pool':
        flops = flops_pool(module, input, output)

    elif op.lower() == 'bn':
        flops = flops_bn(module, input, output)

    elif op.lower() == 'linear':
        flops = flops_linear(module, input, output)

    elif op.lower() == 'act':
        flops = flops_act(module, input, output)

    return flops


def forward_act_hook(module, input, output):

    # Calculate flops
    flops = flops_counter('act', module, input, output)

    # Memory Size Estimator
    model_mem, tot_mem = mem_size_estimator(module, input, output)

    # Calculate mac (memory access cost)
    mac = mac_counter('act', module, input, output)

    # Add to module
    module.__flops__ += flops
    module.__mac__ += mac
    module.__model_mem__ += model_mem
    module.__tot_mem__ += tot_mem


def forward_linear_hook(module, input, output):

    # Calculate flops
    flops = flops_counter('linear', module, input, output)

    # Memory Size Estimator
    model_mem, tot_mem = mem_size_estimator(module, input, output)

    # Calculate mac (memory access cost)
    mac = mac_counter('linear', module, input, output)

    # Add to module
    module.__flops__ += flops
    module.__mac__ += mac
    module.__model_mem__ += model_mem
    module.__tot_mem__ += tot_mem


def forward_bn_hook(module, input, output):

    # Calculate flops
    flops = flops_counter('bn', module, input, output)

    # Memory Size Estimator
    model_mem, tot_mem = mem_size_estimator(module, input, output)

    # Calculate mac (memory access cost)
    mac = mac_counter('bn', module, input, output)

    # Add to module
    module.__flops__ += flops
    module.__mac__ += mac
    module.__model_mem__ += model_mem
    module.__tot_mem__ += tot_mem


def forward_pool_hook(module, input, output):

    # Calculate flops
    flops = flops_counter('pool', module, input, output)

    # Memory Size Estimator
    model_mem, tot_mem = mem_size_estimator(module, input, output)

    # Calculate mac (memory access cost)
    mac = mac_counter('pool', module, input, output)

    # Add to module
    module.__flops__ += flops
    module.__mac__ += mac
    module.__model_mem__ += model_mem
    module.__tot_mem__ += tot_mem


def forward_conv_hook(module, input, output):

    # Calculate flops
    flops = flops_counter('conv', module, input, output)

    # Calculate mac (memory access cost)
    mac = mac_counter('conv', module, input, output)

    # Estimate memory needed
    model_mem, tot_mem = mem_size_estimator(module, input, output)

    # Add to module
    module.__flops__ += flops
    module.__mac__ += mac
    module.__model_mem__ += model_mem
    module.__tot_mem__ += tot_mem


HOOKS = {
    # Convolutions
    nn.Conv2d: forward_conv_hook,
    # Activations
    nn.Sigmoid: forward_act_hook,
    nn.ReLU: forward_act_hook,
    nn.ReLU6: forward_act_hook,
    nn.Hardswish: forward_act_hook,
    nn.Hardsigmoid: forward_act_hook,
    nn.LeakyReLU: forward_act_hook,
    # Poolings
    nn.AvgPool2d: forward_pool_hook,
    nn.MaxPool2d: forward_pool_hook,
    nn.AdaptiveAvgPool2d: forward_pool_hook,
    # Batch Normalization
    nn.BatchNorm2d: forward_bn_hook,
    # Fully Connected
    nn.Linear: forward_linear_hook
}
