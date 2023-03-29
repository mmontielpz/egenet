import pathmagic

import math
import torch
import torch.nn as nn

from modules.block import REU

assert pathmagic

# some pytorch low-level memory management constant
# the minimal allocate memory size (Byte)
PYTORCH_MIN_ALLOCATE = 2 ** 9
# the minimal cache memory size (Byte)
PYTORCH_MIN_CACHE = 2 ** 20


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


def param_counter(module: nn.Module):

    # Get conv params
    num_train_params = 0
    num_ntrain_params = 0
    for name, param in module.named_parameters():

        # Count trainable params
        if param.requires_grad:
            train_params = get_param_count(module, name, param)
            train_params, name = train_params
            num_train_params += train_params
        # Count non-trainable params
        else:
            ntrain_params = get_param_count(module, name, param)
            ntrain_params, name = ntrain_params
            num_ntrain_params += ntrain_params

    return num_train_params, num_ntrain_params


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


def mac_counter(op, module, input, output):
    mac = 0

    if op.lower() == 'conv':
        mac = mac_conv(module, input, output)

    elif op.lower() == 'pool':
        mac = mac_pool(module, input, output)

    elif op.lower() == 'bn':
        mac = mac_bn(module, input, output)

    elif op.lower() == 'linear':
        mac = mac_linear(module, input, output)

    elif op.lower() == 'act':
        mac = mac_act(module, input, output)

    return mac


def flops_act(output):
    active_elements_count = output.numel()
    return active_elements_count


def flops_linear(module, input, output):
    input = input[0]
    input = torch.tensor(input.shape)
    output_last_dim = output.shape[-1]
    print(output_last_dim.shape)
    bias_flops = output_last_dim if module.bias is not None else 0
    return torch.prod(input) * output_last_dim + bias_flops


def flops_bn(module, input, output):
    input = input[0]
    input = torch.tensor(input.shape)

    batch_flops = torch.prod(input)

    if module.affine:
        batch_flops *= 2

    return batch_flops


def flops_pool(module, input, output):
    input = input[0]
    input = torch.tensor(input.shape)

    return torch.prod(input)


def flops_conv(module, input, output):

    # Getting the input tensor
    input = input[0]

    # Getting the shape of the input tensor (D_w x D_h)
    input_dims = torch.tensor(input.shape[2:])

    # Getting the kernel size (K_w x K_h)
    kernel_dims = torch.tensor(module.kernel_size)

    # Getting the input and output channels (C_in x C_out)
    in_channels = module.in_channels
    out_channels = module.out_channels

    # TODO: check for the groups divisions
    # groups = module.groups
    # filters_per_channel = out_channels // groups
    # conv_per_position_flops = torch.prod(kernel_dims) * \
    #     in_channels * filters_per_channel

    # TODO: check active elements ???
    # active_elements_count = batch_size * torch.prod(output_dims)
    # overall_conv_flops = conv_per_position_flops * active_elements_count

    # TODO: Check bias FLOPs
    # bias_flops = 0
    # if module.bias is not None:
    #     bias_flops = out_channels * active_elements_count
    # overall_flops = overall_conv_flops + bias_flops

    # Compute general formula for FLOPs
    conv_flops = torch.prod(kernel_dims) * torch.prod(input_dims) \
        * in_channels * out_channels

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
        flops = flops_act(output)

    return flops


def forward_act_hook(module, input, output):

    # Get module params
    train_params, ntrain_params = param_counter(module)

    # Calculate flops
    flops = flops_counter('act', module, input, output)

    # Memory Size Estimator
    model_mem, tot_mem = mem_size_estimator(module, input, output)

    # Calculate mac (memory access cost)
    mac = mac_counter('act', module, input, output)

    # Add to module
    module.__train_params__ += train_params
    module.__ntrain_params__ += ntrain_params
    module.__flops__ += flops
    module.__mac__ += mac
    module.__model_mem__ += model_mem
    module.__tot_mem__ += tot_mem


def forward_linear_hook(module, input, output):

    # Get module params
    train_params, ntrain_params = param_counter(module)

    # Calculate flops
    flops = flops_counter('linear', module, input, output)

    # Memory Size Estimator
    model_mem, tot_mem = mem_size_estimator(module, input, output)

    # Calculate mac (memory access cost)
    mac = mac_counter('linear', module, input, output)

    # Add to module
    module.__train_params__ += train_params
    module.__ntrain_params__ += ntrain_params
    module.__flops__ += flops
    module.__mac__ += mac
    module.__model_mem__ += model_mem
    module.__tot_mem__ += tot_mem


def forward_bn_hook(module, input, output):

    # Get module params
    train_params, ntrain_params = param_counter(module)

    # Calculate flops
    flops = flops_counter('bn', module, input, output)

    # Memory Size Estimator
    model_mem, tot_mem = mem_size_estimator(module, input, output)

    # Calculate mac (memory access cost)
    mac = mac_counter('bn', module, input, output)

    # Add to module
    module.__train_params__ += train_params
    module.__ntrain_params__ += ntrain_params
    module.__flops__ += flops
    module.__mac__ += mac
    module.__model_mem__ += model_mem
    module.__tot_mem__ += tot_mem


def forward_pool_hook(module, input, output):

    # Get module params
    train_params, ntrain_params = param_counter(module)

    # Calculate flops
    flops = flops_counter('pool', module, input, output)

    # Memory Size Estimator
    model_mem, tot_mem = mem_size_estimator(module, input, output)

    # Calculate mac (memory access cost)
    mac = mac_counter('pool', module, input, output)

    # Add to module
    module.__train_params__ += train_params
    module.__ntrain_params__ += ntrain_params
    module.__flops__ += flops
    module.__mac__ += mac
    module.__model_mem__ += model_mem
    module.__tot_mem__ += tot_mem


def forward_conv_hook(module, input, output):

    # Get module params
    train_params, ntrain_params = param_counter(module)

    # Calculate flops
    flops = flops_counter('conv', module, input, output)

    # Calculate mac (memory access cost)
    mac = mac_counter('conv', module, input, output)

    # Estimate memory needed
    model_mem, tot_mem = mem_size_estimator(module, input, output)

    # Add to module
    module.__train_params__ += train_params
    module.__ntrain_params__ += ntrain_params
    module.__flops__ += flops
    module.__mac__ += mac
    module.__model_mem__ += model_mem
    module.__tot_mem__ += tot_mem


HOOKS = {
    # Convolutions
    nn.Conv1d: forward_conv_hook,
    nn.Conv2d: forward_conv_hook,
    # Activations
    nn.Sigmoid: forward_act_hook,
    nn.ReLU: forward_act_hook,
    nn.ReLU6: forward_act_hook,
    nn.SiLU: forward_act_hook,
    nn.GELU: forward_act_hook,
    nn.Hardswish: forward_act_hook,
    nn.Hardsigmoid: forward_act_hook,
    REU: forward_act_hook,
    # Poolings
    nn.AvgPool2d: forward_pool_hook,
    nn.MaxPool2d: forward_pool_hook,
    nn.AdaptiveAvgPool2d: forward_pool_hook,
    # Batch Normalization
    nn.BatchNorm2d: forward_bn_hook,
    # Fully Connected
    nn.Linear: forward_linear_hook
}
