import pathmagic

import sys
import math
import torch
import torch.nn as nn

from functools import reduce

assert pathmagic

# some pytorch low-level memory management constant
# the minimal allocate memory size (Byte)
PYTORCH_MIN_ALLOCATE = 2 ** 9
# the minimal cache memory size (Byte)
PYTORCH_MIN_CACHE = 2 ** 20

ACT_FUNCS = ["leakyrelu", "relu", "hardswish", "hardsigmoid"]
POOL_OPS = ["maxpool2d", "avgpool2d", "adaptiveavgpool2d"]
CUSTOM_OPS = ["addsbc", "egeblock"]
# class EGEBlock(nn.Module):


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


def mem_estimator(module: nn.Module,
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

    # Calculate model memory
    model_mem = params_mem + buffers_mem
    tot_mem = model_mem + input_mem + output_mem

    return model_mem, tot_mem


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


def mac_counter(module, input, output):
    mac = 0.0

    # Getting the macs
    mac_in = compute_macin(module, input, output)
    mac_w = compute_macw(module, input, output)
    mac_out = compute_macout(module, input, output)

    # Computing the total mac complexity
    mac = mac_in + mac_w + mac_out

    return mac


def flops_counter(module, input, output):
    # Get name
    op_name = module.__class__.__name__.lower()
    # print(f'[DEBUG] FLOPs Operation Name: {op_name}')
    flops = 0

    if op_name == "conv2d":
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

    elif op_name in POOL_OPS:
        # Formula (avg pool) --> C_in x D^w_out x D^h_out x K_w x K_h
        # Formula (max pool) --> C_in x D^w_out x D^h_out x K_w x K_h x 2

        # Getting the shape of the input tensor (D^h_out x D^w_out)
        output_dims = torch.tensor(output.shape[-2:])

        # Getting the input channels (C_in)
        input = input[0]
        in_channels = input.shape[1]

        # Computing flops for pool operation
        if op_name == "adaptiveavgpool2d":
            flops = in_channels * torch.prod(output_dims)

        elif op_name == "avgpool2d" or op_name == "maxpool2d":
            # Getting the kernel size (K_w x K_h)
            kernel_dims = torch.tensor(module.kernel_size)

            flops = in_channels * torch.prod(output_dims) \
                * torch.prod(kernel_dims)

        if op_name == "maxpool2d":
            flops *= 2

    elif op_name == "batchnorm2d":
        # Formula --> 4 x C_in x D^w_out x D^h_out

        input = input[0]
        in_channels = input.shape[1]
        output_dims = torch.tensor(output.shape[-2:])

        flops = 4 * in_channels * torch.prod(output_dims)

    elif op_name in ACT_FUNCS:
        # Formula = C x H x W
        # Get the shape of the input tensor
        input_shape = list(input[0].size())
        return reduce(lambda x, y: x * y, input_shape)

    elif op_name == "linear":
        # Formula --> (N_in x N_out) + bias
        input = input[0]
        input = torch.tensor(input.shape)
        output_dims = torch.tensor(output.shape[-2:])
        bias_flops = output_dims.shape[-1] if module.bias is not None else 0
        flops = torch.prod(input) * torch.prod(output_dims) + bias_flops

    else:
        raise ValueError(f"Unsupported operation name: {op_name}")

    if isinstance(flops, torch.Tensor):
        flops = flops.item()

    return flops


def get_module_info(module, input, output):

    # Get name
    op_name = module.__class__.__name__.lower()

    if op_name == "conv2d":
        op_name = "conv"

        # Getting Input and Output Shapes
        input_shape = str(input[0].shape[-3]) + "x" + \
            str(input[0].shape[-2]) + "x" + str(input[0].shape[-1])

        output_shape = str(output.shape[-3]) + "x" + \
            str(output.shape[-2]) + "x" + str(output.shape[-1])

        # Getting the kernel size (K_w x K_h)
        kernel_size = list(module.kernel_size)
        kernel_size = str(kernel_size[-2]) + "x" + str(kernel_size[-1])

        # Getting in/out channels
        # in_channels = module.in_channels
        # out_channels = module.out_channels

        # Getting the stride
        s = list(module.stride)
        s = str(s[-2]) + "x" + str(s[-1])

        # Getting the number of groups
        g = str(module.groups)

        # Getting dilation rate
        dil = list(module.dilation)
        dil = str(dil[-2]) + "x" + str(dil[-1])

        layer_info = {
            "op_name": op_name,
            "input": input_shape,
            "output": output_shape,
            "ks": kernel_size,
            "dil": dil,
            "g": g,
            "s": s,
        }

    elif op_name in POOL_OPS:

        # Rename
        if op_name == "adaptiveavgpool2d":
            op_name = "adap_avg_pool"
        elif op_name == "adaptivemaxpool2d":
            op_name = "adap_max_pool"
        elif op_name == "avgpool2d":
            op_name = "avg_pool"

        # Getting Input and Output Shapes
        input_shape = str(input[0].shape[-3]) + "x" + \
            str(input[0].shape[-2]) + "x" + str(input[0].shape[-1])

        output_shape = str(output.shape[-3]) + "x" + \
            str(output.shape[-2]) + "x" + str(output.shape[-1])

        if op_name != "avg_pool":
            # TODO: Check this shit

            # Getting the kernel size
            kernel_size = str(module.output_size)

        else:
            kernel_size = list(module.kernel_size)
            kernel_size = str(kernel_size[0]) + "x" + str(kernel_size[1])

        if hasattr(module, 'groups'):
            g = module.num_groups
        else:
            g = 1

        if op_name == "adap_avg_pool":
            s = 1
        else:
            s = module.stride

        layer_info = {
            "op_name": op_name,
            "input": input_shape,
            "output": output_shape,
            "ks": kernel_size,
            "g": g,
            "s": s,
        }

    elif op_name == "batchnorm2d":
        op_name = "bn"

        # Getting Input and Output Shapes
        input_shape = str(input[0].shape[-3]) + "x" + \
            str(input[0].shape[-2]) + "x" + str(input[0].shape[-1])

        output_shape = str(output.shape[-3]) + "x" + \
            str(output.shape[-2]) + "x" + str(output.shape[-1])

        layer_info = {
            "op_name": op_name,
            "input": input_shape,
            "output": output_shape,
            "ks": '',
            "g": '',
            "dil": '',
            "s": '',
        }

    elif op_name == "linear":
        in_features = module.in_features
        out_features = module.out_features

        if hasattr(module, 'groups'):
            g = module.groups
        else:
            g = 1

        layer_info = {
            "op_name": op_name.lower(),
            "input": in_features,
            "output": out_features,
            "ks": '',
            "g": '',
            "dil": '',
            "s": '',
        }

    elif op_name in ACT_FUNCS:

        # Getting Input and Output Shapes
        input_shape = str(input[0].shape[-3]) + "x" + \
            str(input[0].shape[-2]) + "x" + str(input[0].shape[-1])

        if hasattr(module, 'groups'):
            g = module.num_groups
        else:
            g = 1

        layer_info = {
            "op_name": op_name.lower(),
            "input": input_shape,
            "output": '',
            "ks": '',
            "dil": '',
            "g": g,
            "s": '',
        }

    else:
        layer_info = {}

    return layer_info


def profiler_hook(module, input, output):

    # Get module name
    # op_name = module.__class__.__name__.lower()
    # print(f'[DEBUG] Operation Name: {op_name}')

    # Getting layer info
    layer_info = get_module_info(module, input, output)

    # Calculate flops (floating point operations)
    flops = flops_counter(module, input, output)

    # Calculate mac (memory access cost)
    mac = mac_counter(module, input, output)

    # Estimate memory needed
    model_mem, tot_mem = mem_estimator(module, input, output)

    # Add to module
    if len(layer_info) != 0:
        module.__layers__ = layer_info

    module.__flops__ += flops
    module.__mac__ += mac
    module.__model_mem__ += model_mem
    module.__tot_mem__ += tot_mem


HOOKS = {
    # Convolutions
    nn.Conv2d: profiler_hook,
    # Activations
    nn.Sigmoid: profiler_hook,
    nn.ReLU: profiler_hook,
    nn.ReLU6: profiler_hook,
    nn.Hardswish: profiler_hook,
    nn.Hardsigmoid: profiler_hook,
    nn.LeakyReLU: profiler_hook,
    # Poolings
    nn.AvgPool2d: profiler_hook,
    nn.MaxPool2d: profiler_hook,
    nn.AdaptiveAvgPool2d: profiler_hook,
    # Batch Normalization
    nn.BatchNorm2d: profiler_hook,
    # Fully Connected
    nn.Linear: profiler_hook
}
