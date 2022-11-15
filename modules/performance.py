import pathmagic

from config import cfg

import gc
import torch
import numpy as np
import torch.cuda as cuda
import tensorrt as trt

from tqdm import tqdm
from collections import defaultdict
from typing import Optional, Tuple, List
from decimal import Decimal, getcontext

assert pathmagic

# Precision of 4
getcontext().prec = 4


# class ModelData(object):
#     INPUT_NAME = "input_img"
#     INPUT_SHAPE = (3, cfg.DATASET.IMAGE_SIZE, cfg.DATASET.IMAGE_SIZE)
#     OUTPUT_NAME = "output_prob"
#     OUTPUT_SIZE = cfg.DATASET.NUM_CLASSES
#     DTYPE = trt.float32
#
#
# def populate_network(network, weights):
#     input_tensor = network.add_input(name=ModelData.INPUT_NAME, dtype=ModelData.DTYPE, shape=ModelData.INPUT_SHAPE)
#
#     # ************* Layer1 ************************
#
#
#
#     # ************AdderLayer1**********************
#     adder1_w = weights['adder1.adder'].numpy()
#     adder1_w = adder1_w.astype('float32')
#
#     in_ch = input_tensor.shape[0]
#     in_h = input_tensor.shape[1]
#     in_w = input_tensor.shape[2]
#     adder1_plugin = get_adder2d_plugin(weights=adder1_w, nbWeights=adder1_w.size, nbInCh=in_ch, nInH=in_h, nInW=in_w,
#                                        filterSize=5, nbFilters=20, stride=1, padding=0)
#     adder1 = network.add_plugin_v2(inputs=[input_tensor], plugin=adder1_plugin)
#
#
#     # **********BatchNormLayer1**********************
#     weight = weights['bn1.weight'].numpy()
#     bias = weights['bn1.bias'].numpy()
#     running_mean = weights['bn1.running_mean'].numpy()
#     running_var = weights['bn1.running_var'].numpy()
#     eps = 1e-5
#
#     scale = weight / np.sqrt(running_var + eps)
#     bias = bias - running_mean * scale
#     power = np.ones_like(scale)
#     bn1 = network.add_scale(adder1.get_output(0), trt.ScaleMode.CHANNEL, bias, scale, power)
#
#
#     # **********MaxPoolLayer1**********************
#     pool1 = network.add_pooling(input=bn1.get_output(0), type=trt.PoolingType.MAX, window_size=(2, 2))
#     pool1.stride = (2, 2)
#
#
#     # ************AdderLayer2**********************
#     adder2_w = weights['adder2.adder'].numpy()
#     adder2_w = adder2_w.astype('float32')
#
#     in_ch = pool1.get_output(0).shape[0]
#     in_h = pool1.get_output(0).shape[1]
#     in_w = pool1.get_output(0).shape[2]
#     adder2_plugin = get_adder2d_plugin(weights=adder2_w, nbWeights=adder2_w.size, nbInCh=in_ch, nInH=in_h, nInW=in_w,
#                                        filterSize=5, nbFilters=50, stride=1, padding=0)
#     adder2 = network.add_plugin_v2(inputs=[pool1.get_output(0)], plugin=adder2_plugin)
#
#
#     # **********BatchNormLayer2**********************
#     weight = weights['bn2.weight'].numpy()
#     bias = weights['bn2.bias'].numpy()
#     running_mean = weights['bn2.running_mean'].numpy()
#     running_var = weights['bn2.running_var'].numpy()
#     eps = 1e-5
#
#     scale = weight / np.sqrt(running_var + eps)
#     bias = bias - running_mean * scale
#     power = np.ones_like(scale)
#     bn2 = network.add_scale(adder2.get_output(0), trt.ScaleMode.CHANNEL, bias, scale, power)
#
#
#     # **********MaxPoolLayer2**********************
#     pool2 = network.add_pooling(input=bn2.get_output(0), type=trt.PoolingType.MAX, window_size=(2, 2))
#     pool2.stride = (2, 2)
#
#
#     # **********FCLayer1***************************
#     fc1_w = weights['fc1.weight'].numpy()
#     fc1_b = weights['fc1.bias'].numpy()
#
#     fc1 = network.add_fully_connected(input=pool2.get_output(0), num_outputs=500, kernel=fc1_w, bias=fc1_b)
#
#
#     # **********ReluLayer1***************************
#     relu1 = network.add_activation(input=fc1.get_output(0), type=trt.ActivationType.TANH)
#
#
#     # **********FCLayer2***************************
#     fc2_w = weights['fc2.weight'].numpy()
#     fc2_b = weights['fc2.bias'].numpy()
#     fc2 = network.add_fully_connected(input=relu1.get_output(0), num_outputs=ModelData.OUTPUT_SIZE, kernel=fc2_w, bias=fc2_b)
#
#
#     # **********SoftMaxLayer1***************************
#     softmax_1 = network.add_softmax(input=fc2.get_output(0))
#
#
#     softmax_1.get_output(0).name = ModelData.OUTPUT_NAME
#     network.mark_output(tensor=softmax_1.get_output(0))
#     # network.mark_output(tensor=adder1.get_output(0))  # for debugging


def compute_avg(list_values):

    # Convert list to np array
    np_array = np.array(list_values)

    # Compute avg
    avg_val = float(round(np.mean(np_array), 2))

    return avg_val


class ModelPerformance:

    def __init__(self, hooks):
        self.hooks = hooks
        self.handles = []
        self.tot_flops = 0
        self.tot_mac = 0
        self.tot_model_mem = 0
        self.model_mem = 0
        self.tot_train_params = 0
        self.tot_ntrain_params = 0

    def reset_performance(self):
        self.tot_flops = 0
        self.tot_mac = 0
        self.model_mem = 0
        self.tot_model_mem = 0
        self.tot_train_params = 0
        self.tot_ntrain_params = 0

    def add_module_variables(self, module):

        if not hasattr(module, '__mac__'):
            module.__mac__ = 0

        if not hasattr(module, '__flops__'):
            module.__flops__ = 0

        if not hasattr(module, '__train_params__'):
            module.__train_params__ = 0

        if not hasattr(module, '__ntrain_params__'):
            module.__ntrain_params__ = 0

        if not hasattr(module, '__model_mem__'):
            module.__model_mem__ = 0

        if not hasattr(module, '__tot_mem__'):
            module.__tot_mem__ = 0

    def register_hooks(self, module):

        if type(module) in self.hooks:

            self.handles += [
                module.register_forward_hook(self.hooks[type(module)])
            ]

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()

    def get_flops(self, module):
        self.tot_flops += module.__flops__

    def get_mac(self, module):
        self.tot_mac += module.__mac__

    def get_params(self, module):
        self.tot_train_params += module.__train_params__
        self.tot_ntrain_params += module.__ntrain_params__

    def get_mem(self, module):
        self.model_mem += module.__model_mem__
        self.tot_model_mem += module.__tot_mem__

    def get_tot_flops(self):
        return float(Decimal(float(self.tot_flops)) / Decimal(1e6))

    def get_tot_mac(self):
        return float(Decimal(self.tot_mac) / Decimal(1e6))

    def get_tot_params(self):
        return float(Decimal(self.tot_train_params + self.tot_ntrain_params) / Decimal(1e6))

    def get_tot_mem(self):
        return self.tot_model_mem

    def get_model_mem(self):
        return self.model_mem

    def run_warmups(self, num_warmups, model, data):
        with torch.no_grad():
            for _ in tqdm(range(num_warmups), desc="Warmups Dry-runs"):
                _ = model.forward(data)
        cuda.synchronize()

    def get_model_fwd_bwd_time(self, model, x, y):

        fwd_times = []
        bwd_times = []

        for _ in tqdm(range(100), desc="Measuring fwd/bwd time"):

            # Enable gradients
            for param in model.parameters():
                param.requires_grad = True

            # Synchronize GPU time to measure Forward and Backward pass time
            # correctly
            cuda.synchronize()

            # Create CUDA timers
            start_time = cuda.Event(enable_timing=True)
            end_time = cuda.Event(enable_timing=True)

            # Forward pass
            start_time.record()
            pred = model(x)
            end_time.record()
            cuda.synchronize()

            # Estimate forward pass time
            fwd_time = round(start_time.elapsed_time(end_time), 4)
            fwd_time = fwd_time / x.shape[0]
            fwd_times.append(fwd_time)

            # Backward pass
            model.zero_grad()
            start_time.record()
            pred.backward(y)
            end_time.record()
            cuda.synchronize()

            # Estimate backward pass time
            bwd_time = round(start_time.elapsed_time(end_time), 4)
            bwd_time = bwd_time / x.shape[0]
            bwd_times.append(bwd_time)

            # Disable gradients
            for param in model.parameters():
                param.requires_grad = False

        # Calculate the average
        fwd_time = compute_avg(fwd_times)
        bwd_time = compute_avg(bwd_times)

        return fwd_time, bwd_time

    def get_model_infer_time(self, model, x):

        # Freeze parameters
        for param in model.parameters():
            param.requires_grad = False

        infer_times = []
        for _ in tqdm(range(100), desc="Measuring inference time"):

            # Synchronize GPU time ad measure Forward pass
            cuda.synchronize()

            # Create CUDA timers
            start_time = cuda.Event(enable_timing=True)
            end_time = cuda.Event(enable_timing=True)

            # Inference time
            start_time.record()
            _ = model(x)
            end_time.record()
            cuda.synchronize()

            # Estimate inference time
            infer_time = start_time.elapsed_time(end_time)
            # infer_time = infer_time / x.shape[0]
            infer_times.append(infer_time)

        # Calculate the average
        infer_time = compute_avg(infer_times)

        return infer_time

    def model_benchmark(self, model, input_shape=(32, 3, 224, 224),
                        dtype='fp32', nwarmup=50, nruns=100):

        # Freeze parameters
        for param in model.parameters():
            param.requires_grad = False

        # Create dummy input
        input_data = torch.randn(input_shape)
        input_data = input_data.to("cuda")

        # Create module variables
        model.apply(self.add_module_variables)

        # Register hooks
        model.apply(self.register_hooks)

        # Run model
        model(input_data)

        # Remove model hooks
        self.remove_hooks()

        # Get params
        model.apply(self.get_params)

        # Get flops
        model.apply(self.get_flops)

        # Get mac
        model.apply(self.get_mac)

        # Get mem
        model.apply(self.get_mem)

        # Warming up
        print("[INFO] Warmup begins...")
        self.run_warmups(nwarmup, model, input_data.expand(32, -1, -1, -1))
        print("[INFO] Warmup ends...")

        # Measure Inference Time
        print("[INFO] Measuring inference time begins...")
        model_infer_time = self.get_model_infer_time(model, input_data)
        print("[INFO] Measuring inference time ends...")

        # Get total model params
        model_params = self.get_tot_params()

        # Get total flops
        model_flops = self.get_tot_flops()

        # Get total MACs
        model_mac = self.get_tot_mac()

        # Get total memory footprint
        model_memf = self.get_tot_mem()
        model_mem = self.get_model_mem()

        # Convert to float and rounding
        model_infer_time = round(float(model_infer_time), 4)
        model_flops = round(float(model_flops), 4)
        model_mac = round(float(model_mac), 4)
        model_memf = round(float(model_memf), 4)

        # Get model performance metrics (FLOPs, MACs, memory footprint)
        print("[INFO] Model Input shape:", input_data.size())
        print(f'[INFO] Model Params (M): {model_params}')
        print(f'[INFO] Model FLOPs (M): {model_flops}')
        print(f'[INFO] Model MAC (M): {model_mac}')
        print(f'[INFO] Model Memory Footprint (MB): {model_memf}')
        print(f'[INFO] Model Memory (MB): {model_mem}')
        print(f'[INFO] Model Average inference time: {model_infer_time}')

        return model_infer_time, model_flops, model_mac, model_memf

    def get_model_performance(self, model):
        dummy_x = torch.rand(size=(3, model.cfg.MODEL.IMAGE_SIZE, model.cfg.MODEL.IMAGE_SIZE))
        dummy_x = dummy_x.to(model.cfg.MODEL.DEVICE)

        # Create module variables
        model.apply(self.add_module_variables)

        # Register hooks
        model.apply(self.register_hooks)

        # Run model
        model(dummy_x.unsqueeze(0))

        # Get mac
        model.apply(self.get_mac)

        # Get mem
        model.apply(self.get_mem)

        # Measure Inference Time
        model_infer_time = self.get_model_infer_time(model, dummy_x.unsqueeze(0))

        # Get total MACs
        model_mac = self.get_tot_mac()

        # Get total memory footprint
        model_memf = self.get_tot_mem()

        # Cleaning memory
        gc.collect()
        cuda.empty_cache()
        del dummy_x

        return model_infer_time, model_mac, model_memf


class ModelSummary():
    """A memory reporter that collects tensors and memory usages
    Parameters:
        - model: an extra nn.Module can be passed to infer the name
        of Tensors
    """
    def __init__(self, model: Optional[torch.nn.Module] = None):
        self.tensor_name = {}
        self.device_mapping = defaultdict(list)
        self.device_tensor_stat = {}
        # to numbering the unknown tensors
        self.name_idx = 0

        tensor_names = defaultdict(list)
        if model is not None:
            assert isinstance(model, torch.nn.Module)
            # for model with tying weight, multiple parameters may share
            # the same underlying tensor
            for name, param in model.named_parameters():
                tensor_names[param].append(name)

        for param, name in tensor_names.items():
            self.tensor_name[id(param)] = '+'.join(name)

    def _get_tensor_name(self, tensor: torch.Tensor) -> str:
        tensor_id = id(tensor)
        if tensor_id in self.tensor_name:
            name = self.tensor_name[tensor_id]
        # use numbering if no name can be inferred
        else:
            name = type(tensor).__name__ + str(self.name_idx)
            self.tensor_name[tensor_id] = name
            self.name_idx += 1
        return name

    def collect_tensor(self):
        """Collect all tensor objects tracked by python
        NOTICE:
            - the buffers for backward which is implemented in C++ are
            not tracked by python's reference counting.
            - the gradients(.grad) of Parameters is not collected, and
            I don't know why.
        """
        #FIXME: make the grad tensor collected by gc
        objects = gc.get_objects()
        tensors = [obj for obj in objects if isinstance(obj, torch.Tensor)]
        for t in tensors:
            self.device_mapping[t.device].append(t)

    def get_stats(self):
        """Get the memory stat of tensors and then release them
        As a memory profiler, we cannot hold the reference to any tensors, which
        causes possibly inaccurate memory usage stats, so we delete the tensors after
        getting required stats"""
        visited_data = {}
        self.device_tensor_stat.clear()

        def get_tensor_stat(tensor: torch.Tensor) -> List[Tuple[str, int, int, int]]:
            """Get the stat of a single tensor
            Returns:
                - stat: a tuple containing (tensor_name, tensor_size,
            tensor_numel, tensor_memory)
            """
            assert isinstance(tensor, torch.Tensor)

            name = self._get_tensor_name(tensor)
            if tensor.is_sparse:
                indices_stat = get_tensor_stat(tensor._indices())
                values_stat = get_tensor_stat(tensor._values())
                return indices_stat + values_stat

            numel = tensor.numel()

            # tensor.storage should be the actual object related to memory
            # allocation
            data_ptr = tensor.storage().data_ptr()
            if data_ptr in visited_data:
                name = '{}(->{})'.format(
                    name,
                    visited_data[data_ptr],
                )
            else:
                visited_data[data_ptr] = name

            size = tuple(tensor.size())
            # torch scalar has empty size
            if not size:
                size = (1,)

            return [(name, size, numel)]

        for device, tensors in self.device_mapping.items():
            tensor_stats = []
            for tensor in tensors:

                if tensor.numel() == 0:
                    continue
                stat = get_tensor_stat(tensor)  # (name, shape, numel, memory_size)
                tensor_stats += stat
                if isinstance(tensor, torch.nn.Parameter):
                    if tensor.grad is not None:
                        # manually specify the name of gradient tensor
                        self.tensor_name[id(tensor.grad)] = '{}.grad'.format(
                            self._get_tensor_name(tensor)
                        )
                        stat = get_tensor_stat(tensor.grad)
                        tensor_stats += stat

            self.device_tensor_stat[device] = tensor_stats

        self.device_mapping.clear()

    def print_stats(self, verbose: bool = False, target_device: Optional[torch.device] = None) -> None:
        # header
        show_reuse = verbose
        template_format = '{:<40s}{:>20s}'
        print(template_format.format('Element type', 'Size') )
        for device, tensor_stats in self.device_tensor_stat.items():
            # By default, if the target_device is not specified,
            # print tensors on all devices
            if target_device is not None and device != target_device:
                continue
            print('-' * 79)
            total_numel = 0
            for stat in tensor_stats:
                name, size, numel = stat
                if not show_reuse:
                    name = name.split('(')[0]
                print(template_format.format(
                    str(name),
                    str(size),
                ))
                total_numel += numel

            print('-'*79)
            print('Total Tensors: {}'.format(total_numel))
            print('-'*79)

    def report(self, verbose: bool = False, device: Optional[torch.device] = None) -> None:
        """Interface for end-users to directly print the memory usage
        args:
            - verbose: flag to show tensor.storage reuse information
            - device: `torch.device` object, specify the target device
            to report detailed memory usage. It will print memory usage
            on all devices if not specified. Usually we only want to
            print the memory usage on CUDA devices.
        """
        self.collect_tensor()
        self.get_stats()
        self.print_stats(verbose, target_device=device)
