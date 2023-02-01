import pathmagic

import gc
import torch
import numpy as np
import torch.cuda as cuda

from tqdm import tqdm
from decimal import Decimal, getcontext

assert pathmagic

# Precision of 4
getcontext().prec = 4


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
