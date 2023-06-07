import pathmagic

import gc
import torch
import time
import math
import pathlib
import pandas as pd
import torch.cuda as cuda


from tqdm import tqdm
from decimal import Decimal, getcontext
import torchvision.transforms as transforms

from modules.utils import compute_avg
from modules.dataset import TSDataset

assert pathmagic

# Precision of 4
getcontext().prec = 4


import sys
def allocate_tensor(shape):

    # Get the batch size
    batch_size = shape[0]

    # calculate size of tensor in bytes
    tensor = torch.zeros(size=shape, dtype=torch.float32)
    element_size = tensor.element_size()
    fact_numel = tensor.storage().size()
    fact_memory_size = fact_numel * element_size

    # For any tensor PyTorch Allocate at least 512 Bytes, so we round up to
    # a multiple of 512
    tensor_size = math.ceil(fact_memory_size / 512) * 512

    # Convert bytes to MB
    tensor_size /= 1e+6

    # Convert MB to GB
    tensor_size /= 1000

    # Multiply by the batch size
    tensor_size *= batch_size

    # get available memory
    free_memory = torch.cuda.get_device_properties(0).total_memory - \
        torch.cuda.memory_allocated(0)

    # Convert bytes to MB
    free_memory /= 1e+6

    # Convert MB to GB
    free_memory /= 1000

    # SO and basic graphics
    free_memory -= 0.75

    # CUDA Context, CuDNN and other packages
    free_memory -= 1.60

    # Rounding
    tensor_size = round(tensor_size, 2)
    free_memory = round(free_memory, 2)

    # Estimate real free memory
    # free_memory -= tensor_size
    print(f"Size of tensor to be allocated (after adjustment): {tensor_size} GB")

    if tensor_size > free_memory:
        print(f"[ERROR]: Not enough memory to allocate \
              tensor of shape {shape}")
        print(f"Size of tensor to be allocated: {tensor_size} GB")
        return False
    else:
        print(f"Free memory available: {free_memory} GB")
        return True


def compute_fps(inference_time):

    # Convert inference times (ms to sec)
    inference_time = inference_time / 1000

    # Compute the frames per sec (FPS)
    fps = 1 / inference_time

    fps = round(fps, 1)

    return fps


class Performance:

    def __init__(self, hooks):
        self.hooks = hooks
        self.handles = []
        self.tot_flops = 0
        self.tot_mac = 0
        self.tot_mem = 0
        self.layers = []

    def reset_performance(self):
        self.tot_flops = 0
        self.tot_mac = 0
        self.tot_mem = 0
        self.layers = []

    def add_module_variables(self, module):

        if not hasattr(module, '__layers__'):
            module.__layers__ = None

        if not hasattr(module, '__mac__'):
            module.__mac__ = 0

        if not hasattr(module, '__flops__'):
            module.__flops__ = 0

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

    def get_mem(self, module):
        self.tot_mem += module.__tot_mem__

    def get_module_info(self, module):
        self.layers.append(module.__layers__)

    def get_tot_flops(self):
        return float(Decimal(float(self.tot_flops)) / Decimal(1e9))

    def get_tot_mac(self):
        return float(Decimal(self.tot_mac) / Decimal(1e9))

    def get_tot_mem(self):
        return float(Decimal(self.tot_mem) / Decimal(1e6))

    def run_warmups(self, num_warmups, model, data):
        with torch.no_grad():
            for _ in tqdm(range(num_warmups), desc="[Running] Warmups Dry-runs"):
                _ = model.forward(data)
        cuda.synchronize()

    def get_model_fwd_bwd_time(self, model, x, y):

        fwd_times = []
        bwd_times = []

        for _ in tqdm(range(100), desc="[Running] Measuring fwd/bwd time"):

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
            # fwd_time = fwd_time / x.shape[0]
            fwd_times.append(fwd_time)

            # Backward pass
            model.zero_grad()
            start_time.record()
            pred.backward(y)
            end_time.record()
            cuda.synchronize()

            # Estimate backward pass time
            bwd_time = round(start_time.elapsed_time(end_time), 4)
            # bwd_time = bwd_time / x.shape[0]
            bwd_times.append(bwd_time)

            # Disable gradients
            for param in model.parameters():
                param.requires_grad = False

        # Calculate the average
        fwd_time = compute_avg(fwd_times)
        bwd_time = compute_avg(bwd_times)

        # Round precision
        fwd_time = round(fwd_time, 2)
        bwd_time = round(bwd_time, 2)

        return fwd_time, bwd_time

    def get_model_infer_time(self, model, x):

        # Freeze parameters
        for param in model.parameters():
            param.requires_grad = False

        infer_times = []
        for _ in tqdm(range(100), desc="[Running] Measuring inference time"):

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

    def get_model_fps(self, model, x):

        # Freeze parameters
        for param in model.parameters():
            param.requires_grad = False

        tot_fps = []
        for _ in tqdm(range(100), desc="[Running] Measuring FPS"):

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

            # Convert inference time to FPS
            fps = compute_fps(infer_time)

            # Saving each fps estimation
            tot_fps.append(fps)

        return tot_fps


    def model_benchmark(self, model, input_shape=(32, 3, 224, 224),
                        dtype='fp32', nwarmup=100, nruns=100):

        # Freeze parameters
        for param in model.parameters():
            param.requires_grad = False

        # Get model params
        params = sum(p.numel() for p in model.parameters())
        params = float(Decimal(params) / Decimal(1e6))

        # Create dummy input
        input_data = torch.randn(input_shape)
        input_data = input_data.to("cuda")

        # Create module variables
        model.apply(self.add_module_variables)

        # Register hooks
        model.apply(self.register_hooks)

        # Run model
        output = model(input_data)

        # Remove model hooks
        self.remove_hooks()

        # Get flops
        model.apply(self.get_flops)

        # Get mac
        model.apply(self.get_mac)

        # Get mem
        model.apply(self.get_mem)

        # Get layers info
        model.apply(self.get_module_info)

        # Remove None items
        layers_info = [layer for layer in self.layers if layer is not None]

        # Warming up
        print("[INFO] Warmup begins...")
        self.run_warmups(nwarmup, model, input_data.expand(1, -1, -1, -1))
        print("[INFO] Warmup ends...")

        # Measure Inference Time
        print("[INFO] Measuring inference time begins...")
        infer_time = self.get_model_infer_time(model, input_data)
        print("[INFO] Measuring inference time ends...")

        # Measure Total FPS
        print("[INFO] Measuring FPS begins...")
        tot_fps = self.get_model_fps(model, input_data)
        print("[INFO] Measuring FPS ends...")

        # Get total flops
        flops = self.get_tot_flops()

        # Get total MACs
        mac = self.get_tot_mac()

        # Get total memory footprint
        memf = self.get_tot_mem()

        # Convert to float and rounding
        params = round(float(params), 4)
        flops = round(float(flops), 6)
        mac = round(float(mac), 6)
        memf = round(float(memf), 4)

        # Get FPS
        fps = compute_fps(infer_time)
        infer_time = round(float(infer_time), 2)

        # Get model performance metrics (FLOPs, MACs, memory footprint)
        print("[INFO] Model Input Shape:", input_data.size())
        print("[INFO] Model Output Shape:", output.size())
        print(f'[RESULTS] Model Params (M): {params}')
        print(f'[RESULTS] Model FLOPs (G): {flops}')
        print(f'[RESULTS] Model MAC (G): {mac}')
        print(f'[RESULTS] Model Memory Footprint (MB): {memf}')
        print(f'[RESULTS] Model Average Inference Time: {infer_time}')
        print(f'[RESULTS] Model FPS: {fps}')

        return tot_fps, fps, infer_time, flops, mac, memf, params, layers_info

    def read_data(self, img_size):

        # Create transformation
        data_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # Getting data workspace
        workspace_path = pathlib.Path().absolute()
        workspace_path = workspace_path.parent
        workspace_path = str(workspace_path)

        # Setting the data path
        dataset_name = "lisaC"
        data_path = workspace_path + '/' + "data" + '/'
        data_path += dataset_name
        data_path += '/'

        # Read Test set
        csv_test = data_path + "gt_test.csv"
        df_test = pd.read_csv(csv_test, sep=";", engine="python")

        data = TSDataset(dataset_name=dataset_name.lower(),
                         annotations=df_test,
                         root_path=data_path,
                         transform=data_transform)

        return data

    def run_test_peak_mem(self, img_size, model, secs):

        # Freeze parameters
        for param in model.parameters():
            param.requires_grad = False

        # Set model to inference mode
        model = model.eval()

        # Send model to gpu
        model = model.to("cuda")
        print("[DEBUG] Send model to GPU")

        # Create dummy input data tensor
        batch_size = 1
        tensor_shape = (batch_size, 3, 448, 448)
        tensor = torch.randn(tensor_shape)

        # Start time
        start_time = time.time()

        data = []
        while time.time() - start_time < secs or batch_size >= 256:

            current_time = time.time()
            elapsed_time = current_time - start_time

            # Send to cuda
            tensor = tensor.to("cuda")
            print(f'[DEBUG] Increased batch size to: {batch_size}')

            # Each 5 secs increase the batch size
            if elapsed_time > 5:

                # Increase the tensor batch size by factor of 2
                batch_size *= 2
                new_tensor_shape = (batch_size, 3, 448, 448)
                print(f'[DEBUG] New Tensor Shape: {new_tensor_shape}')

                # available memory ?
                mem_avail = allocate_tensor(new_tensor_shape)

                if not mem_avail:
                    print(f'[DEBUG] Not more available memory \
                          last batch size is: {batch_size}')
                    # Saving data
                    # data.append([None, None, None])
                    break

                else:
                    new_tensor = torch.randn(new_tensor_shape)
                    new_tensor[:tensor.shape[0], :, :, :] = tensor
                    tensor = new_tensor

                    # Send to cuda
                    tensor = tensor.to("cuda")
                    print(f'[DEBUG] Increased batch size to: {batch_size}')

                # Update start time in order achieve the next 10 secs
                start_time = current_time

                # Synchronize GPU time ad measure Forward pass
                cuda.synchronize()

                # Create CUDA timers
                cu_start_time = cuda.Event(enable_timing=True)
                cu_end_time = cuda.Event(enable_timing=True)

                # Inference time
                cu_start_time.record()
                _ = model(tensor)
                cu_end_time.record()
                cuda.synchronize()

                # Release memory
                # torch.cuda.empty_cache()

                # Estimate inference time
                infer_time = round(cu_start_time.elapsed_time(cu_end_time), 2)

                # Model prediction

                # Saving data
                # data.append([batch_size, infer_time, acc])

            time.sleep(1)
            print(f'[INFO] Elapsed time: {round(elapsed_time)}')

        return data

    def run_test(self, img_size, model, max_runs):
        run = 0

        # Getting the data
        data = self.read_data(img_size)

        while max_runs > run:

            # Getting random sample from dataset
            sample = data.get_random_sample()

            # Extracting data
            (x, y) = sample

            # Adding dummy batch size
            x = x.unsqueeze(0)

            # Send to device
            x = x.to("cuda")

            # Make model prediction
            _ = model(x)

            # Counting runs
            run += 1

            time.sleep(1)
            print(f'[INFO] Run {run} of {max_runs}')

        print("[INFO] All runs are over!!!")

    def get_model_performance(self, model):
        dummy_x = torch.rand(size=(3,
                                   model.cfg.MODEL.IMAGE_SIZE,
                                   model.cfg.MODEL.IMAGE_SIZE))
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
        model_infer_time = self.get_model_infer_time(model,
                                                     dummy_x.unsqueeze(0))

        # Get total MACs
        model_mac = self.get_tot_mac()

        # Get total memory footprint
        model_memf = self.get_tot_mem()

        # Cleaning memory
        gc.collect()
        cuda.empty_cache()
        del dummy_x

        return model_infer_time, model_mac, model_memf
