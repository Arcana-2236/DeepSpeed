# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os
import torch
from contextlib import contextmanager

from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.compiler import is_compiling

enable_nvtx = True


def instrument_w_nvtx(func):
    """Decorator that records an NVTX range for the duration of the function call.
       Skips NVTX instrumentation when torch.compile is active to avoid graph breaks.
    """

    def wrapped_fn(*args, **kwargs):
        if enable_nvtx and not is_compiling():
            get_accelerator().range_push(func.__qualname__)
        ret_val = func(*args, **kwargs)
        if enable_nvtx and not is_compiling():
            get_accelerator().range_pop()
        return ret_val

    return wrapped_fn


@contextmanager
def profile_nvtx_range(name):
    enabled = os.getenv("ENABLE_NSYS", "0") == "1" and torch.cuda.is_available()
    if enabled:
        get_accelerator().range_push(name)
    try:
        yield
    finally:
        if enabled:
            get_accelerator().range_pop()


@contextmanager
def profile_autograd_nvtx():
    if os.getenv("ENABLE_NSYS", "0") == "1":
        with torch.autograd.profiler.emit_nvtx(record_shapes=False):
            yield
    else:
        yield
