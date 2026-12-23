import torch


def get_dtype(precision):

    if precision == "fp32":
        return torch.float32

    elif precision == "fp16":
        return torch.float16

    else:
        raise ValueError("Unsupported precision")