import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

from optimizations.fp16 import get_dtype
from optimizations.quantization import get_quantization_config


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def load_model(
    precision="fp32",
    quantization=None,
    attention=None
):

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    tokenizer.padding_side = "left"

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_args = {}

    if quantization is not None:

        model_args["quantization_config"] = (
            get_quantization_config(quantization)
        )

        model_args["device_map"] = "auto"

    else:

        model_args["torch_dtype"] = get_dtype(precision)

    if attention is not None:
        model_args["attn_implementation"] = attention

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        **model_args
    )

    if quantization is None:
        model = model.to("cuda")

    model.eval()

    return model, tokenizer