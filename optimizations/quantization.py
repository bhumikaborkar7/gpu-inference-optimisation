from transformers import BitsAndBytesConfig


def get_quantization_config(bits):

    if bits == 8:

        return BitsAndBytesConfig(
            load_in_8bit=True
        )

    elif bits == 4:

        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=__import__("torch").float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True
        )

    else:
        raise ValueError("Only 4-bit and 8-bit are supported")