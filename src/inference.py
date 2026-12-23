import torch


def generate_responses(
    model,
    tokenizer,
    prompts,
    max_new_tokens=100
):

    if isinstance(prompts, str):
        prompts = [prompts]

    messages = [
        [{"role": "user", "content": prompt}]
        for prompt in prompts
    ]

    formatted_prompts = [
        tokenizer.apply_chat_template(
            message,
            tokenize=False,
            add_generation_prompt=True
        )
        for message in messages
    ]

    inputs = tokenizer(
        formatted_prompts,
        return_tensors="pt",
        padding=True
    ).to("cuda")

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id
        )

    input_length = inputs["input_ids"].shape[1]

    generated = outputs[:, input_length:]

    responses = tokenizer.batch_decode(
        generated,
        skip_special_tokens=True
    )

    generated_tokens = (
        (generated != tokenizer.pad_token_id) &
        (generated != tokenizer.eos_token_id)
    ).sum().item()

    return responses, generated_tokens