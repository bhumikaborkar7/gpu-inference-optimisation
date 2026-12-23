def create_batches(prompts, batch_size):

    batches = []

    for i in range(0, len(prompts), batch_size):

        batch = prompts[i:i + batch_size]

        batches.append(batch)

    return batches