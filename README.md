# APAN 5560 · Assignment 5
## From generation to reasoning

The chosen rule is that a response begins with `Answer:`. The API returns the decoded continuation directly. The input prompt contains only the question label, question and newline.

### Run
Use Docker with internet access during the build and about 4 GB of available RAM. The CPU image trains once at build time and checks both endpoints before serving. The running container uses local weights.

```sh
docker build --progress=plain -t apan5 .
docker run --rm -p 8000:8000 apan5
```

In another terminal, compare the same input with and without the policy. Interactive documentation is at http://localhost:8000/docs.

```sh
curl -fsS http://localhost:8000/health
curl -fsS http://localhost:8000/metrics
curl -fsS http://localhost:8000/generate_with_llm -H 'Content-Type: application/json' -d '{"start_word":"Why is the sky blue?","length":40}'
curl -fsS http://localhost:8000/generate_with_rl -H 'Content-Type: application/json' -d '{"start_word":"Why is the sky blue?","length":40}'
```

Both POST routes return a JSON object with a generated_text string. Length caps new tokens at 3–128, including the opening. The prompt is truncated to 96 tokens plus a newline. Empty prompts and invalid lengths return HTTP 422.

### Method

1. **Module 9 reconstruction.** The activity provides a recipe without weights. I use [GPT-2](https://huggingface.co/openai-community/gpt2) with the highest-ranked answer for each of 40 distinct short [Nectar](https://huggingface.co/datasets/berkeley-nest/Nectar) prompts. Two DataLoaders separate the first 32 examples from the last eight. One epoch updates GPT-2's final block and final layer normalization on answer tokens only. The small sample keeps the CPU build practical. To reuse an existing compatible GPT-2 checkpoint and tokenizer, run `MODULE9_MODEL=/path/to/model python train.py` locally with the dependencies from the Dockerfile.
2. **RL post-training.** A trainable output bias starts at zero for every vocabulary item at each of the two opening positions. The state is the prompt and tokens so far. The action is a token. A wrong token ends the format episode. Producing Answer earns 0.25, then a colon earns another 0.75. Later tokens earn no reward. The frozen QA model supplies state logits, which can be cached since only the opening head changes.
3. **Policy gradient.** At a state all incorrect tokens have the same return, so sampling a correct/incorrect event exactly marginalizes the other actions. With conditional success probabilities p and q, the expected return is 0.25p + 0.75pq. I average its exact gradient with a REINFORCE estimate using 16 rollouts per prompt and detached expected return as a baseline. The exact term supplies a signal even if all initial samples miss. Adam updates the policy for 100 steps with seed 5560. Decoding uses the full vocabulary at every step.
4. **Evaluation.** GET /metrics reports held-out greedy prefix rates before and after RL, plus rates requiring additional nonblank content. Reward history entries contain step, expected return and sampled return. These measure format compliance only. A short fine-tuning run can still yield inaccurate, repetitive or incomplete answers. Run `docker run --rm apan5 python verify.py` to repeat the tests.

The checkpoint directory contains the QA weights and tokenizer, policy.safetensors and metrics.json. No training examples or credentials are required at inference time.
