"""Token-level policy and decoding shared by training and serving."""
import torch
from torch import nn
from transformers import LogitsProcessor, LogitsProcessorList


def prompt(tok, question):
    return tok.encode("Question: " + question.strip())[:96] + tok.encode("\n")


class OpeningPolicy(nn.Module):
    def __init__(self, steps, vocab):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(steps, vocab))

    def forward(self, logits):
        return logits + self.bias


class Adapt(LogitsProcessor):
    def __init__(self, policy, start):
        self.policy, self.start = policy, start

    def __call__(self, input_ids, scores):
        step = input_ids.shape[1] - self.start
        if step < len(self.policy.bias):
            return scores + self.policy.bias[step]
        return scores


@torch.inference_mode()
def decode(model, tok, question, length, policy=None):
    ids = torch.tensor([prompt(tok, question)])
    processors = LogitsProcessorList()
    if policy is not None:
        processors.append(Adapt(policy, ids.size(1)))
    output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                            max_new_tokens=length, do_sample=False,
                            no_repeat_ngram_size=4, pad_token_id=tok.eos_token_id,
                            logits_processor=processors)
    return tok.decode(output[0, ids.size(1):], skip_special_tokens=True)
