"""Reconstruct Module 9, then maximize an opening-format reward."""
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import save_file
from policy import OpeningPolicy, decode, prompt

BASE = "openai-community/gpt2"
DATA = "berkeley-nest/Nectar"
OUT = Path("checkpoint")


def nectar(n):
    from datasets import load_dataset
    rows = load_dataset(DATA, split="train", streaming=True)
    pairs = {}
    for row in rows:
        q = row["prompt"].split("Human:")[-1].split("Assistant:")[0].strip()
        best = min(row["answers"], key=lambda a: int(a["rank"]))
        a = best["answer"].strip()
        if q and a and len(q) <= 320 and not q.startswith("Assistant"):
            pairs.setdefault(q, a)
        if len(pairs) == n:
            return list(pairs.items())
    raise ValueError("Insufficient distinct Nectar examples")


def loaders(tok, pairs, held):
    def collate(batch):
        xs, ys = [], []
        for q, a in batch:
            prefix = prompt(tok, q)
            suffix = tok.encode(a)[:48] + [tok.eos_token_id]
            xs.append(torch.tensor(prefix + suffix))
            ys.append(torch.tensor([-100] * len(prefix) + suffix))
        pad = torch.nn.utils.rnn.pad_sequence
        return dict(input_ids=pad(xs, True, tok.eos_token_id),
                    labels=pad(ys, True, -100),
                    attention_mask=pad([torch.ones_like(x) for x in xs], True))
    return [DataLoader(part, batch_size=2, shuffle=shuffle, collate_fn=collate)
            for part, shuffle in [(pairs[:-held], True), (pairs[-held:], False)]]


def supervised(model, train, test):
    model.requires_grad_(False)
    model.transformer.h[-1].requires_grad_(True)
    model.transformer.ln_f.requires_grad_(True)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-5)
    model.train()
    for batch in train:
        opt.zero_grad()
        loss = model(**batch, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    model.eval().requires_grad_(False)
    with torch.no_grad():
        return sum(model(**b).loss.item() for b in test) / len(test)


@torch.no_grad()
def states(model, tok, questions, goal):
    # The first wrong token terminates the format episode. Only these
    # on-prefix states are reachable before success or failure.
    result = []
    for q in questions:
        ids = torch.tensor([prompt(tok, q) + goal[:-1]])
        h = model.transformer(ids).last_hidden_state[:, -len(goal):]
        result.append(model.lm_head(h)[0])
    return torch.stack(result)


def fit_policy(base, goal):
    policy = OpeningPolicy(len(goal), base.size(-1))
    opt = torch.optim.Adam(policy.parameters(), lr=0.45, eps=1e-16)
    history = []
    for step in range(100):
        logits = policy(base)
        correct = logits.softmax(-1)[:, torch.arange(len(goal)), goal]
        # Exact expected return: +0.25 per first-token success, +0.75
        # for the full prefix. Failures have zero future reward.
        reach = correct.cumprod(dim=1)
        value = 0.25 * reach[:, 0] + 0.75 * reach[:, -1]
        # REINFORCE on sampled trajectories with a state-independent
        # action baseline per prompt, plus exact gradient for sparse rewards.
        draws = torch.distributions.Bernoulli(probs=correct)
        actions = draws.sample((16,))
        hits = actions.cumprod(dim=-1)
        returns = 0.25 * hits[..., 0] + 0.75 * hits[..., -1]
        alive = torch.cat([torch.ones_like(hits[..., :1]), hits[..., :-1]], -1)
        logp = (draws.log_prob(actions) * alive).sum(-1)
        objective = (value.mean() + ((returns - value.detach()) * logp).mean()) / 2
        opt.zero_grad()
        (-objective).backward()
        opt.step()
        if step % 10 == 0 or step == 99:
            history.append([step, value.detach().mean().item(), returns.mean().item()])
    return policy.eval(), history


def run(model, tok, pairs, held, source, existing=False):
    train, test = loaders(tok, pairs, held)
    model.eval()
    report = dict(source=source, train_questions=len(pairs)-held, test_questions=held)
    if not existing:
        report["test_batch_mean_loss"] = supervised(model, train, test)
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    goal = tok.encode("Answer:")
    base = states(model, tok, [q for q, _ in pairs[:-held]], goal)
    policy, report["reward_history"] = fit_policy(base, goal)
    save_file(policy.state_dict(), str(OUT / "policy.safetensors"))
    for name, adapter in [("before", None), ("after", policy)]:
        outputs = [decode(model, tok, q, 18, adapter) for q, _ in pairs[-held:]]
        report[name] = sum(x.startswith("Answer:") for x in outputs) / held
        report[name + "_nonempty"] = sum(x.startswith("Answer:") and
                                        bool(x[7:].strip()) for x in outputs) / held
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    return report


if __name__ == "__main__":
    torch.manual_seed(5560)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    path = os.getenv("MODULE9_MODEL", BASE)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, use_safetensors=True)
    run(model, tok, nectar(40), 8, "Module 9 checkpoint" if path != BASE else BASE + " + " + DATA,
        existing=path != BASE)
