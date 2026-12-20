
import torch
from model import ModelRunner


@torch.inference_mode()
def generate_no_cache(model, tok, prompt, max_new_tokens=20):
    ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
    out_tokens = []
    for _ in range(max_new_tokens):
        out = model(input_ids=ids, use_cache=False)
        next_tok = out.logits[:, -1, :].argmax(-1, keepdim=True)
        out_tokens.append(next_tok.item())
        ids = torch.cat([ids, next_tok], dim=1)
    return tok.decode(out_tokens, skip_special_tokens=True)


def test_cache_matches_no_cache():
    runner = ModelRunner()
    prompts = ["Count to 5.", "What is the capital of France?"]

    for prompt in prompts:
        cached = runner.generate_single(prompt, max_new_tokens=20)
        reference = generate_no_cache(runner.model, runner.tok, prompt, max_new_tokens=20)
        assert cached == reference, f"Mismatch on {prompt!r}:\n  cached:    {cached!r}\n  reference: {reference!r}"

    print("All prompts match.")


if __name__ == "__main__":
    test_cache_matches_no_cache()