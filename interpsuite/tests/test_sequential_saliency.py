"""Saliency in multi-token generation: one score per input token and generated token."""
import torch
import transformers

from interpsuite import ExplanationRun, GenerationAttributor, GenerationConfig, MaxLogitTarget, Saliency


def test_saliency_with_generation_config_gives_the_token_matrix():
    """Saliency returns one gradient vector per token; the sequential loop used to reject that shape."""
    name = "sshleifer/tiny-gpt2"
    tok = transformers.AutoTokenizer.from_pretrained(name)
    model = transformers.AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
    prompt = "The capital of France is"
    inputs = dict(tok(prompt, return_tensors="pt"))
    n_input = inputs["input_ids"].shape[1]
    out = ExplanationRun(model=model, inputs=inputs, target_spec=MaxLogitTarget(), method=Saliency(),
                         task_type="generation", tokenizer=tok, seed=0,
                         generation_config=GenerationConfig(max_new_tokens=2)).execute()
    matrix = torch.as_tensor(out["canonical"].values).float()
    assert matrix.shape == (n_input, 2)
    assert torch.isfinite(matrix).all() and (matrix >= 0).all() and (matrix != 0).any()
    # the same numbers as the dedicated generation loop
    other = GenerationAttributor(model, tok, method="saliency", max_new_tokens=2).explain(prompt)
    assert torch.allclose(matrix, torch.as_tensor(other.values["attribution_matrix"]).float(), atol=1e-6)
