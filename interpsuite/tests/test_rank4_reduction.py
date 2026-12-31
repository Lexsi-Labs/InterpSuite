"""Rank-4 layer outputs: image maps keep their channel axis, attention-internal norms keep their last axis."""
import pytest
import torch
import transformers

from interpsuite import MaxLogitTarget
from interpsuite.calibration.runner import CalibrationRunner
from interpsuite.query.reshape import reduce_layer_tensor, reduce_layer_tensors


def test_image_map_keeps_channels():
    t = torch.rand(2, 3, 4, 4)
    assert reduce_layer_tensor(t, "neuron_1d").shape == (3,)
    assert reduce_layer_tensor(t, "neuron_1d", layer_type="Conv2d").shape == (3,)


@pytest.mark.parametrize("layer_type", ["Qwen3RMSNorm", "LayerNorm"])
def test_norm_inside_attention_keeps_its_last_axis(layer_type):
    five, eight = torch.rand(1, 5, 2, 16), torch.rand(1, 8, 2, 16)  # [batch, tokens, heads, head_dim]
    a = reduce_layer_tensor(five, "neuron_1d", layer_type=layer_type)
    b = reduce_layer_tensor(eight, "neuron_1d", layer_type=layer_type)
    assert a.shape == b.shape == (16,)
    assert torch.allclose(a, five.sum(dim=(0, 1, 2)))


def test_dict_reducer_passes_layer_types():
    out = reduce_layer_tensors({"q_norm": torch.rand(1, 5, 2, 16), "conv": torch.rand(1, 3, 4, 4)}, "neuron_1d",
                               layer_types={"q_norm": "Qwen3RMSNorm", "conv": "Conv2d"})
    assert out["q_norm"].shape == (16,) and out["conv"].shape == (3,)


@pytest.mark.parametrize("method", ["LRP", "IntegratedGradients"])
def test_calibration_adds_qwen3_prompts_of_different_lengths(method):
    """Qwen3 has q_norm and k_norm inside attention. Prompts of 5 and 8 tokens used to stop with a 5 vs 8 error."""
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(
        vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        head_dim=16, intermediate_size=64, max_position_embeddings=64)).eval()
    batches = [{"input_ids": torch.randint(3, 100, (1, n)), "attention_mask": torch.ones(1, n, dtype=torch.long)}
               for n in (5, 8)]
    config = {"return_layer_wise": True, **({"n_steps": 4} if method == "IntegratedGradients" else {})}
    result = CalibrationRunner(method_name=method, target_spec=MaxLogitTarget(), task_type="generation",
                               reduce="mean", method_config=config, signed=True).run(model, batches, seed=0)
    norms = {k: v for k, v in result.neuron_importance.items() if k.endswith(("q_norm", "k_norm"))}
    assert norms and all(v.shape == (16,) for v in norms.values())


def test_calibration_names_the_layer_when_shapes_still_differ():
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(
        vocab_size=100, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        head_dim=16, intermediate_size=64, max_position_embeddings=64)).eval()
    batches = [{"input_ids": torch.randint(3, 100, (1, n)), "attention_mask": torch.ones(1, n, dtype=torch.long)}
               for n in (5, 8)]
    runner = CalibrationRunner(method_name="LRP", target_spec=MaxLogitTarget(), task_type="generation", reduce="mean",
                               method_config={"return_layer_wise": True}, shape_mode="position_1d")
    with pytest.raises(ValueError, match="kept its token axis"):
        runner.run(model, batches, seed=0)
