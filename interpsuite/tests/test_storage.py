"""Tests for interpsuite.storage — RunManifest and ArtifactManager round-trip.

Uses pytest's tmp_path; no network, CPU-only.
"""

import json

import pytest
import torch

from interpsuite.core.output import CanonicalOutput, RawOutput
from interpsuite.storage.artifact_manager import ArtifactManager, SaveOptions
from interpsuite.storage.manifest import RunManifest


# --------------------------------------------------------------------------
# RunManifest
# --------------------------------------------------------------------------
def test_manifest_normalizes_task_name():
    m = RunManifest(run_id="r1", task_type="text_classification")
    assert m.task_type == "text-classification"
    m2 = RunManifest(run_id="r2", task_type="causal_lm")
    assert m2.task_type == "generation"


def test_manifest_autopopulates_versions():
    m = RunManifest(run_id="r1")
    assert "torch" in m.library_versions


def test_manifest_to_json_round_trip():
    m = RunManifest(run_id="r1", task_type="text-classification", seed=42)
    payload = m.to_json()
    data = json.loads(payload)
    restored = RunManifest.from_dict(data)
    assert restored.run_id == "r1"
    assert restored.seed == 42
    assert restored.task_type == "text-classification"


def test_manifest_saves_numpy_and_tensor_metrics(tmp_path):
    """Metrics may hold numpy arrays (faithfulness.loo_correlation does) or tensors: saving must not crash."""
    import numpy as np
    metrics = {"faithfulness": {"loo_correlation": {
        "status": "ok", "loo_scores": np.array([0.5, 0.25]), "attribution_scores": torch.tensor([1.0, 2.0]),
        "correlation": np.float32(0.75), "num_features": np.int64(2), "significant": np.bool_(True)}}}
    back = json.loads(RunManifest(run_id="loo", task_type="text-classification", metrics=metrics).to_json())
    loo = back["metrics"]["faithfulness"]["loo_correlation"]
    assert loo["loo_scores"] == [0.5, 0.25] and loo["attribution_scores"] == [1.0, 2.0]
    assert loo["correlation"] == 0.75 and loo["num_features"] == 2 and loo["significant"] is True
    raw = RawOutput(values=torch.ones(1, 3), method_name="IG", target_scalar_value=1.0)
    canonical = CanonicalOutput(values=torch.ones(3), feature_space="token")
    store = ArtifactManager(str(tmp_path))
    store.save_run(RunManifest(run_id="loo", task_type="text-classification", metrics=metrics), raw, canonical)
    assert store.load_manifest("loo").metrics["faithfulness"]["loo_correlation"]["loo_scores"] == [0.5, 0.25]


def test_manifest_from_dict():
    m = RunManifest.from_dict({"run_id": "abc", "model_name": "tiny"})
    assert m.run_id == "abc"
    assert m.model_name == "tiny"


# --------------------------------------------------------------------------
# ArtifactManager round-trip
# --------------------------------------------------------------------------
def _make_run():
    raw = RawOutput(
        values={"input_ids": torch.tensor([[1, 2, 3]])},
        method_name="LRP",
        target_scalar_value=1.5,
        metadata={"layer_wise_neuron_relevance": {"l0": torch.randn(1, 3, 4)}},
    )
    canonical = CanonicalOutput(
        values=torch.tensor([0.1, 0.2, 0.3]), feature_space="token"
    )
    manifest = RunManifest(run_id="run_001", task_type="text-classification", seed=1)
    return manifest, raw, canonical


def test_artifact_manager_save_and_load_round_trip(tmp_path):
    am = ArtifactManager(base_path=str(tmp_path))
    manifest, raw, canonical = _make_run()
    updated = am.save_run(manifest, raw, canonical)

    assert am.run_exists("run_001")
    assert "raw_output" in updated.artifacts
    assert "canonical_output" in updated.artifacts

    loaded_manifest = am.load_manifest("run_001")
    assert loaded_manifest.run_id == "run_001"
    assert loaded_manifest.seed == 1

    loaded_canonical = am.load_output("run_001", "canonical")
    assert isinstance(loaded_canonical, CanonicalOutput)
    assert torch.allclose(loaded_canonical.values, canonical.values)

    loaded_raw = am.load_output("run_001", "raw")
    assert isinstance(loaded_raw, RawOutput)
    assert loaded_raw.method_name == "LRP"


def test_artifact_manager_does_not_mutate_input_manifest(tmp_path):
    am = ArtifactManager(base_path=str(tmp_path))
    manifest, raw, canonical = _make_run()
    original_artifacts = dict(manifest.artifacts)
    am.save_run(manifest, raw, canonical)
    # immutability: input manifest object unchanged
    assert manifest.artifacts == original_artifacts


def test_artifact_manager_run_exists_false_for_missing(tmp_path):
    am = ArtifactManager(base_path=str(tmp_path))
    assert am.run_exists("never_saved") is False


def test_artifact_manager_load_output_invalid_type_raises(tmp_path):
    am = ArtifactManager(base_path=str(tmp_path))
    with pytest.raises(ValueError):
        am.load_output("run_001", "bogus")


def test_artifact_manager_load_missing_output_raises(tmp_path):
    am = ArtifactManager(base_path=str(tmp_path))
    with pytest.raises(FileNotFoundError):
        am.load_output("missing_run", "canonical")


def test_artifact_manager_chunked_layer_wise_round_trip(tmp_path):
    am = ArtifactManager(base_path=str(tmp_path))
    layer_wise = {
        "model.layers.0.mlp": torch.randn(1, 3, 4),
        "model.layers.1.mlp": torch.randn(1, 3, 4),
    }
    index = am.save_layer_wise_chunked("chunk_run", layer_wise)
    assert set(index.keys()) == set(layer_wise.keys())

    loaded = am.load_layer_wise_chunked("chunk_run")
    assert set(loaded.keys()) == set(layer_wise.keys())
    for k in layer_wise:
        assert torch.allclose(loaded[k], layer_wise[k])

    # selective load
    one = am.load_layer_wise_chunked("chunk_run", layer_names=["model.layers.0.mlp"])
    assert list(one.keys()) == ["model.layers.0.mlp"]


def test_artifact_manager_chunked_index_without_load(tmp_path):
    am = ArtifactManager(base_path=str(tmp_path))
    layer_wise = {"l0": torch.randn(1, 2, 3)}
    am.save_layer_wise_chunked("idx_run", layer_wise)
    idx = am.layer_wise_index("idx_run")
    assert "l0" in idx
    assert idx["l0"]["shape"] == [1, 2, 3]


def test_artifact_manager_chunked_missing_layer_raises(tmp_path):
    am = ArtifactManager(base_path=str(tmp_path))
    am.save_layer_wise_chunked("r", {"l0": torch.randn(1, 2, 3)})
    with pytest.raises(KeyError):
        am.load_layer_wise_chunked("r", layer_names=["nonexistent"])


def test_artifact_manager_chunked_missing_run_raises(tmp_path):
    am = ArtifactManager(base_path=str(tmp_path))
    with pytest.raises(FileNotFoundError):
        am.load_layer_wise_chunked("never_saved")


def test_safe_layer_name():
    assert ArtifactManager._safe_layer_name("model.layers.0.mlp") == "model_layers_0_mlp"
    assert ArtifactManager._safe_layer_name("model/layers/0") == "model__layers__0"

def test_manifest_does_not_record_the_hostname_by_default():
    """Manifests are meant to be shared; the machine name is only stored when asked for."""
    assert RunManifest(run_id="r").hostname == ""
    assert RunManifest(run_id="r", hostname="box").hostname == "box"


def test_input_hash_comes_from_the_inputs_not_the_scores(tmp_path):
    """Two methods on one input give one input hash; another input gives another; no recorded hash stays empty."""
    from interpsuite import ExplanationRun, GradientXInput, LogitTarget, Saliency

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(20, 8); self.head = torch.nn.Linear(8, 2)
        def get_input_embeddings(self):
            return self.emb
        def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, **kw):
            x = self.emb(input_ids) if inputs_embeds is None else inputs_embeds
            return type("Out", (), {"logits": self.head(x.mean(1))})()

    torch.manual_seed(0)
    model, am, hashes = Tiny().eval(), ArtifactManager(base_path=str(tmp_path)), {}
    for name, ids, method in [("a_sal", [1, 2, 3], Saliency()), ("a_gxi", [1, 2, 3], GradientXInput()), ("b_sal", [4, 5, 6], Saliency())]:
        inputs = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}
        res = ExplanationRun(model=model, inputs=inputs, target_spec=LogitTarget(1), method=method,
                             task_type="text-classification").execute()
        hashes[name] = am.save_run(RunManifest(run_id=name, task_type="text-classification"), res["raw"], res["canonical"]).input_hash
    assert hashes["a_sal"] and hashes["a_sal"] == hashes["a_gxi"] != hashes["b_sal"]

    manifest, raw, canonical = _make_run()          # a run that recorded no hash
    assert am.save_run(manifest, raw, canonical).input_hash == ""


def test_a_dlbacktrace_run_can_be_saved(tmp_path):
    """The live DLBacktrace context in the metadata cannot be pickled; a saved run leaves it out."""
    context = type("seq", (), {})()                      # like torch.export.Dim: a class pickle cannot look up
    context.model = lambda x: x
    raw = RawOutput(values={"input_ids": torch.tensor([[0.1, 0.2, 0.3]])}, method_name="DLBacktrace",
                    target_scalar_value=None, metadata={"dl_task": "text-classification", "dlbacktrace_context": context})
    canonical = CanonicalOutput(values=torch.tensor([0.1, 0.2, 0.3]), feature_space="token")
    am = ArtifactManager(base_path=str(tmp_path))
    am.save_run(RunManifest(run_id="dlb", task_type="text-classification"), raw, canonical)
    loaded = am.load_output("dlb", output_type="raw")
    assert "dlbacktrace_context" not in loaded.metadata and loaded.metadata["dl_task"] == "text-classification"
    assert raw.metadata["dlbacktrace_context"] is context           # the caller's object is unchanged


def test_a_manifest_with_an_object_in_the_method_config_is_written(tmp_path):
    """A Zennit canonizer in the LRP config is not JSON; the manifest records its class name and the run saves."""
    import json

    class Canonizer:
        pass

    raw = RawOutput(values=torch.tensor([[0.1, 0.2, 0.3]]), method_name="LRP", target_scalar_value=None, metadata={})
    canonical = CanonicalOutput(values=torch.tensor([0.1, 0.2, 0.3]), feature_space="token")
    am = ArtifactManager(base_path=str(tmp_path))
    am.save_run(RunManifest(run_id="lrp", task_type="image-classification",
                            method_config={"canonizers": [Canonizer()]}), raw, canonical)
    saved = json.loads(next(tmp_path.rglob("manifest.json")).read_text())
    assert "Canonizer" in saved["method_config"]["canonizers"][0]


def test_a_metric_that_json_cannot_write_still_raises(tmp_path):
    """The class-name fallback is for method configs only: a metric value must not turn into a string."""
    from decimal import Decimal
    manifest = RunManifest(run_id="m", task_type="text-classification", metrics={"auc": Decimal("0.8")})
    with pytest.raises(TypeError):
        manifest.to_json()
