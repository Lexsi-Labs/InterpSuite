import os
import torch
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from dataclasses import replace, dataclass
from interpsuite.storage.manifest import RunManifest
from interpsuite.core.output import RawOutput, CanonicalOutput


@dataclass
class SaveOptions:
    """Options for what to persist when saving a run."""

    attribution_only: bool = False
    """If True, also save a lightweight attribution.pt for downstream use."""

    save_graph_relevance: bool = False
    """If True and run is DLBacktrace, save graph_relevance.pt."""

    chunk_layer_wise: bool = False
    """
    If True, save layer_wise_neuron_relevance as individual per-layer .pt files
    under layers/ instead of embedding them inside raw_output.pt.

    This is the right option for long-sequence or many-layer runs where the full
    layer-wise dict can be hundreds of MB.  Each layer is saved as:

        <run_id>/layers/<safe_layer_name>.pt   -> Tensor

    A layers/index.json records the original layer names, shapes, and dtypes so
    the dict can be reconstructed without loading every tensor.

    When this flag is set, layer_wise_neuron_relevance is stripped from the
    RawOutput before saving raw_output.pt, keeping that file small.  Use
    load_layer_wise_chunked() to read individual layers back on demand.
    """


class ArtifactManager:
    """
    Manages the persistence of explanation runs and their associated data.

    Key principles:
    - Save dataclass objects directly (RawOutput, CanonicalOutput)
    - Treat RunManifest as immutable (use dataclasses.replace)
    - Persist resource_usage for reproducibility
    - Enable round-trip loading with type guarantees
    - Support chunked layer-wise storage for large relevance maps
    - Support resumable runs via run_exists()
    """

    def __init__(self, base_path: str = "./interpsuite_artifacts"):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ helpers

    def _get_run_path(self, run_id: str) -> Path:
        run_path = self.base_path / run_id
        run_path.mkdir(parents=True, exist_ok=True)
        return run_path

    @staticmethod
    def _safe_layer_name(layer_name: str) -> str:
        """
        Convert a layer name to a safe filename with no ambiguity.

        Replaces path separators and dots so that:
          - 'model.layers.0.mlp.gate_proj'  -> 'model_layers_0_mlp_gate_proj'
          - 'model/layers/0'                -> 'model__layers__0'

        Dots are replaced with underscores because they appear in every PyTorch
        layer name and would otherwise make filenames hard to read.  The double
        underscore is reserved for forward-slash replacement so the two
        substitutions are distinguishable.
        """
        # Replace path separators first (double underscore = was a slash)
        safe = layer_name.replace("/", "__").replace("\\", "__")
        # Replace dots with single underscore
        safe = safe.replace(".", "_")
        return safe

    # ------------------------------------------------------------------ resumable runs

    def run_exists(self, run_id: str) -> bool:
        """
        Check whether a run has already been saved.

        Useful for skipping already-computed examples in a loop::

            for example_id, inputs in dataset:
                if storage.run_exists(example_id):
                    continue
                result = run.execute()
                storage.save_run(manifest, result["raw"], result["canonical"], ...)

        Returns:
            True if manifest.json exists for this run_id.
        """
        return (self.base_path / run_id / "manifest.json").exists()

    # ------------------------------------------------------------------ chunked layer-wise storage

    def save_layer_wise_chunked(
        self,
        run_id: str,
        layer_wise: Dict[str, "torch.Tensor"],
    ) -> Dict[str, Any]:
        """
        Save layer_wise_neuron_relevance as individual per-layer .pt files.

        Layout on disk::

            <base_path>/<run_id>/layers/<safe_layer_name>.pt   -- one tensor per layer
            <base_path>/<run_id>/layers/index.json             -- index of all layers

        Args:
            run_id:      Run identifier (directory is created if needed).
            layer_wise:  Dict mapping layer_name -> Tensor.

        Returns:
            Index dict (same content as index.json).
        """
        layers_dir = self.base_path / run_id / "layers"
        layers_dir.mkdir(parents=True, exist_ok=True)

        index: Dict[str, Any] = {}
        for layer_name, tensor in layer_wise.items():
            safe = self._safe_layer_name(layer_name)
            file_path = layers_dir / f"{safe}.pt"
            t = tensor.detach().cpu() if isinstance(tensor, torch.Tensor) else tensor
            torch.save(t, file_path)
            index[layer_name] = {
                "file": f"layers/{safe}.pt",
                "shape": list(t.shape) if isinstance(t, torch.Tensor) else None,
                "dtype": str(t.dtype) if isinstance(t, torch.Tensor) else None,
            }

        with open(layers_dir / "index.json", "w") as f:
            json.dump(index, f, indent=2)

        return index

    def load_layer_wise_chunked(
        self,
        run_id: str,
        layer_names: Optional[List[str]] = None,
    ) -> Dict[str, "torch.Tensor"]:
        """
        Load layer tensors saved by save_layer_wise_chunked.

        Args:
            run_id:       Run identifier.
            layer_names:  If given, load only these layers.  If None, load all.

        Returns:
            Dict mapping layer_name -> Tensor (CPU).

        Raises:
            FileNotFoundError: If layers/index.json does not exist for this run.
            KeyError: If a requested layer_name is not in the index.
        """
        index_path = self.base_path / run_id / "layers" / "index.json"
        if not index_path.exists():
            raise FileNotFoundError(
                f"No chunked layer-wise data found for run_id={run_id!r}. "
                "Save with SaveOptions(chunk_layer_wise=True)."
            )

        with open(index_path) as f:
            index = json.load(f)

        to_load = layer_names if layer_names is not None else list(index.keys())
        result: Dict[str, torch.Tensor] = {}
        for layer_name in to_load:
            if layer_name not in index:
                raise KeyError(
                    f"Layer {layer_name!r} not found in chunked index for run {run_id!r}. "
                    f"Available: {list(index.keys())[:5]}..."
                )
            file_path = self.base_path / run_id / index[layer_name]["file"]
            result[layer_name] = torch.load(file_path, weights_only=False)

        return result

    def layer_wise_index(self, run_id: str) -> Dict[str, Any]:
        """
        Return the chunked layer-wise index without loading any tensors.

        Useful for inspecting available layers and their shapes before deciding
        which ones to load.

        Returns:
            Dict mapping layer_name -> {"file": str, "shape": list, "dtype": str}.
        """
        index_path = self.base_path / run_id / "layers" / "index.json"
        if not index_path.exists():
            raise FileNotFoundError(
                f"No chunked layer-wise index found for run_id={run_id!r}."
            )
        with open(index_path) as f:
            return json.load(f)

    # ------------------------------------------------------------------ save_run

    def save_run(
        self,
        manifest: RunManifest,
        raw: RawOutput,
        canonical: CanonicalOutput,
        resource_usage: Optional[Dict[str, Any]] = None,
        save_options: Optional[SaveOptions] = None,
    ) -> RunManifest:
        """
        Saves all components of a run to the filesystem.

        When save_options.chunk_layer_wise=True, layer_wise_neuron_relevance is
        stripped from raw_output.pt and saved as individual per-layer files under
        layers/.  This keeps raw_output.pt small for long-sequence runs.

        Args:
            manifest:       RunManifest (will not be mutated).
            raw:            RawOutput dataclass.
            canonical:      CanonicalOutput dataclass.
            resource_usage: Optional resource statistics dict.
            save_options:   Controls optional artifacts and chunked layer storage.

        Returns:
            Updated manifest with artifacts recorded (new object, original unchanged).
        """
        run_path = self._get_run_path(manifest.run_id)
        artifacts = {
            **manifest.artifacts,
            "raw_output": "raw_output.pt",
            "canonical_output": "canonical_output.pt",
        }

        # Fill input_hash from the hash ExplanationRun recorded of the model inputs (raw.metadata["input_hash"]),
        # so the same input gives the same hash whichever method ran. The inputs are not available here, and the
        # scores are not a stand-in for them: a run that recorded no hash keeps an empty input_hash unless the
        # caller sets one (DataAdapter.get_input_hash).
        if not manifest.input_hash:
            recorded = raw.metadata.get("input_hash") if isinstance(raw.metadata, dict) else None
            if recorded:
                manifest = replace(manifest, input_hash=str(recorded))

        # --- Chunked layer-wise storage ---
        # When chunk_layer_wise=True, strip layer_wise_neuron_relevance from the
        # RawOutput before pickling so raw_output.pt stays small.
        chunk_lw = save_options is not None and getattr(save_options, "chunk_layer_wise", False)
        raw_to_save = raw

        if chunk_lw:
            layer_wise = (raw.metadata or {}).get("layer_wise_neuron_relevance")
            if layer_wise:
                self.save_layer_wise_chunked(manifest.run_id, layer_wise)
                artifacts["layer_wise_index"] = "layers/index.json"

                # Strip the large dict from metadata before saving raw_output.pt
                stripped_metadata = {
                    k: v for k, v in raw.metadata.items()
                    if k != "layer_wise_neuron_relevance"
                }
                stripped_metadata["layer_wise_chunked"] = True
                stripped_metadata["layer_wise_index"] = "layers/index.json"
                raw_to_save = RawOutput(
                    values=raw.values,
                    method_name=raw.method_name,
                    target_scalar_value=raw.target_scalar_value,
                    metadata=stripped_metadata,
                )

        # A DLBacktrace run keeps a live handle on the traced model in metadata["dlbacktrace_context"] (used by
        # print_all_relevance_info and visualize_dlbacktrace). It is not data: it cannot be pickled, and it would
        # pull the model into the file. The saved output leaves it out; the caller's object keeps it.
        if isinstance(raw_to_save.metadata, dict) and "dlbacktrace_context" in raw_to_save.metadata:
            raw_to_save = RawOutput(
                values=raw_to_save.values,
                method_name=raw_to_save.method_name,
                target_scalar_value=raw_to_save.target_scalar_value,
                metadata={k: v for k, v in raw_to_save.metadata.items() if k != "dlbacktrace_context"},
            )

        torch.save(raw_to_save, run_path / "raw_output.pt")
        torch.save(canonical, run_path / "canonical_output.pt")

        # --- Optional: lightweight attribution.pt ---
        if save_options and getattr(save_options, "attribution_only", False):
            if isinstance(canonical.values, torch.Tensor):
                att_values = canonical.values.detach().cpu()
            elif isinstance(raw.values, dict) and "relevance_trace" in raw.values:
                att_values = raw.values["relevance_trace"]
            else:
                att_values = raw.values
            torch.save(
                {
                    "values": att_values,
                    "feature_space": canonical.feature_space,
                    "method_name": raw.method_name,
                    "run_id": manifest.run_id,
                },
                run_path / "attribution.pt",
            )
            artifacts["attribution"] = "attribution.pt"

        # --- Optional: DLBacktrace graph relevance ---
        if (
            save_options
            and getattr(save_options, "save_graph_relevance", False)
            and raw.method_name == "DLBacktrace"
        ):
            meta = getattr(raw, "metadata", {}) or {}
            graph_rel: Dict[str, Any] = {
                "relevance_trace": meta.get("relevance_trace"),
                "generated_ids": meta.get("generated_ids"),
                "num_generation_steps": meta.get("num_generation_steps"),
                "dl_task": meta.get("dl_task"),
            }
            if isinstance(raw.values, dict) and "relevance_trace" in raw.values:
                graph_rel["relevance_trace"] = raw.values["relevance_trace"]
            if isinstance(raw.values, dict) and "input_ids" in raw.values:
                graph_rel["input_relevance"] = raw.values["input_ids"]
            elif isinstance(raw.values, dict) and "pixel_values" in raw.values:
                graph_rel["input_relevance"] = raw.values["pixel_values"]
            torch.save(graph_rel, run_path / "graph_relevance.pt")
            artifacts["graph_relevance"] = "graph_relevance.pt"

        # --- Storage footprint (first pass, before manifest.json) ---
        def _measure_bytes(path: Path) -> int:
            return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())

        def _storage_info(total: int) -> Dict[str, Any]:
            return {
                "storage_bytes": total,
                "storage_mb": round(total / (1024 ** 2), 4),
                "storage_mb_per_example": round(total / (1024 ** 2), 4),
            }

        merged_resource_usage = {
            **(resource_usage or {}),
            **_storage_info(_measure_bytes(run_path)),
        }

        updated_manifest = replace(
            manifest,
            artifacts=artifacts,
            resource_usage=merged_resource_usage,
        )
        with open(run_path / "manifest.json", "w") as f:
            f.write(updated_manifest.to_json())

        # Re-measure after manifest.json is written so the footprint includes it.
        final_resource_usage = {
            **merged_resource_usage,
            **_storage_info(_measure_bytes(run_path)),
        }
        updated_manifest = replace(updated_manifest, resource_usage=final_resource_usage)
        with open(run_path / "manifest.json", "w") as f:
            f.write(updated_manifest.to_json())

        return updated_manifest

    # ------------------------------------------------------------------ load helpers

    def load_manifest(self, run_id: str) -> RunManifest:
        """Load manifest from disk."""
        run_path = self.base_path / run_id / "manifest.json"
        with open(run_path, "r") as f:
            return RunManifest.from_dict(json.load(f))

    def load_output(self, run_id: str, output_type: str = "canonical") -> Union[RawOutput, CanonicalOutput]:
        """
        Load output from disk.

        Args:
            run_id:       Run identifier.
            output_type:  "canonical" or "raw".

        Returns:
            RawOutput or CanonicalOutput dataclass.

        Note:
            If the run was saved with chunk_layer_wise=True, the returned RawOutput
            will not contain layer_wise_neuron_relevance.  Use load_layer_wise_chunked()
            to load individual layers on demand.
        """
        if output_type not in ("canonical", "raw"):
            raise ValueError(f"output_type must be 'canonical' or 'raw', got {output_type}")

        filename = "canonical_output.pt" if output_type == "canonical" else "raw_output.pt"
        filepath = self.base_path / run_id / filename

        if not filepath.exists():
            raise FileNotFoundError(f"Output file not found: {filepath}")

        try:
            with torch.serialization.safe_globals([RawOutput, CanonicalOutput]):
                return torch.load(filepath)
        except (AttributeError, TypeError):
            try:
                return torch.load(filepath, weights_only=False)
            except TypeError:
                return torch.load(filepath)

    def load_attribution(self, run_id: str) -> Dict[str, Any]:
        """Load the lightweight attribution artifact."""
        attr_file = self.base_path / run_id / "attribution.pt"
        if not attr_file.exists():
            raise FileNotFoundError(
                f"Attribution file not found for run_id={run_id}. "
                "Save with save_options=SaveOptions(attribution_only=True)."
            )
        return torch.load(attr_file, weights_only=False)

    def load_graph_relevance(self, run_id: str) -> Dict[str, Any]:
        """Load the DLBacktrace graph relevance artifact."""
        gr_file = self.base_path / run_id / "graph_relevance.pt"
        if not gr_file.exists():
            raise FileNotFoundError(
                f"Graph relevance file not found for run_id={run_id}. "
                "Save with save_options=SaveOptions(save_graph_relevance=True)."
            )
        return torch.load(gr_file, weights_only=False)
