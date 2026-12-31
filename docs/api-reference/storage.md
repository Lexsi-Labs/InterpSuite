# Storage API

Persist, load, and resume runs with reproducible provenance and chunked layer storage.

---

## ArtifactManager

Manages persistence of explanation runs and their associated data.

::: interpsuite.storage.artifact_manager.ArtifactManager
    options:
      show_root_heading: false
      members:
        - save_run
        - load_output
        - load_manifest
        - run_exists
        - save_layer_wise_chunked
        - load_layer_wise_chunked
        - layer_wise_index
        - load_attribution
        - load_graph_relevance

---

## SaveOptions

Controls which optional artifacts are written and whether layer data is chunked.

::: interpsuite.storage.artifact_manager.SaveOptions
    options:
      show_root_heading: false

---

## RunManifest

The metadata manifest: everything needed to audit and reproduce a run. Library versions and the input hash are auto-populated.

::: interpsuite.storage.manifest.RunManifest
    options:
      show_root_heading: false
      members:
        - to_json
        - from_dict
