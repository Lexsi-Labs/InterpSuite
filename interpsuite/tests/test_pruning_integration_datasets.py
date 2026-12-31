"""The built-in calibration datasets are loaded by their full Hub repository id (owner/name).

huggingface_hub 1.0 and newer reject the legacy short aliases ("wikitext", "sst2"), which broke ImportanceScorer
with dataset="wikitext-2" under transformers 5 (found on 31 Dec 2026). CPU-only, no download.
"""
from interpsuite import pruning_integration as pi


def test_every_builtin_dataset_has_a_full_repo_id():
    for name, (hf_name, _, _) in pi._SUPPORTED_DATASETS.items():
        repo = pi._DATASET_REPOS[hf_name]
        assert repo.count("/") == 1 and all(repo.split("/")), (name, repo)


def test_the_loader_passes_the_full_repo_id(monkeypatch):
    seen = []

    def fake_load_dataset(path, *args, **kwargs):
        seen.append(path)
        return [{"text": "A short line of text for the test."}] if "wikitext" in path else [
            {"sentence": "a fine film", "label": 1}]

    import datasets
    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)

    class Tok:
        def __call__(self, text, **kw):
            import torch
            return {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]])}

    list(pi._build_batches("wikitext-2", Tok(), n_samples=1, device="cpu"))
    list(pi._build_batches("sst2", Tok(), n_samples=1, device="cpu"))
    assert seen == ["Salesforce/wikitext", "stanfordnlp/sst2"]
