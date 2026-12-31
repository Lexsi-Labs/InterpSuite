#!/usr/bin/env python3
"""
InterpSuite Modality Quickstart - minimal example, no large downloads.
Shows unified API and modality registry (ideas from LRP-eXplains-Transformers).
"""
import torch
import torch.nn as nn
from interpsuite.core.modality import get_modality_for_inputs, MODALITY_REGISTRY, supported_task_types
from interpsuite import LogitTarget, Saliency, ExplanationRun

def main():
    print("=" * 60)
    print("InterpSuite Modality Quickstart")
    print("=" * 60)
    print("\nRegistered modalities:")
    for task, info in MODALITY_REGISTRY.items():
        print(f"  {task}: input_key={info.input_key}, feature_space={info.feature_space}")
    print("  Supported:", supported_task_types())

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(100, 8)
            self.fc = nn.Linear(8, 2)
        def forward(self, input_ids, attention_mask=None):
            x = self.embed(input_ids).mean(dim=1)
            return type("Out", (), {"logits": self.fc(x)})()

    model = TinyModel().eval()
    inputs = {"input_ids": torch.randint(0, 50, (1, 6)), "attention_mask": torch.ones(1, 6)}
    modality = get_modality_for_inputs(inputs)
    print(f"\nInferred modality: {modality.label if modality else None}")

    run = ExplanationRun(
        model=model, inputs=inputs, target_spec=LogitTarget(class_idx=1),
        method=Saliency(config={}), task_type="text-classification", seed=42,
    )
    result = run.execute()
    can = result["canonical"]
    print("Canonical feature_space:", can.feature_space)
    print("Token relevance:", can.values.tolist())
    print("\nDone. Run 01/02/03 for BERT, VGG, GPT-2.")

if __name__ == "__main__":
    main()
