import sys
from types import SimpleNamespace

import numpy as np
import pytest

from brna.hf_adapter import LocalLoRABackbone
from brna.model_setup import (
    MODEL_FILES,
    MODEL_ID,
    MODEL_REVISION,
    download_default_model,
)


@pytest.mark.req("R-HF-04")
def test_chat_generation_applies_available_model_chat_template():
    calls = []

    def apply_chat_template(messages, **kwargs):
        calls.append((messages, kwargs))
        return "formatted prompt"

    backbone = object.__new__(LocalLoRABackbone)
    backbone.tokenizer = SimpleNamespace(
        chat_template="available",
        apply_chat_template=apply_chat_template,
    )

    assert backbone._format_chat_prompt("Role: analyst\nTask: explain") == (
        "formatted prompt"
    )
    assert calls == [
        (
            [{"role": "user", "content": "Role: analyst\nTask: explain"}],
            {"tokenize": False, "add_generation_prompt": True},
        )
    ]


@pytest.mark.req("R-HF-04")
def test_chat_generation_preserves_plain_prompt_without_chat_template():
    backbone = object.__new__(LocalLoRABackbone)
    backbone.tokenizer = SimpleNamespace(chat_template=None)

    assert backbone._format_chat_prompt("plain prompt") == "plain prompt"


@pytest.mark.req("R-MODEL-SETUP-01")
def test_model_download_uses_pinned_revision_and_selected_local_directory(
    monkeypatch, tmp_path
):
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return kwargs["local_dir"]

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=snapshot_download),
    )
    output = tmp_path / "model"

    assert download_default_model(output) == output.resolve()
    assert calls == [
        {
            "repo_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "local_dir": str(output.resolve()),
            "allow_patterns": list(MODEL_FILES),
        }
    ]


@pytest.mark.req("R-HF-06")
def test_pretrained_adapter_detects_nested_peft_checkpoint(tmp_path):
    adapter_id = "agent_42"
    adapter_path = tmp_path / adapter_id / f"node_{adapter_id}"
    adapter_path.mkdir(parents=True)
    (adapter_path / "adapter_config.json").write_text("{}")
    (adapter_path / "adapter_model.safetensors").write_bytes(b"weights")

    backbone = object.__new__(LocalLoRABackbone)
    backbone.adapter_directory = tmp_path
    backbone._trained_adapters = set()

    assert backbone.has_trained_adapter(adapter_id)


@pytest.mark.req("R-HF-07")
def test_local_backbone_training_respects_requested_sequence_length():
    torch = pytest.importorskip("torch")
    observed_lengths = []

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def set_adapter(self, adapter_name):
            pass

        def forward(self, *, input_ids, labels, use_cache):
            observed_lengths.append(input_ids.shape[1])
            return SimpleNamespace(
                loss=(self.weight - input_ids.float().mean() / 100).square()
            )

    class FakeTokenizer:
        def __call__(self, text, *, return_tensors):
            return {"input_ids": torch.arange(31).unsqueeze(0)}

    def ensure_adapter(adapter_id, role):
        return "node_agent"

    def save_adapter(adapter_id, adapter_name):
        return None

    backbone = object.__new__(LocalLoRABackbone)
    backbone._torch = torch
    backbone.device = "cpu"
    backbone.model = FakeModel()
    backbone.tokenizer = FakeTokenizer()
    backbone._trained_adapters = set()
    backbone.ensure_adapter = ensure_adapter
    backbone._save_adapter = save_adapter

    losses = backbone.train_text(
        "agent",
        "analyst",
        "short training text",
        epochs=1,
        learning_rate=1e-3,
        sequence_length=8,
    )

    assert losses and np.isfinite(losses).all()
    assert observed_lengths == [8, 8, 8, 8, 3]


@pytest.mark.req("R-HF-02")
def test_soft_prefix_graph_backpropagates_through_gates_and_context():
    """R-HF-02: preserve gradients through graph edge gates to prefix embeddings."""
    torch = pytest.importorskip("torch")
    backbone = object.__new__(LocalLoRABackbone)
    backbone._torch = torch
    backbone.device = "cpu"
    backbone.model = SimpleNamespace(config=SimpleNamespace(hidden_size=4))
    graph = backbone.create_soft_prefix_graph(
        node_count=3,
        adjacency=np.asarray(
            [
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 0],
            ],
            dtype=float,
        ),
        latent_size=4,
        hops=2,
        seed=7,
    )
    contexts = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    contexts.requires_grad_()

    output = graph(contexts)
    output["prefix_embeddings"].square().sum().backward()

    assert output["prefix_embeddings"].shape == (3, 1, 4)
    assert contexts.grad is not None
    assert torch.isfinite(contexts.grad).all()
    assert graph.edge_gates.grad is not None
    assert torch.isfinite(graph.edge_gates.grad).all()


@pytest.mark.req("R-HF-02")
def test_soft_prefix_graph_rejects_context_size_mismatch():
    """R-HF-02: validate the batch-free context shape before graph propagation."""
    torch = pytest.importorskip("torch")
    backbone = object.__new__(LocalLoRABackbone)
    backbone._torch = torch
    backbone.device = "cpu"
    backbone.model = SimpleNamespace(config=SimpleNamespace(hidden_size=4))
    graph = backbone.create_soft_prefix_graph(
        node_count=2,
        adjacency=np.asarray([[0, 1], [1, 0]], dtype=float),
        latent_size=3,
        hops=1,
        seed=8,
    )

    with pytest.raises(ValueError, match="context_states must have shape"):
        graph(torch.zeros((2, 5)))
