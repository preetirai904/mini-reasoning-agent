"""End-to-end GRPO training smoke test on CPU with a tiny random model (skipped if torch/trl are absent)."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("peft")


def test_grpo_training_runs_and_saves_merged_model(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    from tiny_model import build

    from mra.train_grpo import main

    model_dir = build(tmp_path / "tiny")
    out = tmp_path / "grpo"
    main(["--model", str(model_dir), "--dataset", "sample", "--max-samples", "8", "--max-steps", "2",
          "--batch-size", "4", "--grad-accum", "1", "--num-generations", "4", "--max-completion-length", "16",
          "--lora-r", "4", "--output-dir", str(out)])

    assert (out / "final" / "model.safetensors").exists()      # LoRA merged into a plain model
    assert (out / "reward_history.json").exists()

    from mra.llm import HFLocalLLM

    llm = HFLocalLLM(str(out / "final"))                         # the agent can load the trained model
    assert isinstance(llm.generate([{"role": "user", "content": "2+2?"}], max_tokens=4), str)
