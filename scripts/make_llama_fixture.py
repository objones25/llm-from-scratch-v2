"""Build tests/fixtures/llama_tiny.npz: a Hugging Face Llama model's weights, inputs and logits.

The project cannot depend on transformers (it needs tokenizers<0.24, the project pins tokenizers
1.0.0), so the reference run happens here, in a throwaway environment, and only its result is
committed. This script does not import packedlm. Run it from the repository root:

    uv run --no-project --with transformers==5.27.1 --with torch==2.16.0 --with numpy==2.5.5 \\
        python scripts/make_llama_fixture.py

Weights are drawn at a scale that gives logits with a standard deviation above 0.3, so a layout bug
such as the wrong RoPE pairing changes the logits by far more than the test tolerance. They are
rounded to float16 before the Hugging Face run and stored as float16, so both models see identical
values. The Hugging Face run is float32, eager attention, on CPU.
"""

import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

OUT_PATH = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "llama_tiny.npz"
SEED = 20261221
BATCH, TIME = 2, 64
# The tiny config from the Task 2 brief.
VOCAB, D_MODEL, N_LAYERS, N_HEADS, N_KV_HEADS, D_FF, ROPE_THETA = 512, 160, 3, 10, 2, 426, 10000.0
# torch.nn.RMSNorm(eps=None) uses the machine epsilon of the input dtype.
RMS_NORM_EPS = float(torch.finfo(torch.float32).eps)

EMBEDDING_STD = 0.04
PROJECTION_STD = 0.12
# Smaller writes into the residual stream keep its values, and so float32 rounding error, small.
OUTPUT_STD = 0.03
NORM_JITTER = 0.2


def seeded_fp16_weights(model: LlamaForCausalLM, generator: torch.Generator) -> None:
    """Overwrite every parameter with seeded values that are exactly representable in float16."""
    output_projections = {id(layer.self_attn.o_proj) for layer in model.model.layers}
    output_projections |= {id(layer.mlp.down_proj) for layer in model.model.layers}
    seen: set[int] = set()
    with torch.no_grad():
        for module in model.modules():
            for param in module.parameters(recurse=False):
                if id(param) in seen:  # the tied lm_head repeats the embedding
                    continue
                seen.add(id(param))
                if param.ndim == 1:  # RMSNorm weight
                    values = 1.0 + NORM_JITTER * torch.randn(param.shape, generator=generator)
                elif isinstance(module, torch.nn.Embedding):
                    values = EMBEDDING_STD * torch.randn(param.shape, generator=generator)
                elif id(module) in output_projections:
                    values = OUTPUT_STD * torch.randn(param.shape, generator=generator)
                else:
                    values = PROJECTION_STD * torch.randn(param.shape, generator=generator)
                param.copy_(values.half().float())


def main() -> None:
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=D_MODEL,
        intermediate_size=D_FF,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=N_HEADS,
        num_key_value_heads=N_KV_HEADS,
        hidden_act="silu",
        rms_norm_eps=RMS_NORM_EPS,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA},
        tie_word_embeddings=True,
        attention_bias=False,
        mlp_bias=False,
    )
    torch.manual_seed(SEED)
    model = LlamaForCausalLM._from_config(config, attn_implementation="eager").float().eval()
    if model.config._attn_implementation != "eager":
        raise SystemExit(f"attention is {model.config._attn_implementation}, not eager")
    seeded_fp16_weights(model, torch.Generator().manual_seed(SEED))

    ids = torch.randint(0, VOCAB, (BATCH, TIME), generator=torch.Generator().manual_seed(SEED + 1))
    with torch.no_grad():
        logits = model(input_ids=ids).logits

    weights = {name: p.detach().half().numpy() for name, p in model.named_parameters()}
    if "lm_head.weight" in weights:
        raise SystemExit("lm_head.weight is a separate parameter, so the embeddings are not tied")
    if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
        raise SystemExit("lm_head does not share the embedding storage")
    if logits.std().item() <= 0.3:
        raise SystemExit(f"logits std {logits.std().item():.3f} is too small for a 1e-5 tolerance to mean much")

    versions = {
        "transformers": version("transformers"),
        "torch": version("torch"),
        "numpy": version("numpy"),
        "python": sys.version.split()[0],
    }
    arrays = {f"weight/{name}": array for name, array in weights.items()}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_PATH,
        ids=ids.numpy(),
        logits=logits.numpy(),
        config=np.array(json.dumps(config.to_dict(), sort_keys=True, default=str)),
        versions=np.array(json.dumps(versions, sort_keys=True)),
        **arrays,
    )
    print(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes); logits std {logits.std().item():.3f}")


if __name__ == "__main__":
    main()
