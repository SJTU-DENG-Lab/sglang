# SPDX-License-Identifier: Apache-2.0
"""Model loading helpers for VAE test and benchmark drivers."""

from sglang.multimodal_gen.runtime.models.vaes.wanvae import AutoencoderKLWan


def load_wan_vae(model_path, device, dtype):
    """Small test-driver loader; production uses SGLang's VAELoader."""
    import json
    from pathlib import Path

    from safetensors.torch import load_file

    from sglang.multimodal_gen.configs.models.vaes import WanVAEConfig

    path = Path(model_path)
    if (path / "vae").is_dir():
        path = path / "vae"
    config = WanVAEConfig()
    arch = json.loads((path / "config.json").read_text())
    arch.pop("_class_name", None)
    arch.pop("_diffusers_version", None)
    config.update_model_arch(arch)
    config.post_init()
    config.load_encoder = False
    config.load_decoder = True
    config.use_parallel_decode = False
    config.use_parallel_encode = False
    vae = AutoencoderKLWan(config).eval().requires_grad_(False)
    weights = {}
    for f in sorted(path.glob("*.safetensors")):
        weights.update(load_file(str(f)))
    if not weights:
        raise FileNotFoundError(f"No VAE safetensors in {path}")
    expected = vae.state_dict()
    selected = {k: v for k, v in weights.items() if k in expected}
    vae.load_state_dict(selected, strict=True)
    return vae.to(device=device, dtype=dtype)
