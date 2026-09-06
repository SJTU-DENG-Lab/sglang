# SPDX-License-Identifier: Apache-2.0
"""Wan2.1 adapter. Residual branches remain inside their owning units."""

from __future__ import annotations

from copy import deepcopy

from sglang.multimodal_gen.runtime.models.vaes.pipeline.adapter import DecodeUnit
from sglang.multimodal_gen.runtime.models.vaes.wanvae import (
    AutoencoderKLWan,
    WanCausalConv3d,
    WanUpBlock,
    _run_cached_causal_conv,
    feat_cache,
    feat_idx,
    forward_context,
)
from torch import nn


class WanDecodeShard(nn.Module):
    def __init__(self, units, vae, *, first, last):
        super().__init__()
        self.names = [u.name for u in units]
        self.layers = nn.ModuleList(u.module for u in units)
        self.cached_convs = [u.cached_conv for u in units]
        self.cache_slots = sum(u.cache_slots for u in units)
        self.config = deepcopy(vae.config)
        self.latents_mean = list(vae.latents_mean)
        self.latents_std = list(vae.latents_std)
        self.is_first = first
        self.is_last = last
        self.post_quant_conv = vae.post_quant_conv if first else None
        self.reset()

    def reset(self):
        self.cache = [None] * self.cache_slots

    def prelude(self, latents):
        if not self.is_first:
            raise RuntimeError("Only the first VAE stage owns the latent prelude")
        # Same arithmetic/dtype order as scale_and_shift_latents.
        scale = self.config.scaling_factor.to(latents.device, latents.dtype)
        shift = self.config.shift_factor.to(latents.device, latents.dtype)
        return self.post_quant_conv(
            (latents / scale + shift).to(self.post_quant_conv.weight.dtype)
        )

    def run_unit(self, i, x):
        layer = self.layers[i]
        if self.cached_convs[i]:
            idx = feat_idx.get()
            x = _run_cached_causal_conv(layer, x, feat_cache.get(), idx)
            feat_idx.set(idx + 1)
            return x
        return layer(x)

    def run_frame(self, x, *, first=False, after_unit=None):
        with forward_context(
            feat_cache_arg=self.cache, feat_idx_arg=0, first_chunk_arg=first
        ):
            for i in range(len(self.layers)):
                x = self.run_unit(i, x)
                if after_unit is not None:
                    after_unit(i, x)
        return x

    def epilogue(self, x):
        return (x.float().clamp(-1, 1) / 2 + 0.5).clamp(0, 1)


class WanDecodeAdapter:
    version = 1

    def __init__(self, vae):
        if not isinstance(vae, AutoencoderKLWan):
            raise TypeError("Async VAE v1 requires the native AutoencoderKLWan")
        if (
            vae.config.is_residual
            or vae.config.z_dim != 16
            or vae.config.patch_size not in (None, 1)
        ):
            raise ValueError(
                "Async VAE v1 supports Wan2.1; Wan2.2 residual/patch VAEs need another adapter"
            )
        if not vae.use_feature_cache:
            raise ValueError("Async VAE requires causal feature caching")
        dec = vae.decoder
        if dec.use_parallel_decode and dec.world_size > 1:
            raise ValueError("VAE module PP cannot be combined with spatial sharding")
        self.vae = vae
        self.units = []

        def add(name, module, cached_conv=False):
            slots = sum(
                isinstance(m, WanCausalConv3d) and m.kernel_size[0] > 1
                for m in module.modules()
            )
            self.units.append(DecodeUnit(name, module, slots, cached_conv))

        add("conv_in", dec.conv_in, True)
        add("mid.resnets.0", dec.mid_block.resnets[0])
        for i, (attn, resnet) in enumerate(
            zip(dec.mid_block.attentions, dec.mid_block.resnets[1:])
        ):
            if attn is not None:
                add(f"mid.attentions.{i}", attn)
            add(f"mid.resnets.{i + 1}", resnet)
        for i, block in enumerate(dec.up_blocks):
            if type(block) is not WanUpBlock:
                raise ValueError(
                    "Unsupported Wan up block; refusing to split a residual branch"
                )
            for j, resnet in enumerate(block.resnets):
                add(f"up.{i}.resnets.{j}", resnet)
            for j, upsample in enumerate(block.upsamplers or ()):
                add(f"up.{i}.upsamplers.{j}", upsample)
        add("norm_out", dec.norm_out)
        add("nonlinearity", dec.nonlinearity)
        add("conv_out", dec.conv_out, True)

    def shard(self, start, end, *, first, last):
        if not 0 <= start < end <= len(self.units):
            raise ValueError("VAE shard must own a non-empty unit interval")
        return WanDecodeShard(self.units[start:end], self.vae, first=first, last=last)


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
