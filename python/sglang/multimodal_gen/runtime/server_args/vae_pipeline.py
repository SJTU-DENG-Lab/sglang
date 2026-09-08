# SPDX-License-Identifier: Apache-2.0
"""Opt-in decoder-only PP configuration, before automatic SP allocation."""

from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType


def add_cli_args(parser, defaults):
    """Register VAE pipeline flags using ServerArgs' declared defaults."""
    parser.add_argument(
        "--enable-async-vae",
        action="store_true",
        default=defaults.enable_async_vae,
        help="Use a persistent causal VAE service in the decoder role",
    )
    parser.add_argument(
        "--vae-pipeline-parallel-size",
        type=int,
        default=defaults.vae_pipeline_parallel_size,
        help="Number of dedicated VAE pipeline stages (requires --enable-async-vae)",
    )


def configure_parallelism(args):
    enabled = getattr(args, "enable_async_vae", False)
    size = getattr(args, "vae_pipeline_parallel_size", 1)
    if size < 1:
        raise ValueError("vae_pipeline_parallel_size must be positive")
    if not enabled:
        if size != 1:
            raise ValueError("VAE PP requires --enable-async-vae")
        return
    if args.disagg_role != RoleType.DECODER:
        raise ValueError(
            "--enable-async-vae is only supported by --disagg-role decoder"
        )
    if args.num_gpus != size or args.nnodes != 1:
        raise ValueError(
            "Async VAE requires num_gpus == vae_pipeline_parallel_size on one node"
        )
    for name in (
        "tp_size",
        "sp_degree",
        "dp_size",
        "ulysses_degree",
        "ring_degree",
        "cfg_parallel_degree",
        "kv_gather_degree",
        "decoder_sp",
    ):
        if getattr(args, name, None) not in (None, 1):
            raise ValueError(f"Async VAE cannot be combined with {name} > 1")
        setattr(args, name, 1)
    if getattr(args, "enable_cfg_parallel", None):
        raise ValueError("Async VAE cannot be combined with CFG parallelism")
    args.enable_cfg_parallel = False
    args.use_fsdp_inference = False
    args.hsdp_shard_dim = 1
    args.hsdp_replicate_dim = 1


def configure_model(args):
    from sglang.multimodal_gen.runtime.platforms import current_platform

    if not current_platform.is_cuda() or args.resolved_role_device() != "cuda":
        raise ValueError("Async VAE v1 requires a CUDA decoder role")
    if args.enable_torch_compile:
        raise ValueError(
            "Async VAE v1 supports eager execution; disable torch.compile on this decoder"
        )
    if args.warmup_resolutions and len(args.warmup_resolutions) != 1:
        raise ValueError("Async VAE v1 uses one fixed warmup resolution")
    if args.disagg_max_slots_per_instance < 1:
        raise ValueError("Decoder capacity must be positive")
    if args.is_arg_explicitly_set("vae_cpu_offload") and args.vae_cpu_offload:
        raise ValueError("Async VAE stages must remain resident")
    if args.component_residency is not None and args.should_cpu_offload_component(
        "vae"
    ):
        raise ValueError("Async VAE stages must remain resident")
    if args.should_configure_layerwise_offload_for_lazy_component("vae"):
        raise ValueError("Async VAE does not support layerwise VAE offload")
    args.vae_cpu_offload = False
    cfg = args.pipeline_config.vae_config
    cfg.use_parallel_decode = False
    cfg.use_parallel_encode = False
    cfg.use_tiling = False
    cfg.use_parallel_tiling = False
    cfg.use_temporal_tiling = False
    cfg.load_encoder = False
    cfg.load_decoder = True
    args.pipeline_config.vae_tiling = False
