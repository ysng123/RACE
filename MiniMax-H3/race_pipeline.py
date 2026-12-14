"""Install RACE on one MiniMax-H3 ModularPipeline without global class patches."""

from types import MethodType

import torch
from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel
from diffusers.modular_pipelines.minimax_h3.denoise import (
    MiniMaxH3DenoiseLoopWrapper, MiniMaxH3DenoiseStep, MiniMaxH3Ref2VADenoiseStep,
)
from diffusers.modular_pipelines.modular_pipeline_utils import InputParam

from race_forward import H3RACE, race_forward


class RACEDenoiseLoop(MiniMaxH3DenoiseLoopWrapper):
    def __init__(self, original, cache, transformer_name):
        super().__init__()
        self.sub_blocks = original.sub_blocks
        self.cache = cache
        self.transformer_name = transformer_name

    @property
    def loop_inputs(self):
        return super().loop_inputs + [
            InputParam(name=name, type_hint=int, required=True)
            for name in ("num_latent_frames", "latent_height", "latent_width")
        ]

    @torch.no_grad()
    def __call__(self, components, state):
        block_state = self.get_block_state(state)
        try:
            self.cache.begin(components, block_state, getattr(components, self.transformer_name))
            with self.progress_bar(total=self.cache.num_steps) as progress:
                for i, t in enumerate(block_state.timesteps):
                    components, block_state = self.loop_step(components, block_state, i=i, t=t)
                    self.cache.verify_step(i)
                    # Preserve the native scheduler's x/x0 blend and FP32 rounding.
                    # Apply each interval displacement once, after BOTH schedulers.
                    self.cache.apply_correction(block_state)
                    progress.update()
            self.set_block_state(state, block_state)
            return components, state
        finally:
            self.cache.end()


def _loops(block):
    for name, child in block.sub_blocks.items():
        if isinstance(child, (MiniMaxH3DenoiseStep, MiniMaxH3Ref2VADenoiseStep)):
            yield block, name, child
        else:
            yield from _loops(child)


def _forward_slot(model):
    return "_old_forward" if hasattr(model, "_hf_hook") else "forward"


def enable_race(pipeline, *, threshold=0.3):
    """Enable a single selected t2va/fl2va/ref2va workflow; return its runtime.

    Call after loading components. Repeated calls update the threshold. Each
    generation starts fresh, including after an interrupted generation.
    """
    cache = H3RACE(threshold)
    if hasattr(pipeline, "_race_installation"):
        disable_race(pipeline)
    # In the pinned Diffusers revision, pipeline.blocks is a deep COPY. Only
    # _blocks is executed by pipeline.__call__; retain its parent for restoration.
    blocks = getattr(pipeline, "_blocks", None)
    if blocks is None:
        raise TypeError("Expected a MiniMax-H3 ModularPipeline with an executable block graph")
    matches = list(_loops(blocks))
    if len(matches) != 1:
        raise ValueError("Select exactly one H3 workflow with workflow='t2va', 'fl2va' or 'ref2va'")
    parent, name, original = matches[0]
    transformer_name = original.sub_blocks["denoiser"].transformer_name
    transformer = getattr(pipeline, transformer_name, None)
    if not isinstance(transformer, MiniMaxH3Transformer3DModel):
        raise TypeError("Load the selected MiniMaxH3Transformer3DModel before enable_race")
    if hasattr(transformer, "_race"):
        raise ValueError("This transformer already belongs to another RACE pipeline; disable it there first")
    if not all(isinstance(getattr(pipeline, key, None), MiniMaxH3Scheduler)
               for key in ("scheduler", "audio_scheduler")):
        raise TypeError("Both scheduler components must be MiniMaxH3Scheduler")
    if transformer.training or getattr(transformer, "_hf_peft_config_loaded", False):
        raise ValueError("Use model.eval() with the base H3 checkpoint, without LoRA")
    if getattr(transformer, "is_quantized", False):
        raise ValueError("Quantized H3 checkpoints are not supported by this adapter")
    for module in transformer.modules():
        registry = getattr(module, "_diffusers_hook", None)
        if registry is not None and registry.hooks:
            raise ValueError("Disable group offload, compilation and other cache hooks before enable_race")
    transformer._race_native_forward = getattr(transformer, _forward_slot(transformer))
    transformer._race = cache
    setattr(transformer, _forward_slot(transformer), MethodType(race_forward, transformer))
    parent.sub_blocks[name] = RACEDenoiseLoop(original, cache, transformer_name)
    pipeline._race_installation = (parent, name, original, transformer, cache)
    return cache


def disable_race(pipeline):
    """Restore the original model forward and denoising loop on this instance."""
    installation = getattr(pipeline, "_race_installation", None)
    if installation is None:
        return
    parent, name, original, transformer, cache = installation
    if cache.active:
        raise RuntimeError("Cannot disable RACE during a generation")
    parent.sub_blocks[name] = original
    setattr(transformer, _forward_slot(transformer), transformer._race_native_forward)
    del transformer._race_native_forward
    del transformer._race
    del pipeline._race_installation
