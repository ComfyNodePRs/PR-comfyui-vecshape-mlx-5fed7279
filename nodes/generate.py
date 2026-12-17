import platform
from contextlib import contextmanager

import numpy as np
import torch
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.utils import ProgressBar
from comfy_api.latest import Types, io
from PIL import Image
from tqdm import tqdm

from ..nodes_registry import comfy_node

_PIPELINE_CACHE = {}


def _check_apple_silicon():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("VecShape MLX only runs on Apple Silicon (macOS arm64).")


def _to_pil(image, mask) -> Image.Image:
    """First batch item as a PIL image. A mask becomes the alpha channel, which the pipeline then uses
    in place of its BiRefNet background removal."""
    array = (image[0, ..., :3].clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    if mask is None:
        return Image.fromarray(array)
    alpha = (mask[0].clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(np.dstack([array, alpha]), "RGBA")


def _get_pipeline(low_ram: bool):
    from vecshape.pipeline_mlx import VecShapePipeline

    pipeline = _PIPELINE_CACHE.get(low_ram)
    if pipeline is None:
        _PIPELINE_CACHE.clear()
        # local_files_only: the weights, DINOv2 and BiRefNet must already be in the HF cache (HF_HUB_CACHE).
        pipeline = VecShapePipeline.from_pretrained(local_files_only=True, low_ram=low_ram)
        _PIPELINE_CACHE[low_ram] = pipeline
    return pipeline


@contextmanager
def _comfy_progress(steps: int):
    """VecShape-mlx has no step callback, but its sampler loops over a module-level tqdm: swap in one that
    reports each step to ComfyUI and lets Cancel stop the run."""
    from vecshape.schedulers import velocity_prediction_sampler_mlx as sampler

    bar = ProgressBar(steps)

    class ComfyTqdm(tqdm):
        def __iter__(self):
            done = 0
            for item in super().__iter__():
                bar.update_absolute(done)
                throw_exception_if_processing_interrupted()
                done += 1
                yield item
            bar.update_absolute(done)

    original = sampler.tqdm
    sampler.tqdm = ComfyTqdm
    try:
        yield
    finally:
        sampler.tqdm = original


@comfy_node(name="VecShapeGenerate", description="VecShape MLX Generate Coarse Mesh")
class VecShapeGenerate(io.ComfyNode):
    """Image to coarse mesh with VecShape, the Stage 1 of Direct3D-V3. Connect the MESH to the Direct3D-V3 MLX node."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="VecShapeGenerate",
            category="VecShapeMLX",
            inputs=[
                io.Image.Input("image", tooltip="Use the original RGB image (not a normal map)."),
                io.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip="Foreground mask. If not connected, the background is removed with BiRefNet.",
                ),
                io.Int.Input("seed", default=2026, min=0, max=0xFFFFFFFF),
                io.Int.Input("num_latents", default=4096, min=1, max=16384),
                io.Int.Input("num_inference_steps", default=50, min=1, max=200),
                io.Float.Input("guidance_scale", default=5.0, min=0.0, max=20.0, step=0.1),
                io.Int.Input(
                    "target_faces",
                    default=0,
                    min=0,
                    max=10_000_000,
                    tooltip="Simplify to about this many faces (at least 10000). 0 keeps the full mesh.",
                ),
                io.Boolean.Input(
                    "low_ram",
                    default=False,
                    tooltip="Stream the transformer blocks from disk, one at a time. Same result, about a third of the memory.",
                ),
            ],
            outputs=[io.Mesh.Output("mesh")],
        )

    @classmethod
    def execute(cls, image, seed, num_latents, num_inference_steps, guidance_scale, target_faces, low_ram, mask=None) -> io.NodeOutput:
        _check_apple_silicon()
        pipeline = _get_pipeline(low_ram)
        with _comfy_progress(num_inference_steps):
            mesh = pipeline(
                _to_pil(image, mask),
                num_latents=num_latents,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                seed=seed,
                target_faces=target_faces or None,
            )
        vertices = torch.from_numpy(np.ascontiguousarray(mesh.vertices, dtype=np.float32)).unsqueeze(0)
        faces = torch.from_numpy(np.ascontiguousarray(mesh.faces, dtype=np.int64)).unsqueeze(0)
        return io.NodeOutput(Types.MESH(vertices=vertices, faces=faces))
