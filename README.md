# comfyui-vecshape-mlx

ComfyUI node that generates a **coarse 3D mesh from one image** with
[VecShape](https://github.com/DreamTechAI/VecShape) (the Stage 1 of Direct3D-V3), natively on Apple
Silicon via [MLX](https://github.com/ml-explore/mlx). It wraps
[dgrauet/VecShape-mlx](https://github.com/dgrauet/VecShape-mlx); no PyTorch/CUDA/flash-attn needed.

Pair it with [comfyui-direct3d-v3-mlx](https://github.com/tanis2000/comfyui-direct3d-v3-mlx), which refines the mesh.

## Requirements

- macOS on Apple Silicon. The node raises on any other platform.
- Python >= 3.11 and `pip install -r requirements.txt` (`mlx>=0.32.5`, `mlx-vlm>=0.8.4,<0.9`, and
  VecShape-mlx installed from git with `--no-deps`, because its `setup.py` lists the CUDA dependencies):

  ```bash
  pip install -r requirements.txt
  pip install --no-deps git+https://github.com/dgrauet/VecShape-mlx.git
  ```
- Models are loaded **from the local Hugging Face cache only** (no downloads at run time). Start ComfyUI with
  `HF_HUB_CACHE` pointing at a cache that holds:
  - `dgrauet/vecshape-mlx` (9.9 GB)
  - `facebook/dinov2-large`
  - `ZhengPeng7/BiRefNet` (`model.safetensors`, only used when no mask is connected)

  ```bash
  export HF_HUB_CACHE=/path/to/hub
  hf download dgrauet/vecshape-mlx facebook/dinov2-large
  hf download ZhengPeng7/BiRefNet model.safetensors config.json
  ```

  Set `VECSHAPE_MLX_WEIGHTS_DIR` to use a local copy of the weights instead.

## Node

**VecShapeGenerate** (`VecShapeMLX`): `image` (+ optional `mask`) -> `MESH`.
`seed`, `num_latents` (4096), `num_inference_steps` (50), `guidance_scale` (5.0), `target_faces` (0 = no
simplification), `low_ram`.

- Use the original RGB image here, not a normal map.
- `low_ram` streams the DiT blocks from disk: same result, about a third of the memory while sampling.
- A seed does not reproduce the PyTorch reference's mesh (MLX draws different noise).
- The pipeline is cached between runs (one at a time).

## Example

[`examples/vecshape_mlx_image_to_mesh.json`](examples/vecshape_mlx_image_to_mesh.json): `LoadImage` -> `VecShapeGenerate` -> `SaveGLB`.
For the full image-to-detailed-mesh chain see the example in comfyui-direct3d-v3-mlx.

## License

MIT for this pack. VecShape-mlx is MIT with a FlashVDM notice; see its repository.
