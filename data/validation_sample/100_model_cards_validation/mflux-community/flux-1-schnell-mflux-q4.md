---
license: apache-2.0
base_model: black-forest-labs/FLUX.1-schnell
base_model_relation: quantized
pipeline_tag: text-to-image
library_name: mflux
tags:
- mflux
- mlx
- apple-silicon
- quantized
- text-to-image
- flux1
---

# Flux.1 Schnell · MFlux Q4

This is a **Q4** **MFlux** version of [**FLUX.1-schnell**](https://huggingface.co/black-forest-labs/FLUX.1-schnell).

[**MFlux**](https://github.com/filipstrand/mflux) runs the latest state-of-the-art generative image models locally on your Mac in native MLX. MFlux is open source and free.

> [!NOTE]
> Community conversion by [MFlux-Community](https://huggingface.co/mflux-community) -- not an official release from the original model's authors. The original model's license applies unchanged, see [License](#license).

### MFlux versions of FLUX.1-schnell
|   QUANT   | GB  | Repo |
| :--: | :-: | --- |
| BF16 | 33.7 | [mflux-community/flux-1-schnell-mflux-bf16](https://huggingface.co/mflux-community/flux-1-schnell-mflux-bf16) |
| Q8 | 18.0 | [mflux-community/flux-1-schnell-mflux-q8](https://huggingface.co/mflux-community/flux-1-schnell-mflux-q8) |
| Q6 | 13.8 | [mflux-community/flux-1-schnell-mflux-q6](https://huggingface.co/mflux-community/flux-1-schnell-mflux-q6) |
| Q5 | 11.7 | [mflux-community/flux-1-schnell-mflux-q5](https://huggingface.co/mflux-community/flux-1-schnell-mflux-q5) |
| **Q4** | 9.6 | this repo |
| Q3 | 7.5 | [mflux-community/flux-1-schnell-mflux-q3](https://huggingface.co/mflux-community/flux-1-schnell-mflux-q3) |

Converted with MFlux 0.22.0 on 2026-10-11.

Standard MFlux quantization uses MLX affine quantization (4-bit) across the text encoder, transformer and VAE. The quantization level is stored in the weights, so no `--quantize` flag is needed.

## Usage

**Install MFlux**
```bash
uv tool install --upgrade mflux
```

**Generate an image using FLUX.1-schnell Q4:**
```bash
mflux-generate \
  --model mflux-community/flux-1-schnell-mflux-q4 \
  --base-model schnell \
  --prompt "A puffin standing on a cliff" \
  --width 1024 \
  --height 1024 \
  --seed 42 \
  --output image.png
```

The weights are downloaded from this repo on first use. To keep a local copy instead:
```bash
hf download mflux-community/flux-1-schnell-mflux-q4 --local-dir ./flux-1-schnell-mflux-q4
```
then pass `--model ./flux-1-schnell-mflux-q4`.

## License

This repo inherits the license of the original model: **apache-2.0**. See the [original model card](https://huggingface.co/black-forest-labs/FLUX.1-schnell) for the full terms and any usage restrictions. The weights here were modified from the original release only by conversion to MLX and quantization.

## Credits

- Original model: [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell)
- MLX implementation: [MFlux](https://github.com/filipstrand/mflux) by Filip Strand and contributors
- Conversion: [MFlux-Community](https://huggingface.co/mflux-community)