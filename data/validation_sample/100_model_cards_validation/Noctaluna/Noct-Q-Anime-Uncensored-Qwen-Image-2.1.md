---
license: other
license_name: qwen-research
license_link: https://huggingface.co/Noctaluna/Noct-Q-Anime-Uncensored-Qwen-Image-2.1/blob/main/LICENSE
base_model: Qwen/Qwen-Image-2.1
base_model_relation: merge
library_name: diffusion-single-file
pipeline_tag: text-to-image
tags:
- text-to-image
- qwen-image
- comfyui
- int8
- anime
- illustration
- uncensored
- nsfw
- not-for-all-audiences
widget:
- output:
    url: images/01.jpg
- output:
    url: images/02.jpg
- output:
    url: images/03.jpg
- output:
    url: images/04.jpg
---

# Noct Q Anime: Qwen Image 2.1 Uncensored Anime

Uncensored anime on Qwen Image 2.1: soft light, clean color, and full nudity when the scene calls for it. Built with Qwen.

**The full gallery with prompts, the int4, fp8, bf16 and fp16 files and the reviews are on Civitai: [Noct Q Anime](https://civitai.com/models/2967534).**

## What it does well

- Anime illustration, from close portraits to wide background paintings
- Adult characters dressed, in lingerie or nude, and explicit scenes
- Long, detailed prompts followed closely: two characters, poses and camera angles as written

## Files

| file | size | use |
|---|---|---|
| `NoctQA_V1_int8_convrot.safetensors` | 7.3 GB | 8 to 12 GB cards, ComfyUI 0.37 or newer, core nodes only |
| `NoctQ_Anime_V1_workflow.json` | | drag it into ComfyUI |

The model goes in `models/diffusion_models`.

## Settings

25 steps, euler, simple, cfg 3 with the negative prompt from the workflow.

- Text encoder: [`qwen3vl_8b_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/text_encoders/qwen3vl_8b_int8_convrot.safetensors) in `models/text_encoders`
- VAE: [`qwen_image_2.1_vae_bf16.safetensors`](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/vae/qwen_image_2.1_vae_bf16.safetensors) in `models/vae`

## How to prompt

Start with "An anime illustration of…" and describe the scene in full sentences. Without the word "anime" you get a photo. No trigger word.

## License

Built with Qwen. Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co., Ltd. All Rights Reserved. Noct Q Anime is a derivative work of Qwen/Qwen-Image-2.1 with modified transformer weights (see `NOTICE`), free for non-commercial use only under the Qwen Research License Agreement (`LICENSE`). All characters are adults. No real people.

中文：基于 Qwen Image 2.1 的无审查动漫模型。提示词以 "An anime illustration of…" 开头，用完整句子描述画面。推荐 25 步、CFG 3，使用附带工作流中的负面提示词。仅限非商业用途。