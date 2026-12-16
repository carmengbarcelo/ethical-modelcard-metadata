---
license: apache-2.0
base_model:
- Phr00t/Qwen-Image-Edit-Rapid-AIO
- Qwen/Qwen-Image-Edit-2509
- lightx2v/Qwen-Image-Lightning
pipeline_tag: text-to-image
library_name: comfyUI
tags:
- qwen
- qwen-edit
- t2i
- i2i
---
Only quants of https://huggingface.co/Phr00t/Qwen-Image-Edit-Rapid-AIO

No AIO, just NSFW and Lightning loras included, packaging VAE and text_encoder into GGUF is not possible ATM, needs the text encoder and the VAE.

READ CAREFULLY!!!

I personally recommend:
Qwen2.5-VL-7B-Instruct-abliterated but the default text_encoder does also fine.
I have cloned the abliberated files into my repo and fixed the mmproj ready to use.

HERE: https://huggingface.co/Phil2Sat/Qwen-Image-Edit-Rapid-AIO-GGUF/tree/main/Qwen2.5-VL-7B-Instruct-abliterated

!!! PLACE THE mmproj FILE NEXT TO THE Qwen2.5-VL-7B-Instruct-abliterated.xxx.gguf !!!
"mat1 and mat2 shapes cannot be multiplied..." is the error you get if you don't

VAE https://huggingface.co/calcuis/pig-vae/blob/main/pig_qwen_image_vae_fp32-f16.gguf 

Replace comfy_extras/nodes_qwen.py with https://huggingface.co/Phr00t/Qwen-Image-Edit-Rapid-AIO/blob/main/fixed-textencode-node/nodes_qwen.py


workflow text2image 4-step Q2_K:
![ComfyUI_00574_](https://cdn-uploads.huggingface.co/production/uploads/650eac15f26dbb8827b1d443/0ciWa9SH5VRfdk8PdZCWr.png)
workflow edit of this image 4-step Q2_K:
![ComfyUI_00601_](https://cdn-uploads.huggingface.co/production/uploads/650eac15f26dbb8827b1d443/o0-AjNdwAJmTzX8r-ncVs.png)

workflow edit of this image 4-step Q5_K_M:
![ComfyUI_00602_](https://cdn-uploads.huggingface.co/production/uploads/650eac15f26dbb8827b1d443/skXvWdUiWFJ9m8L3WSs-C.png)