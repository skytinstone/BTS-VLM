"""Model loading and prompt construction for LLaVA-family VLMs (LLaVA-1.5, LLaVA-NeXT) via transformers."""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

DEFAULT_MODEL_ID = "llava-hf/llava-1.5-7b-hf"


def load_model(model_id: str = DEFAULT_MODEL_ID, load_in_4bit: bool = False,
               dtype: torch.dtype = torch.bfloat16, attn_implementation: str = "sdpa"):
    """Load a VLM + processor (bf16 by default; 7B ~ 15GB, 13B ~ 27GB).

    Set load_in_4bit=True (and dtype=torch.float16) for small GPUs.
    """
    import transformers
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError:  # older transformers
        from transformers import AutoModelForVision2Seq as AutoVLM

    # transformers >= 4.56 renamed `torch_dtype` to `dtype`
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dtype_key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    kwargs = {dtype_key: dtype, "device_map": "auto", "attn_implementation": attn_implementation}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoVLM.from_pretrained(model_id, **kwargs)
    processor = AutoProcessor.from_pretrained(model_id)
    tok = processor.tokenizer
    tok.padding_side = "left"                      # batched decoding appends on the right
    if tok.pad_token is None:
        tok.pad_token = tok.unk_token or tok.eos_token
    model.eval()
    return model, processor


def make_prompt(question: str, with_image: bool = True, answer: str | None = None, processor=None) -> str:
    """Model-specific chat prompt (processor chat template); the blind prompt drops the image.

    Falls back to the LLaVA-1.5 format when no chat template is available.
    """
    template = getattr(processor, "chat_template", None) if processor is not None else None
    if template:
        content = ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": question}]
        prompt = processor.apply_chat_template([{"role": "user", "content": content}],
                                               add_generation_prompt=True)
    else:
        image_part = "<image>\n" if with_image else ""
        prompt = f"USER: {image_part}{question} ASSISTANT:"
    if answer is not None:
        prompt += f" {answer}"
    return prompt


def _load_image(image):
    if isinstance(image, (str, Path)):  # lazily load cached images
        return Image.open(image).convert("RGB")
    return image.convert("RGB") if hasattr(image, "convert") else image


def build_batch_inputs(model, processor, images, questions, with_image: bool = True):
    """Left-padded batch inputs for the visual (with image) or blind (text-only) condition."""
    prompts = [make_prompt(q, with_image=with_image, processor=processor) for q in questions]
    if with_image:
        inputs = processor(images=[_load_image(im) for im in images], text=prompts,
                           return_tensors="pt", padding=True)
    else:
        inputs = processor.tokenizer(prompts, return_tensors="pt", padding=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
    return inputs


def build_inputs(model, processor, image, question: str, with_image: bool = True):
    """Single-example inputs (used by PAPO teacher forcing)."""
    return build_batch_inputs(model, processor, [image], [question], with_image=with_image)
