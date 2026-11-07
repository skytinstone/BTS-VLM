"""Model loading and prompt construction (LLaVA-1.5 via Hugging Face transformers)."""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

DEFAULT_MODEL_ID = "llava-hf/llava-1.5-7b-hf"


def load_model(model_id: str = DEFAULT_MODEL_ID, load_in_4bit: bool = False,
               dtype: torch.dtype = torch.bfloat16, attn_implementation: str = "sdpa"):
    """Load a LLaVA model + processor.

    Default: full bf16 (Colab A100). 7B ~ 15GB, 13B ~ 27GB of GPU memory.
    Set load_in_4bit=True (and dtype=torch.float16) for T4/L4.
    """
    import transformers
    from transformers import AutoProcessor, LlavaForConditionalGeneration

    # transformers >= 4.56 renamed `torch_dtype` to `dtype`
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dtype_key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    kwargs = {dtype_key: dtype, "device_map": "auto", "attn_implementation": attn_implementation}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    model = LlavaForConditionalGeneration.from_pretrained(model_id, **kwargs)
    processor = AutoProcessor.from_pretrained(model_id)
    model.eval()
    return model, processor


def make_prompt(question: str, with_image: bool = True, answer: str | None = None) -> str:
    """LLaVA-1.5 chat format. The blind prompt simply drops the <image> token."""
    image_part = "<image>\n" if with_image else ""
    prompt = f"USER: {image_part}{question} ASSISTANT:"
    if answer is not None:
        prompt += f" {answer}"
    return prompt


def build_inputs(model, processor, image, question: str, with_image: bool = True):
    """Return model inputs for the visual (with image) or blind (text-only) condition."""
    prompt = make_prompt(question, with_image=with_image)
    if with_image and isinstance(image, (str, Path)):  # lazily load cached images
        image = Image.open(image).convert("RGB")
    if with_image:
        inputs = processor(images=image, text=prompt, return_tensors="pt")
    else:
        inputs = processor.tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
    return inputs
