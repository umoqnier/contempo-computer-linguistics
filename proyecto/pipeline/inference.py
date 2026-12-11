# uv run --frozen --no-sync python -
import argparse
from pathlib import Path

import otomi_protocol as P
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser(
    description="Normaliza ortografía otomí con el adapter LoRA."
)
parser.add_argument(
    "--source", choices=("ots", "ots+otq", "otq", "inali"), default="ots"
)
parser.add_argument(
    "--target", choices=("inali", "ots", "otq"), default="otq"
)
parser.add_argument("--sentence", default="gít'íhi pa hín datsu̱ik'i")
args = parser.parse_args()
direction = (args.source, args.target)
if direction not in P.ZERO_SHOT:
    parser.error(f"unsupported normalization direction: {args.source} -> {args.target}")

base_id = "unsloth/Qwen3.5-0.8B"
repo_id = "ElotlMX/otomi-normalizer-lora-qwen3.5-0.8b"
local_adapter = Path(__file__).resolve().parent
adapter_id = (
    str(local_adapter)
    if (local_adapter / "adapter_config.json").is_file()
    else repo_id
)
tok = AutoTokenizer.from_pretrained(base_id)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32
if device.type == "cuda":
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
base = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype).to(device)
model = PeftModel.from_pretrained(base, adapter_id).merge_and_unload().eval()

prompt = P.build_prompt("zero-shot", direction, None, args.sentence)
inputs = tok(prompt, return_tensors="pt").to(device)
with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.2,
        top_p=0.9,
        pad_token_id=tok.eos_token_id,
    )
raw = tok.decode(
    output[0, inputs["input_ids"].shape[1] :],
    skip_special_tokens=True,
).strip()
print(P.parse_model_response(raw, args.target))
