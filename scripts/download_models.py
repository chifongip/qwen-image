"""Download only the minimal required models for Qwen-Image-2.1 on 8GB+ VRAM GPUs."""

import argparse
import os
from pathlib import Path
from huggingface_hub import hf_hub_download

BASE_DIR = Path(__file__).resolve().parent.parent
COMFY_DIR = BASE_DIR / "ComfyUI"

os.environ.setdefault("HF_HOME", str(BASE_DIR / ".cache" / "huggingface"))

DIT_FILES = {
    "Q4_K_M": "qwen-image-2.1-step90000-Q4_K_M.gguf",
    "Q5_K_M": "qwen-image-2.1-step90000-Q5_K_M.gguf",
    "Q6_K": "qwen-image-2.1-step90000-Q6_K.gguf",
    "Q8_0": "qwen-image-2.1-step90000-Q8_0.gguf",
}


def build_download_list(dit_quant: str) -> list[dict]:
    dit_filename = DIT_FILES[dit_quant]
    return [
        {
            "repo_id": "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
            "filename": dit_filename,
            "local_dir": COMFY_DIR / "models" / "diffusion_models",
            "target_name": dit_filename,
        },
        {
            "repo_id": "Comfy-Org/Qwen-Image-2.1",
            "filename": "text_encoders/qwen3vl_8b_w4a8.safetensors",
            "local_dir": COMFY_DIR / "models" / "text_encoders",
            "target_name": "qwen3vl_8b_w4a8.safetensors",
        },
        {
            "repo_id": "Comfy-Org/Qwen-Image-2.1",
            "filename": "vae/qwen_image_2.1_vae_bf16.safetensors",
            "local_dir": COMFY_DIR / "models" / "vae",
            "target_name": "qwen_image_2.1_vae_bf16.safetensors",
        },
        {
            "repo_id": "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1",
            "filename": "chatrlabs-omni-turbo-8step-fp32.safetensors",
            "local_dir": COMFY_DIR / "models" / "loras",
            "target_name": "chatrlabs-omni-turbo-8step-fp32.safetensors",
        },
        {
            "repo_id": "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
            "filename": "ComfyUI_workflows/woman.png",
            "local_dir": COMFY_DIR / "input",
            "target_name": "woman.png",
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download minimal required models for Qwen-Image-2.1")
    parser.add_argument(
        "--dit",
        choices=["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"],
        default="Q4_K_M",
        help="GGUF quantization level for the DiT model (default: Q4_K_M for 8GB VRAM; Q8_0 recommended for 16GB+ VRAM)",
    )
    args = parser.parse_args()

    for item in build_download_list(args.dit):
        local_dir: Path = item["local_dir"]
        local_dir.mkdir(parents=True, exist_ok=True)
        final_path = local_dir / item["target_name"]
        if final_path.exists() and final_path.stat().st_size > 0:
            print(f"[skip] Already exists: {final_path} ({final_path.stat().st_size / 1024**3:.2f} GiB)")
            continue

        print(f"[download] {item['repo_id']} :: {item['filename']} -> {final_path}")
        downloaded = Path(
            hf_hub_download(
                repo_id=item["repo_id"],
                filename=item["filename"],
                local_dir=str(local_dir),
            )
        )
        if downloaded != final_path:
            downloaded.rename(final_path)
            parent = downloaded.parent
            while parent != local_dir and parent.exists() and not any(parent.iterdir()):
                parent.rmdir()
                parent = parent.parent
        print(f"[done] {final_path} ({final_path.stat().st_size / 1024**3:.2f} GiB)")


if __name__ == "__main__":
    main()
