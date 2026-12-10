"""Submit Turbo 8-step T2I or two-image pose-transfer prompts to a ComfyUI server."""

import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DIFFUSION_MODELS_DIR = BASE_DIR / "ComfyUI" / "models" / "diffusion_models"
PREFERRED_GGUF_MODELS = (
    "qwen-image-2.1-step90000-Q8_0.gguf",
    "qwen-image-2.1-step90000-Q6_K.gguf",
    "qwen-image-2.1-step90000-Q5_K_M.gguf",
    "qwen-image-2.1-step90000-Q4_K_M.gguf",
)


def detect_default_unet() -> str:
    """Return the highest-precision installed GGUF DiT model, or Q4_K_M as fallback."""
    for name in PREFERRED_GGUF_MODELS:
        if (DIFFUSION_MODELS_DIR / name).is_file():
            return name
    return PREFERRED_GGUF_MODELS[-1]

DEFAULT_T2I_PROMPT = (
    "A blue ceramic mug on a warm oak wooden table beside a sunlit window, "
    "soft morning light, realistic product photography, shallow depth of field."
)
DEFAULT_POSE_PROMPT = (
    "Change the pose of the person in <image1> to match the exact body pose, "
    "arm positions and leg posture of the person in <image2>. Keep the person's "
    "exact face, hair, clothing and appearance from <image1>, soft natural daylight, "
    "authentic skin texture, realistic candid photograph."
)


def _base_model_chain(
    unet_name: str,
    width: int | list,
    height: int | list,
) -> dict:
    return {
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": "qwen3vl_8b_w4a8.safetensors",
                "type": "qwen_image",
                "device": "default",
            },
        },
        "4": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": "qwen_image_2.1_vae_bf16.safetensors",
            },
        },
        "10": {
            "class_type": "UnetLoaderGGUF",
            "inputs": {
                "unet_name": unet_name,
            },
        },
        "11": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["10", 0],
                "lora_name": "chatrlabs-omni-turbo-8step-fp32.safetensors",
                "strength_model": 1.0,
            },
        },
        "12": {
            "class_type": "QwenImage21Cache",
            "inputs": {
                "model": ["11", 0],
                "device": "auto",
                "dtype": "default",
            },
        },
        "13": {
            "class_type": "ModelSamplingFlux",
            "inputs": {
                "model": ["12", 0],
                "max_shift": 0.6935483870967742,
                "base_shift": 0.5,
                "width": width,
                "height": height,
            },
        },
    }


def _sampler_tail(
    seed: int,
    steps: int,
    cfg: float,
    prefix: str,
) -> dict:
    return {
        "14": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["13", 0],
                "positive": ["5", 0],
                "negative": ["5", 1],
                "latent_image": ["9", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "15": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["14", 0],
                "vae": ["4", 0],
            },
        },
        "16": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["15", 0],
                "filename_prefix": prefix,
            },
        },
    }


def build_turbo_t2i_prompt(
    prompt_text: str,
    width: int = 1024,
    height: int = 1024,
    seed: int = 20261121,
    steps: int = 8,
    cfg: float = 1.0,
    unet_name: str = "qwen-image-2.1-step90000-Q4_K_M.gguf",
    prefix: str = "qwen_21_turbo_test",
) -> dict:
    graph = _base_model_chain(unet_name=unet_name, width=width, height=height)
    graph.update({
        "5": {
            "class_type": "TextEncodeQwenImage21",
            "inputs": {
                "clip": ["3", 0],
                "prompt": prompt_text,
                "negative_prompt": "",
                "resolution": 1024,
            },
        },
        "9": {
            "class_type": "EmptyLatentImage",
            "inputs": {
                "width": width,
                "height": height,
                "batch_size": 1,
            },
        },
    })
    graph.update(_sampler_tail(seed=seed, steps=steps, cfg=cfg, prefix=prefix))
    return graph


def build_turbo_pose_prompt(
    prompt_text: str,
    image1: str,
    image2: str,
    seed: int = 12345,
    steps: int = 8,
    cfg: float = 1.0,
    resolution: int = 1024,
    unet_name: str = "qwen-image-2.1-step90000-Q4_K_M.gguf",
    prefix: str = "qwen21_2img_pose",
) -> dict:
    graph = _base_model_chain(unet_name=unet_name, width=["7", 1], height=["8", 1])
    graph.update({
        "1": {
            "class_type": "LoadImage",
            "inputs": {"image": image1},
        },
        "2": {
            "class_type": "JoinImageWithAlpha",
            "inputs": {"image": ["1", 0], "alpha": ["1", 1]},
        },
        "17": {
            "class_type": "LoadImage",
            "inputs": {"image": image2},
        },
        "18": {
            "class_type": "JoinImageWithAlpha",
            "inputs": {"image": ["17", 0], "alpha": ["17", 1]},
        },
        "5": {
            "class_type": "TextEncodeQwenImage21",
            "inputs": {
                "clip": ["3", 0],
                "vae": ["4", 0],
                "images.image_1": ["2", 0],
                "images.image_2": ["18", 0],
                "prompt": prompt_text,
                "negative_prompt": "",
                "resolution": resolution,
            },
        },
        "6": {
            "class_type": "GetImageSize",
            "inputs": {"image": ["1", 0]},
        },
        "7": {
            "class_type": "ComfyMathExpression",
            "inputs": {
                "expression": "max(256, 32 * round(sqrt(1048576 * min(4, max(0.25, a / b))) / 32))",
                "values.a": ["6", 0],
                "values.b": ["6", 1],
            },
        },
        "8": {
            "class_type": "ComfyMathExpression",
            "inputs": {
                "expression": "max(256, 32 * round(sqrt(1048576 / min(4, max(0.25, a / b))) / 32))",
                "values.a": ["6", 0],
                "values.b": ["6", 1],
            },
        },
        "9": {
            "class_type": "EmptyLatentImage",
            "inputs": {
                "width": ["7", 1],
                "height": ["8", 1],
                "batch_size": 1,
            },
        },
    })
    graph.update(_sampler_tail(seed=seed, steps=steps, cfg=cfg, prefix=prefix))
    return graph


def wait_for_server(base_url: str, timeout: int = 120) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/system_stats", timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise TimeoutError(f"ComfyUI server at {base_url} did not become ready within {timeout}s")


def submit_and_wait(base_url: str, graph: dict) -> list[Path]:
    client_id = str(uuid.uuid4())
    payload = json.dumps({"prompt": graph, "client_id": client_id}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/prompt",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            res = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ComfyUI rejected prompt ({e.code}): {body}") from e

    prompt_id = res["prompt_id"]
    print(f"Queued prompt_id={prompt_id}")

    while True:
        with urllib.request.urlopen(f"{base_url}/history/{prompt_id}", timeout=10) as resp:
            history = json.loads(resp.read().decode("utf-8"))
        if prompt_id in history:
            entry = history[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"Execution failed: {json.dumps(status, indent=2)}")
            outputs = entry.get("outputs", {})
            elapsed = time.time() - t0
            print(f"Completed in {elapsed:.1f}s")
            paths: list[Path] = []
            for _node_id, node_out in outputs.items():
                for img in node_out.get("images", []):
                    out_path = BASE_DIR / "ComfyUI" / "output" / img.get("subfolder", "") / img["filename"]
                    print(f"Generated image: {out_path}")
                    paths.append(out_path)
            return paths
        time.sleep(2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ComfyUI Turbo 8-step T2I or 2-image pose test")
    parser.add_argument("--url", default="http://127.0.0.1:8188")
    parser.add_argument("--mode", choices=["t2i", "pose"], default="t2i")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--image1", default="woman.png", help="Character reference image in ComfyUI/input/")
    parser.add_argument("--image2", default="woman.png", help="Pose reference image in ComfyUI/input/")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--cfg", type=float, default=1.0)
    parser.add_argument(
        "--unet",
        default=None,
        help="GGUF DiT model filename in ComfyUI/models/diffusion_models/ (default: auto-select highest installed)",
    )
    parser.add_argument("--prefix", default=None)
    parser.add_argument(
        "--launch",
        action="store_true",
        help="Launch ComfyUI temporarily for this test and stop it afterwards",
    )
    args = parser.parse_args()

    proc = None
    log_handle = None
    if args.launch:
        log_path = BASE_DIR / "logs" / "comfyui_test.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(
            [str(BASE_DIR / "run_comfyui.sh")],
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )

    unet_name = args.unet or detect_default_unet()
    print(f"Using DiT model: {unet_name}")

    try:
        wait_for_server(args.url)
        if args.mode == "pose":
            graph = build_turbo_pose_prompt(
                prompt_text=args.prompt or DEFAULT_POSE_PROMPT,
                image1=args.image1,
                image2=args.image2,
                seed=args.seed,
                steps=args.steps,
                cfg=args.cfg,
                unet_name=unet_name,
                prefix=args.prefix or "qwen21_2img_pose",
            )
        else:
            graph = build_turbo_t2i_prompt(
                prompt_text=args.prompt or DEFAULT_T2I_PROMPT,
                width=args.width,
                height=args.height,
                seed=args.seed,
                steps=args.steps,
                cfg=args.cfg,
                unet_name=unet_name,
                prefix=args.prefix or "qwen_21_turbo_test",
            )
        submit_and_wait(args.url, graph)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log_handle is not None:
            log_handle.close()


if __name__ == "__main__":
    main()
