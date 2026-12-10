# Qwen-Image-2.1 Uncensored Omni 本地部署指南（ComfyUI + GGUF + uv）

本專案提供 [`chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized`](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized) 的可攜式本地部署腳本與 GGUF 適配版 ComfyUI 工作流，專為 **8 GB VRAM 顯卡（如 RTX 4060）** 與 **`uv` 環境** 最佳化，僅下載必要的 4 個模型檔案（約 11.3 GiB），同時支援 **文生圖（T2I）** 與 **圖像編輯（I2I）**。

---

## 一、硬體與環境需求

* **GPU**：NVIDIA CUDA GPU，建議 **8 GB VRAM 以上**（已於 RTX 4060 8GB 實測通過 `1024×1024` 完整載入）
* **系統記憶體**：建議 **20 GB RAM + 16 GB Swap 以上**（用於載入與 Offload `Qwen3-VL-8B` Text Encoder）
* **硬碟空間**：約 **20 GB** 可用空間（Python 環境 + ComfyUI + 4 個必要模型）
* **系統工具**：Linux / WSL2（建議存放在原生 `ext4` 磁碟，勿放 `/mnt/c`），需安裝 `git` 與 [`uv`](https://docs.astral.sh/uv/)

### WSL2 使用者重要設定（Windows 端 `.wslconfig`）
WSL2 預設只會分配宿主機 50% 的記憶體，對 32 GB RAM 主機而言（約 15 GiB）在載入 Text Encoder 時容易觸發 OOM。建議在 Windows 的 `C:\Users\<你的使用者名稱>\.wslconfig` 設定（注意：`pageReporting` 在新版 WSL2 已過時停用，無需設定）：

```ini
[wsl2]
memory=22GB
swap=16GB

[experimental]
autoMemoryReclaim=dropcache
```

修改後請於 Windows PowerShell 執行 `wsl --shutdown` 重啟 WSL2。

---

## 二、新電腦一鍵部署

1. **確認已安裝 `uv` 與 `git`**（若尚未安裝 `uv`）：
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **複製本專案並執行安裝腳本**：
   ```bash
   git clone https://github.com/chifongip/qwen-image.git
   cd qwen-image
   chmod +x setup.sh run_comfyui.sh
   ./setup.sh
   ```

   `setup.sh` 會自動完成以下步驟（所有 `.cache/` 皆放在專案資料夾內，不會塞滿系統根目錄 `/`）：
   1. Clone `ComfyUI` 與 `ComfyUI-GGUF`
   2. 建立 `.venv`（Python 3.12）並透過 `uv` 安裝 PyTorch CUDA、ComfyUI 與 GGUF 相依套件
   3. 自動替 `ComfyUI-GGUF/loader.py` 補上 `"qwen_image21"` 架構標籤支援
   4. 將 4 份 GGUF 適配版工作流安裝至 `ComfyUI/user/default/workflows/`
   5. 僅下載必要的 4 個模型檔案與 I2I 測試圖片（預設 `--dit Q4_K_M`）

   > 進階選項：`./setup.sh --dit Q5_K_M`、`./setup.sh --dit Q6_K` 或 `./setup.sh --dit Q8_0`（16GB+ VRAM 建議用 `Q8_0`，與 BF16 同屬最高保真等級，且安裝腳本會自動產生對應的 `*-GGUF-<quant>.json` 工作流）、`./setup.sh --skip-models`（跳過模型下載）。

---

## 三、啟動與驗證

### 1. 啟動 ComfyUI 網頁介面
```bash
./run_comfyui.sh
```
腳本預設帶入 `--listen 127.0.0.1 --port 8188 --fast --reserve-vram 0.5`。啟動後於瀏覽器開啟：
`http://127.0.0.1:8188`

### 2. 指令列端到端快速測試
```bash
# 單圖 8 步 Turbo 文生圖測試
.venv/bin/python scripts/test_generate.py --launch

# 雙圖動作遷移測試（圖 A 為人物、圖 B 為動作參考圖，皆位於 ComfyUI/input/）
.venv/bin/python scripts/test_generate.py --launch --mode pose --image1 woman.png --image2 pose_ref.png
```
這會暫時啟動本地 ComfyUI、執行一張 `1024×1024` 的 8 步 Turbo 文生圖並於完成後自動關閉伺服器，輸出圖片存放在 `ComfyUI/output/`。

*(RTX 4060 8GB 實測：Q4_K_M 可 `full load: True` 完整載入 VRAM，8 步採樣約 28 秒，含冷啟動載入模型共約 62 秒。)*

---

## 四、已下載的必要模型明細

| 組件 | 檔名 | 大小 | 存放路徑 |
| :--- | :--- | ---: | :--- |
| **DiT 主模型 (GGUF)** | `qwen-image-2.1-step90000-Q4_K_M.gguf`（16GB+ 可升級 `Q8_0`，7.2 GiB） | 4.2 GiB | `ComfyUI/models/diffusion_models/` |
| **Text / Vision Encoder** | `qwen3vl_8b_w4a8.safetensors` | 5.9 GiB | `ComfyUI/models/text_encoders/` |
| **VAE** | `qwen_image_2.1_vae_bf16.safetensors` | 645 MiB | `ComfyUI/models/vae/` |
| **8-step Turbo LoRA** | `chatrlabs-omni-turbo-8step-fp32.safetensors` | 641 MiB | `ComfyUI/models/loras/` |
| **I2I 參考圖範例** | `woman.png` | 1.5 MiB | `ComfyUI/input/` |

---

## 五、內建工作流與 I2I 真實度調參建議

`workflows/` 目錄同時保留官方原始範例（`*-example.json`）與已改好 `UnetLoaderGGUF` / `qwen3vl_8b_w4a8` 的即用版（`*-GGUF-Q4_K_M.json`）：

| 工作流 | 用途 | 步數 / CFG | 特點 |
| :--- | :--- | :--- | :--- |
| `Qwen-Image-2.1-Uncensored-Omni-Turbo-8step-t2i-GGUF-Q4_K_M.json` | 文生圖 (T2I) | 8 / 1.0 | 最快，適合日常文生圖 |
| `Qwen-Image-2.1-Uncensored-Omni-Turbo-8step-i2i-GGUF-Q4_K_M.json` | 圖生圖編輯 (I2I) | 8 / 1.0 | 速度快，人物身份保留佳，但部分皮膚可能偏銳 |
| `Qwen-Image-2.1-Uncensored-Omni-Turbo-8step-2img-pose-GGUF-Q4_K_M.json` | 雙圖動作遷移 (2-img Pose) | 8 / 1.0 | 圖 A 人物（`<image1>`）＋圖 B 動作（`<image2>`） |
| `Qwen-Image-2.1-Uncensored-Omni-35step-t2i-GGUF-Q4_K_M.json` | 文生圖 (T2I) | 35 / 5.0 | 無 Turbo LoRA 過銳感，支援負向提示詞 |
| `Qwen-Image-2.1-Uncensored-Omni-35step-i2i-GGUF-Q4_K_M.json` | 圖生圖編輯 (I2I) | 35 / 5.0 | 皮膚與光影過渡最自然，適合追求寫實度 |

### 雙圖動作遷移使用要點（實測驗證）
* **圖 A / 圖 B 接線**：節點 `[1]` 載入人物圖（`<image1>`），節點 `[17]` 載入動作圖（`<image2>`）；輸出畫布比例預設跟隨圖 A，若想跟隨圖 B 的構圖比例，可將 `[6] GetImageSize` 改連至 `[17]`。
* **Prompt 關鍵寫法**：必須使用明確的「改變指令」句型（如 `Change the pose of the person in <image1> to match the exact body pose, arm positions and leg posture of the person in <image2>.`），若只寫 `Show the same person...`，Turbo LoRA 容易直接鎖死保留 `<image1>` 的原姿勢。若遇坐姿改站姿等大動作切換，可再補充一兩句動作文字描述輔助效果更穩。

### 讓 I2I 更真實的實用調整技巧
1. **優先用 `35step-i2i` 消除塑膠/過銳感**：官方基準指出 8-step Turbo LoRA 在部分人像皮膚容易過度銳化並產生細碎斑點；改跑 `35step-i2i` 可明顯改善質感。
2. **調整採樣器與 CFG（僅 `35step-i2i`）**：
   * `sampler_name` 可由預設 `euler` 改為官方推薦的 **`er_sde`**（`scheduler` 維持 `simple`）。
   * `cfg` 可由 `5.0` 微調降至 **`3.5 ~ 4.5`**，減少過度渲染與對比過強感。
   * `negative_prompt` 留空會關閉 True CFG，無負向詞時至少填 `" "`；追求寫實可填入 `over-sharpened, plastic skin, airbrushed, cgi, 3d render, oversaturated`。
3. **保持 `denoise = 1.0`**：Qwen-Image-2.1 透過 `TextEncodeQwenImage21` 注入參考圖條件，而非傳統圖生圖降噪，請勿調低 `KSampler` 的 `denoise`。
4. **提高參考圖解析度**：可將 `TextEncodeQwenImage21` 的 `resolution` 調至 `1280`（並將 `ComfyMathExpression` 的目標像素面積 `1048576` 同步改為 `1638400`），保留更多五官與皮膚紋理。
5. **勿使用 Tiled VAE Decode**：官方指出 Tiled 解碼在 Qwen-Image-2.1 會產生垂直色彩條紋，應維持標準 `VAEDecode`。
6. **為何預設選 `Q4_K_M`**：根據官方對照測試，GGUF `BF16` 至 `Q4_K_M` 在指令遵循、人體結構與編輯評分皆與 BF16 相差約 1 分以內；對 8GB 顯卡而言，`Q4_K_M` 可完整放進 VRAM 兼顧速度與品質（`Q4_0` 與 `NVFP4` 則不建議使用）。

---

## 六、隱私與 Git 排除規則

為避免私人圖片、提示詞或金鑰意外進入版本控制，[`.gitignore`](.gitignore) 已排除以下內容：

* **ComfyUI 運行目錄（`ComfyUI/`）**：包含你在網頁上傳的參考圖（`ComfyUI/input/`）、生成結果（`ComfyUI/output/`）、暫存檔（`ComfyUI/temp/`）以及在網頁介面修改並儲存的個人工作流與提示詞（`ComfyUI/user/`）。
* **自訂工作流與提示詞**：`workflows/` 僅追蹤乾淨的官方範本；任何另存的自訂工作流 JSON（如 `workflows/my_edit.json`）與 `prompts/`、`*.prompt` 皆會被自動忽略。
* **圖片、影片與模型檔**：所有 `*.png`、`*.jpg`、`*.webp`、`*.mp4`、`*.safetensors`、`*.gguf`、`*.log`、`.env*` 均已排除。

> 建議日常修圖時直接在 ComfyUI 網頁介面內修改並另存工作流（會存入 `ComfyUI/user/default/workflows/`），不要直接覆寫 `workflows/*-GGUF-Q4_K_M.json` 範本檔，即可確保修改後的提示詞完全不會被 Git 追蹤。

---

## 七、專案目錄結構

```text
qwen-image/
├── setup.sh                 # 新電腦一鍵部署腳本（clone ComfyUI/GGUF、建置 uv、下載必要模型）
├── run_comfyui.sh           # ComfyUI 啟動腳本（含 --fast 與 --reserve-vram 0.5）
├── pyproject.toml           # uv 專案設定
├── scripts/
│   ├── download_models.py   # 僅下載必要 4 個模型與參考圖
│   └── test_generate.py     # CLI 端到端生圖驗證腳本
└── workflows/               # 官方範例與 GGUF-Q4_K_M 適配版工作流 JSON
```
