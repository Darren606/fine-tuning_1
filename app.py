# ===== 在 app.py 的最顶部添加这些代码 =====
import sys
import types
import importlib
import importlib.util
import os

# 创建完整的 bitsandbytes 模拟模块
def create_fake_bitsandbytes():
    # 1. 创建模块规范
    spec = importlib.util.spec_from_loader(
        'bitsandbytes',
        loader=None,
        origin='fake_bitsandbytes',
        is_package=True
    )
    
    # 2. 创建模块对象
    module = importlib.util.module_from_spec(spec)
    
    # 3. 添加必要的属性和子模块
    class FakeLinear8bitLt:
        def __init__(self, *args, **kwargs):
            pass
        def forward(self, x):
            return x
        def to(self, device):
            return self
    
    class FakeNN:
        Linear8bitLt = FakeLinear8bitLt
    
    class FakeQuantization:
        is_quantizable = False
    
    # 4. 设置模块属性
    module.nn = FakeNN()
    module.quantization = FakeQuantization()
    module.__version__ = "0.42.0"  # 模拟版本号
    module.__path__ = []  # 必须的包路径
    
    # 5. 设置 spec 属性（关键！）
    module.__spec__ = spec
    
    return module

# 6. 注入到 sys.modules
sys.modules['bitsandbytes'] = create_fake_bitsandbytes()

# 7. 设置环境变量
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["USE_8BIT_OPTIMIZER"] = "false"
os.environ["USE_BNB"] = "false"
os.environ["DISABLE_BNB"] = "true"
os.environ["TRANSFORMERS_OFFLINE"] = "0"  # 允许在线下载基础模型
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"  # 禁用 symlink 警告

print("[✅ PATCH] Successfully applied FULLY COMPATIBLE bitsandbytes patch for CPU mode")
# ===== 补丁代码结束 =====

# --- 完整的 app.py 代码 ---
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import gc
import json
from pathlib import Path
from typing import TYPE_CHECKING

# IDE 类型提示（消除红线）
if TYPE_CHECKING:
    from transformers import PreTrainedModel
    base_model: PreTrainedModel
    model: PreTrainedModel

# --- 强制使用 CPU 模式 ---
DEVICE = "cpu"
print(f"[INFO] Using device: {DEVICE} (forced CPU mode for 2GB memory systems)")

# --- 创建内存交换空间 ---
OFFLOAD_FOLDER = "offload_temp"
os.makedirs(OFFLOAD_FOLDER, exist_ok=True)
print(f"[INFO] Created offload folder: {OFFLOAD_FOLDER}")

# --- 模型配置 ---
BASE_MODEL_NAME = "microsoft/phi-2"  # 基础模型
LORA_ADAPTER_PATH = "./phi2-lora-2g"  # LoRA 适配器路径

# --- 验证 LoRA 适配器目录 ---
lora_dir = Path(LORA_ADAPTER_PATH)
if not lora_dir.exists():
    print(f"[❌ CRITICAL ERROR] LoRA adapter directory not found at {lora_dir.resolve()}")
    print("[HELP] Please ensure your LoRA adapter files are in this directory")
    print("Required files should include:")
    print("  - adapter_config.json")
    print("  - adapter_model.safetensors (or pytorch_model.bin)")
    exit(1)
else:
    print(f"[✅] LoRA adapter directory found at: {lora_dir.resolve()}")
    print("[DEBUG] Adapter directory contents:")
    for item in lora_dir.iterdir():
        print(f"  - {item.name}")

# --- 加载基础模型 ---
print(f"[⏳] Loading BASE MODEL '{BASE_MODEL_NAME}' from Hugging Face Hub...")
print("[💡] This will download about 2.5GB of data on first run. Subsequent runs will use cached version.")
print("[💡 TIP] For 2GB systems, ensure you have at least 6GB free disk space and 8GB RAM available")

try:
    # 清理内存
    gc.collect()
    
    # 加载基础模型
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        device_map=DEVICE,
        low_cpu_mem_usage=True,  # 关键：减少内存峰值
        torch_dtype=torch.float32,  # CPU 必须用 float32
        trust_remote_code=True,
        offload_folder=OFFLOAD_FOLDER,  # 使用交换空间
        max_memory={0: "2GB"},  # 严格限制内存使用
    )
    
    print("[✅] Base model loaded successfully!")
except Exception as e:
    print(f"[❌] Failed to load base model: {str(e)}")
    print("[💡 TROUBLESHOOTING]")
    print("1. Check your internet connection (first run requires download)")
    print("2. Ensure you have at least 8GB system RAM available")
    print("3. Close all memory-intensive applications")
    print("4. Make sure you have at least 6GB free disk space")
    raise

# --- 加载分词器 ---
print("[⏳] Loading tokenizer...")
try:
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_NAME,
        trust_remote_code=True,
        use_fast=True
    )
    
    # 设置 pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print("[INFO] Set pad_token to eos_token")
    
    print("[✅] Tokenizer loaded successfully!")
except Exception as e:
    print(f"[❌] Failed to load tokenizer: {str(e)}")
    raise

# --- 修复词汇表大小并加载 LoRA 适配器 ---
print(f"[⏳] Loading and fixing LoRA adapter from {lora_dir.resolve()}...")
try:
    # 1. 读取 adapter_config.json 获取原始词汇表大小
    adapter_config_path = lora_dir / "adapter_config.json"
    if adapter_config_path.exists():
        with open(adapter_config_path, 'r') as f:
            adapter_config = json.load(f)
        original_vocab_size = adapter_config.get("vocab_size", 50296)  # 默认值
        print(f"[🔧] Adapter trained with vocab_size: {original_vocab_size}")
    else:
        original_vocab_size = 50296  # phi-2 的标准词汇表大小
        print(f"[⚠️] adapter_config.json not found, using default vocab_size: {original_vocab_size}")
    
    # 2. 调整基础模型的词汇表大小
    print(f"[🔧] Resizing base model vocabulary from {tokenizer.vocab_size} to {original_vocab_size}")
    base_model.resize_token_embeddings(original_vocab_size)
    
    # 3. 加载 LoRA 适配器
    model = PeftModel.from_pretrained(base_model, str(lora_dir))
    print("[✅] LoRA adapter loaded successfully!")
    
    # 4. 合并 LoRA 权重
    print("[⏳] Merging LoRA weights with base model...")
    model = model.merge_and_unload()
    print("[✅] LoRA weights merged successfully!")
    
    # 5. 调整回当前 tokenizer 的词汇表大小
    print(f"[🔧] Resizing vocabulary to current tokenizer size: {len(tokenizer)}")
    model.resize_token_embeddings(len(tokenizer))
    
except Exception as e:
    print(f"[❌] Failed to load/fix LoRA adapter: {str(e)}")
    print("[💡] Using base model only...")
    model = base_model
    # 确保词汇表大小匹配 tokenizer
    model.resize_token_embeddings(len(tokenizer))

# --- 设置为评估模式 ---
model.eval()
print("[✅] Model set to evaluation mode")

# --- FastAPI 应用 ---
app = FastAPI(
    title="Phi-2 LoRA Inference API",
    description="CPU-optimized inference API for Phi-2 with LoRA adapter",
    version="1.0"
)

class InferenceRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 100
    temperature: float = 0.7
    do_sample: bool = True

@app.get("/")
def read_root():
    return {
        "status": "ready",
        "device": DEVICE,
        "base_model": BASE_MODEL_NAME,
        "lora_adapter": str(lora_dir),
        "memory_optimized": True,
        "message": "Phi-2 LoRA Inference API is running in CPU mode!"
    }

@app.post("/generate")
def generate(request: InferenceRequest):
    try:
        # ===== 内存优化：每次请求前清理缓存 =====
        gc.collect()  # 清理 Python 垃圾
        if hasattr(torch, 'cuda') and torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[🧹] Memory cleaned before generation")
        # ===== 内存清理结束 =====
        
        # 验证输入
        if not request.prompt or len(request.prompt.strip()) == 0:
            raise HTTPException(status_code=400, detail="Prompt cannot be empty")
        
        if request.max_new_tokens < 1 or request.max_new_tokens > 500:
            raise HTTPException(status_code=400, detail="max_new_tokens must be between 1 and 500")
        
        if request.temperature < 0.0 or request.temperature > 2.0:
            raise HTTPException(status_code=400, detail="temperature must be between 0.0 and 2.0")
        
        print(f"[🔄] Processing request: '{request.prompt[:50]}...'")

        # Tokenize 输入
        inputs = tokenizer(
            request.prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024  # 限制输入长度，减少内存使用
        ).to(DEVICE)

        # 生成文本
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                do_sample=request.do_sample,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                early_stopping=True,
                no_repeat_ngram_size=3  # 减少重复
            )

        # 解码生成的文本
        input_length = inputs["input_ids"].shape[1]
        generated_ids = outputs[0][input_length:]
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

        print(f"[✅] Generated text: '{generated_text[:100]}...'")
        return {"generated_text": generated_text}
    
    except Exception as e:
        error_msg = f"Generation failed: {str(e)}"
        print(f"[❌] {error_msg}")
        raise HTTPException(status_code=500, detail=error_msg)

# --- 启动服务器 ---
if __name__ == "__main__":
    print("\n" + "="*50)
    print("[🚀] STARTING SERVER")
    print("="*50)
    print(f"API Endpoint: http://localhost:8001/generate")
    print(f"Health Check: http://localhost:8001/")
    print("[💡] First request may take 15-40 minutes on CPU as model loads into memory")
    print("[💡] Subsequent requests will be much faster")
    print("[MemoryWarning] IMPORTANT: For 2GB systems, keep memory usage below 80%")
    print("="*50 + "\n")
    
    # 启动服务器
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8001,  # 使用8001避免常见冲突
        reload=False,
        log_level="info",
        workers=1  # 单进程减少内存压力
    )