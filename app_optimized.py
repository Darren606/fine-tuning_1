# ===== 内存优化版 app.py (专为 2GB 系统设计) =====
import os
os.environ["TRANSFORMERS_OFFLINE"] = "0"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:32"

import torch
torch.set_num_threads(2)  # 限制 CPU 线程数
torch.set_num_interop_threads(2)

from transformers import AutoModelForCausalLM, AutoTokenizer
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import gc
import time
from pathlib import Path

# --- 极简配置 ---
DEVICE = "cpu"
MODEL_NAME = "microsoft/phi-2"
MAX_MEMORY = {0: "1.5GB"}  # 严格限制内存
OFFLOAD_FOLDER = "offload"
os.makedirs(OFFLOAD_FOLDER, exist_ok=True)

# --- FastAPI 应用 (先初始化) ---
app = FastAPI(title="Phi-2 CPU Optimized")

class InferenceRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 30  # 严格限制生成长度
    temperature: float = 0.5  # 降低温度减少计算量

@app.get("/")
def health_check():
    return {"status": "ready", "device": DEVICE}

# --- 延迟加载模型 (首次请求时加载) ---
_model = None
_tokenizer = None

def load_model():
    global _model, _tokenizer
    if _model is not None:
        return
    
    print("[🔍] Loading model on first request (this may take 5-15 minutes)...")
    print("[💡] Keep memory usage below 80% - close browsers/apps if needed")
    
    try:
        # 1. 先加载分词器 (轻量)
        print("[⏳] Loading tokenizer...")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        if _tokenizer.pad_token is None:
            _tokenizer.pad_token = _tokenizer.eos_token
        
        # 2. 分阶段加载模型
        print("[⏳] Loading model in memory-efficient mode...")
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            device_map=DEVICE,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float32,
            offload_folder=OFFLOAD_FOLDER,
            max_memory=MAX_MEMORY,
            trust_remote_code=True
        )
        
        # 3. 内存优化
        _model.eval()
        gc.collect()
        print("[✅] Model loaded successfully with memory optimization!")
        
    except Exception as e:
        print(f"[❌] Fatal error loading model: {str(e)}")
        print("[💡] For 2GB systems, consider:")
        print("   1. Using a smaller model like 'microsoft/phi-1_5'")
        print("   2. Upgrading RAM to at least 8GB")
        raise

@app.post("/generate")
def generate(request: InferenceRequest):
    global _model, _tokenizer
    
    # 首次请求时加载模型
    if _model is None:
        try:
            load_model()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Model loading failed: {str(e)}")
    
    try:
        # 内存清理
        gc.collect()
        start_time = time.time()
        
        # 严格限制输入长度
        inputs = _tokenizer(
            request.prompt[:200],  # 限制输入长度
            return_tensors="pt",
            max_length=128,
            truncation=True
        ).to(DEVICE)
        
        # 生成文本 (严格限制)
        with torch.no_grad():
            outputs = _model.generate(
                **inputs,
                max_new_tokens=min(request.max_new_tokens, 30),  # 严格限制
                temperature=min(request.temperature, 0.7),
                do_sample=True,
                pad_token_id=_tokenizer.eos_token_id,
                no_repeat_ngram_size=2
            )
        
        # 解码
        generated_text = _tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"[✅] Generated in {time.time()-start_time:.1f} seconds: '{generated_text[:50]}...'")
        return {"generated_text": generated_text}
    
    except Exception as e:
        gc.collect()  # 出错时清理内存
        error_msg = f"Generation failed: {str(e)}"
        print(f"[❌] {error_msg}")
        raise HTTPException(status_code=500, detail=error_msg)

# --- 启动服务器 ---
if __name__ == "__main__":
    print("="*50)
    print("[🚀] STARTING MEMORY-OPTIMIZED SERVER (2GB SYSTEM SAFE)")
    print("="*50)
    print("• Model will load on FIRST REQUEST")
    print("• Strict memory limits enabled")
    print("• Max tokens reduced to 30 for stability")
    print("• Visit: http://localhost:7860")
    print("="*50)
    
    uvicorn.run(
        "app_optimized:app",
        host="127.0.0.1",  # 仅本机访问
        port=7860,         # 更可能空闲的端口
        reload=False,
        workers=1,
        log_level="warning",  # 减少日志内存占用
        timeout_keep_alive=30
    )