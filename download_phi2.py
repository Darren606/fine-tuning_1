# download_phi2.py （强制完整下载Phi2模型，解决文件缺失）
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 强制删除不完整的缓存（关键：解决之前下载中断的问题）
cache_path = r"C:\Users\L\.cache\huggingface\hub\models--microsoft--phi-2"
if os.path.exists(cache_path):
    import shutil
    print(f"删除不完整的缓存：{cache_path}")
    shutil.rmtree(cache_path)

# 重新完整下载Phi2模型和Tokenizer
print("开始下载完整的Phi2模型（约2.7GB），请保持网络畅通，耐心等待...")
print("（下载完成后会自动缓存到本地，后续可离线使用）")

# 下载Tokenizer（包含tokenizer.json）
tokenizer = AutoTokenizer.from_pretrained(
    "microsoft/phi-2",
    trust_remote_code=True,
    force_download=True,  # 强制重新下载
    resume_download=False  # 不续传，确保完整
)

# 下载模型（包含config.json、pytorch_model.bin）
model = AutoModelForCausalLM.from_pretrained(
    "microsoft/phi-2",
    trust_remote_code=True,
    torch_dtype=torch.float32,
    force_download=True,  # 强制重新下载
    resume_download=False,
    low_cpu_mem_usage=True
)

# 验证文件是否完整
required_files = ["config.json", "tokenizer.json", "pytorch_model.bin"]
cache_files = os.listdir(cache_path)
missing = [f for f in required_files if f not in cache_files]
if not missing:
    print("✅ Phi2模型完整下载成功！所有核心文件均已存在")
else:
    print(f"❌ 仍缺失文件：{missing}，请检查网络或重试")