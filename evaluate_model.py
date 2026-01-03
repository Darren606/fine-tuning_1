# evaluate_model.py（修复文件缺失后的最终版）
import torch
import warnings
import os

# 全局屏蔽警告
warnings.filterwarnings("ignore")

# ===================== 核心配置 =====================
# 本地Phi2缓存路径（无需修改，下载完成后路径正确）
LOCAL_PHI2_PATH = r"C:\Users\L\.cache\huggingface\hub\models--microsoft--phi-2"
# 你的LoRA权重路径
LORA_PATH = "./phi2-lora-2g"

# 校验核心文件是否存在
required_files = ["config.json", "tokenizer.json", "pytorch_model.bin"]
missing_files = [f for f in required_files if not os.path.exists(os.path.join(LOCAL_PHI2_PATH, f))]
if missing_files:
    print(f"❌ 缺失核心文件：{missing_files}")
    print("请先运行download_phi2.py完整下载模型！")
    exit(1)

# ===================== 1. 加载本地Tokenizer =====================
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(
    LOCAL_PHI2_PATH,
    trust_remote_code=True,
    local_files_only=True  # 仅加载本地文件
)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# ===================== 2. 加载本地Phi2模型 =====================
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(
    LOCAL_PHI2_PATH,
    device_map="cpu",
    trust_remote_code=True,
    local_files_only=True,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True
)

# ===================== 3. 加载LoRA权重 =====================
from peft import PeftModel
if os.path.exists(LORA_PATH):
    model = PeftModel.from_pretrained(model, LORA_PATH)
    print("✅ 加载LoRA权重成功")
else:
    print("⚠️  未找到LoRA权重，使用原生Phi2模型")
model.eval()

# ===================== 4. 评估函数 =====================
def evaluate(prompt):
    input_text = f"User: {prompt}\nAssistant:"
    inputs = tokenizer(
        input_text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding=False
    )
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            max_new_tokens=50,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "Assistant:" in response:
        response = response.split("Assistant:")[-1].strip()
    return response

# ===================== 5. 测试评估 =====================
if __name__ == "__main__":
    print("===== Phi2 本地评估开始 =====")
    test_prompts = [
        "什么是人工智能？",
        "Python怎么入门？",
        "写一句关于春天的诗"
    ]
    
    for i, prompt in enumerate(test_prompts):
        print(f"\n【测试 {i+1}】")
        print(f"问题：{prompt}")
        try:
            res = evaluate(prompt)
            print(f"回答：{res}")
        except Exception as e:
            print(f"回答：评估失败 - {str(e)[:80]}")
        print("-" * 50)
    print("\n===== 评估完成 =====")