from datasets import load_dataset

# 1. 加载数据集（修正子集名称为正确的dpsk-r1-distil）
dataset = load_dataset("Mxode/Chinese-Instruct", "dpsk-r1-distil", split="train")

# 2. 截取前1000条（新手练手用）
dataset = dataset.select(range(1000))

# 3. 查看原始数据的字段结构
print("=== 原始数据字段 ===")
print(dataset.column_names)
print("\n=== 第一条原始数据 ===")
print(dataset[0])

# 4. 格式化数据（适配大模型微调）
def format_data(example):
    instruction = example.get("instruction", "") or example.get("prompt", "")
    input_text = example.get("input", "")
    output_text = example.get("output", "") or example.get("response", "")
    
    if input_text.strip():
        prompt = f"### 指令：{instruction}\n### 输入：{input_text}\n### 回答："
    else:
        prompt = f"### 指令：{instruction}\n### 回答："
    
    return {
        "prompt": prompt,
        "completion": output_text,
        "text": prompt + output_text
    }

# 应用格式化函数
dataset = dataset.map(format_data)

# 5. 查看格式化后的数据
print("\n=== 格式化后的数据 ===")
print(dataset[0]["text"])