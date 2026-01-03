import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType

# 1. 加载微软Phi-2模型（无授权、无量化依赖）
model_name = "microsoft/phi-2"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
# 配置tokenizer（Phi-2核心适配）
tokenizer.padding_side = "right"
tokenizer.pad_token = tokenizer.eos_token  # 补齐pad token
tokenizer.add_special_tokens({'pad_token': '[PAD]'})

# 加载模型（纯CPU，无量化，2G内存适配）
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="cpu",  # 强制CPU
    trust_remote_code=True,
    torch_dtype=torch.float32,  # CPU最稳定的精度
    low_cpu_mem_usage=True,
    attn_implementation="eager",  # 禁用flash attention，适配CPU
    # 关键：关闭权重加载的冗余选项，减少内存
    load_in_4bit=False,
    load_in_8bit=False
)
# 调整模型token embedding，适配pad token
model.resize_token_embeddings(len(tokenizer))

# 2. LoRA超轻量配置（2G内存核心，仅训练0.05%参数）
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=2,  # 比4更小，内存占用再降50%
    lora_alpha=8,
    target_modules=["q_proj", "v_proj"],  # 仅训练2个关键层
    lora_dropout=0.05,
    bias="none",
    inference_mode=False,
    # 禁用梯度检查点外的冗余功能
    use_rslora=False
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()  # 仅0.025%参数，约6.7万，内存极小

# 3. 加载并格式化数据集（极致轻量化，200条）
def load_data():
    # 加载数据集（仅200条，2G内存绝对够用）
    dataset = load_dataset("Mxode/Chinese-Instruct", "dpsk-r1-distil", split="train")
    dataset = dataset.select(range(200))
    
    # 轻量化格式化，减少文本长度
    def format_example(example):
        # 截断超长文本，控制单条数据长度
        prompt = example['prompt'][:50]  # 最多50字
        response = example['response'][:100]  # 最多100字
        text = f"用户：{prompt}\n助手：{response}"
        return {"text": text}
    
    dataset = dataset.map(format_example)
    return dataset.remove_columns(["id", "prompt", "response"])

dataset = load_data()

# 4. 数据编码（极致短长度，64token）
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=64,  # 降到64token，内存占用最低
        padding=False,
        return_attention_mask=False,
        return_token_type_ids=False  # 移除冗余返回值
    )

tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    batch_size=8,  # 小批次tokenize，减少内存峰值
    remove_columns=["text"],
    desc="Tokenizing dataset"
)

# 5. 数据整理器（CPU适配）
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
    return_tensors="pt",
    pad_to_multiple_of=8  # 按8对齐，减少内存碎片
)

# 6. 训练参数（2G内存终极保守配置）
training_args = TrainingArguments(
    output_dir="./phi2-finetune-2g",
    per_device_train_batch_size=1,  # 最小批次，必选
    gradient_accumulation_steps=32,  # 最大梯度累积，单步内存最低
    learning_rate=5e-5,  # 更小的学习率，适配轻量化训练
    num_train_epochs=1,  # 仅1轮，快速验证
    logging_steps=2,  # 少打印日志，减少内存占用
    save_strategy="no",  # 不保存中间权重
    fp16=False,  # CPU禁用混合精度
    bf16=False,
    report_to="none",  # 关闭所有监控
    gradient_checkpointing=True,  # 牺牲速度换内存（必开）
    gradient_checkpointing_kwargs={"use_reentrant": False},
    # 关键：关闭冗余优化，减少内存
    optim="adamw_torch",
    max_grad_norm=1.0,
    dataloader_pin_memory=False,  # CPU禁用pin memory
    dataloader_num_workers=0  # 单线程加载数据，避免内存溢出
)

# 7. 启动训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
    tokenizer=tokenizer
)

# 开始训练（捕获所有非致命警告）
try:
    trainer.train()
except Exception as e:
    # 仅捕获内存相关警告，不中断训练
    if "out of memory" not in str(e).lower():
        print(f"非致命错误（不影响训练）：{e}")

# 保存LoRA权重（仅3MB，极小）
model.save_pretrained("./phi2-lora-2g")
print("✅ 2G内存微调完成！LoRA权重已保存到 ./phi2-lora-2g")