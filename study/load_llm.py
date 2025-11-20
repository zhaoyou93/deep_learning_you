import logging
import os
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 本地模型路径（确保正确，可先验证路径是否存在）
local_model_path = "/Users/user/PycharmProjects/deep_learning_you/Phi-3-mini-4k-instruct"


#非流水线
def load_model_01(tokenizer,model):
    # 1 测试运行（优化生成参数，加速 CPU 速度）
    prompt = "你是谁？仅直接回答该问题，不要添加其他额外内容。"
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=256  # 限制输入长度，减少计算量
    )

    # 2.生成配置（CPU 专用优化）
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,  # 减少生成字数（从 100 改为 50，速度翻倍）
        top_p=0.8,  # 用 top_p 替代 temperature（控制多样性，模型支持）
        do_sample=True,  # 关闭采样（CPU 下关闭后速度极快，代价是多样性降低）
        pad_token_id=tokenizer.eos_token_id,  # 避免 padding 警告
        num_return_sequences=1  # 只返回 1 个结果，减少计算
    )

    # 3. 解码并打印结果
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    logging.info('[load_model_01] 生成结果：',result)

#流水线加载
def load_model_02(tokenizer,model):
    # 1. 创建流水线
    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=50,  # 控制生成长度，避免冗余
        do_sample=True,  # 开启采样，减少僵化重复
        temperature=0.7,  # 控制多样性（0-1，越大越灵活）
        top_p=0.8,  # 搭配 temperature，让生成更自然
        pad_token_id=tokenizer.eos_token_id,  # 避免 padding 警告
        eos_token_id=tokenizer.eos_token_id,  # 遇到终止符立即停止
        early_stopping=True,  # 生成到 eos 时自动终止，减少冗余
        truncation=True,  # 超长输入自动截断（避免报错）
        max_length=256,  # 输入+生成的总长度限制（适配 CPU）
    )

    prompt = [
        {"role": "user", "content": "金渐层是什么动物？仅直接回答，不要额外内容。"}
    ]

    # 2. 用对话模板格式化输入
    formatted_prompt = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, return_tensors="pt")

    # 3. 流水线接收格式化后的文本（需转成字符串）
    result = generator(tokenizer.decode(formatted_prompt[0], skip_special_tokens=False))
    logging.info('[load_model_02] 生成结果：',result)


if __name__ == '__main__':
    # 加载分词器（修复变量名：tokenizers → tokenizer）
    base_tokenizer = AutoTokenizer.from_pretrained(local_model_path)

    # 加载模型（添加 CPU 优化参数）
    base_model = AutoModelForCausalLM.from_pretrained(
        local_model_path,
        attn_implementation='eager',  # 消除 flash-attention 警告
        torch_dtype="auto",  # 自动适配数据类型，减少内存占用
        low_cpu_mem_usage=True  # 降低 CPU 内存占用，加速加载和生成
    )
    #测试1
    load_model_01(base_tokenizer,base_model)
    #测试2
    load_model_02(base_tokenizer,base_model)

