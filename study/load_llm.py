import logging
import os
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# Configure logging
logging.basicConfig(level=logging.INFO)

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# Model name on Hugging Face Hub
model_name = "microsoft/Phi-3-mini-4k-instruct"


# Non-pipeline
def load_model_01(tokenizer, model):
    # 1. Test run (optimize generation parameters for CPU speed)
    prompt = "你是谁？仅直接回答该问题，不要添加其他额外内容。"
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=256  # Limit input length to reduce computation
    )

    # 2. Generation config (CPU-specific optimization)
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        top_p=0.8,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
        num_return_sequences=1
    )

    # 3. Decode and print result
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    logging.info(f'[load_model_01] 生成结果：{result}')


# Pipeline loading
def load_model_02(tokenizer, model):
    # 1. Create pipeline
    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=50,
        do_sample=True,
        temperature=0.7,
        top_p=0.8,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        truncation=True,
        max_length=256,
    )

    prompt = [
        {"role": "user", "content": "金渐层是什么动物？仅直接回答，不要额外内容。"}
    ]

    # 2. Pass the prompt directly to the pipeline
    result = generator(prompt)
    logging.info(f'[load_model_02] 生成结果：{result}')


if __name__ == '__main__':
    # Load tokenizer
    base_tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Load model (with CPU optimization parameters)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        attn_implementation='eager',  # Eliminate flash-attention warning
        dtype="auto",  # Automatically adapt data type to reduce memory usage
        low_cpu_mem_usage=True  # Reduce CPU memory usage for faster loading and generation
    )
    # Test 1
    load_model_01(base_tokenizer, base_model)
    # Test 2
    load_model_02(base_tokenizer, base_model)
