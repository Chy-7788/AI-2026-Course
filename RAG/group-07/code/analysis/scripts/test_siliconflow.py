
import os
from openai import OpenAI

api_key = os.getenv("SILICONFLOW_API_KEY")

if not api_key:
    raise RuntimeError("SILICONFLOW_API_KEY is not configured")

client = OpenAI(
    api_key=api_key,
    base_url="https://api.siliconflow.cn/v1",
    timeout=90.0,
    max_retries=2
)

response = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[
        {
            "role": "system",
            "content": "You are a helpful assistant."
        },
        {
            "role": "user",
            "content": "请只回复：SILICONFLOW_API_OK"
        }
    ],
    temperature=0,
    max_tokens=32
)

print("API connection successful")
print("Model:", response.model)
print("Response:", response.choices[0].message.content)
print("Usage:", response.usage)