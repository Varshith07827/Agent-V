from httpcore import stream
from openai import OpenAI
from dotenv import load_dotenv
import os
import time
load_dotenv()
# API Client Creation
client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key= os.getenv("GROQ_API_KEY")
)

# Test
print("Test")
response = client.chat.completions.create(
    model = "llama-3.1-8b-instant",
    messages =[
        {"role":"system", "content":""},
        {"role" : "user", "content" : "My name is Varshith"}
    ],
    temperature=0.5,
    #max_tokens = 100,
    stream= True

)
print("Response")
for chunk in response:
    if chunk.choices[0].delta.content is not None:
        print(chunk.choices[0].delta.content, end="", flush=True)
    time.sleep(0.1)
print("End")