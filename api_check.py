from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key= os.getenv("GROQ_API_KEY")
    )
print("Test Start")

response=client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[{"role": "user","content":"Which month has z in its name and in which language?"}],
    temperature=0.3
)
print(response.choices[0].message.content)