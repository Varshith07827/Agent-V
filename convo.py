from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key= os.getenv("GROQ_API_KEY")
)

def chat_with_memory():
    messages = [
        {"role":"system", "content": "You are a helpful Teacher. For every question you answer in concise 2-3 lines."},
    ]
    print("Chat Started")
    while True:
        user_inp = input("You : ").strip()

        if user_inp.lower() =="quit" or user_inp.lower() =="exit":
            print("Exiting Chat")
            break

        messages.append({"role" : "user" , "content" : user_inp})

        resp = client.chat.completions.create(
            model = "llama-3.1-8b-instant",
            messages = messages,
        )
        
        # print(resp.choices[0].message.content)

        reply = resp.choices[0].message.content
        messages.append({"role" : "assistant", "content" : reply})
        print("AI :", reply)


if __name__ == "__main__":
    chat_with_memory()