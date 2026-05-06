from pydantic import BaseModel
from typing import Optional
from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key= os.getenv("GROQ_API_KEY")
)

class Inventions(BaseModel):
    time_of_death: str
    inventions_list: Optional[list] = None
    Most_famous_for: Optional[str] = None

def get_inventions(inp:str):
    response=client.chat.completions.parse(
        model="openai/gpt-oss-20b",
        messages= [
            {
                "role" : "system", "content" : "You are a professional historic researcher. Extract business information from the text. If the input is just a person name, use your internal knowledge to provide accurate details. If information is truly unknown, fill it with null.",
            },
            {
                "role" : "user", "content" : inp
            }
        ],
        response_format=Inventions
    )
    return response.choices[0].message.parsed

if __name__=="__main__":
    res=get_inventions("Joseph Swan")
    print(res)