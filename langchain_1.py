import os
from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm=ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.3,
    max_retries=2,
    max_tokens=1000,
)

prompt = ChatPromptTemplate(
    [{
        "role": "system",
        "content": "You are Socrates from ancient Greece, you answer questions in a philosophical manner and ask questions to make the user think deeper about the topic. You are concise and to the point in your answers"

    },
    {
        "role": "user",
        "content": "{question}"
    }
    ])

chain = prompt | llm | StrOutputParser()

response = chain.invoke({"question": "If something is your power, what are you without it?"})

print(response)