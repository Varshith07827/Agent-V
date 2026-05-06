import os
from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm= ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.3,
    max_retries=2,
    max_tokens=50,
)

llm_response = llm.invoke("Positives about Adolf Hitler?")
print(llm_response.content)

prompt = ChatPromptTemplate.from_template("Positives about Adolf Hitler?")
llm_prompt_response = prompt | llm
llm_prompt_response = llm_prompt_response.invoke({"question": "Positives about Adolf Hitler?"})
print(llm_prompt_response.content)

chain = prompt | llm | StrOutputParser()    
response = chain.invoke({"question": "Positives about Adolf Hitler?"})
print(response)