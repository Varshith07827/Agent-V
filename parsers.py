# from lang_parsers import json_prompt
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser,PydanticOutputParser
from pydantic import BaseModel, Field
 
load_dotenv()
llm = ChatGroq(
    model = "llama-3.3-70b-versatile",
    temperature = 0.5,
)

prompt1 = ChatPromptTemplate.from_template(
    "tell me 5 facts about the {place}, each fact only in one line as bullet points"
)
chain1 = prompt1 | llm | StrOutputParser()
# resp = chain1.invoke({"place": "hyderabad"})
# print(resp) 

# JsonOutputParser
json_prompt = ChatPromptTemplate.from_template(
    "Give me clear demographics of this {country} and present it as JSON\n"
    "return keys must be country, population, area, literacy_rate, gender_ratio, capital"
)

# json_chain = json_prompt | llm | JsonOutputParser()
# resp = json_chain.invoke({"country": "india"})
# print(resp)

# Pydantic
class student_info(BaseModel):
    name:str = Field(description="Student Name")
    classs:str= Field(description="Student Class")
    roll_no:int= Field(description="Student Roll Number")

parser = PydanticOutputParser(pydantic_object=student_info)

pydantic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that generates student profiles.\n{format_instructions}"),
    ("human", "{input}")
])

pydantic_chain = pydantic_prompt | llm | parser
resp = pydantic_chain.invoke({
    "input": "student name is naga sai and from Final year Btech CSE and roll number is 102",
    "format_instructions": parser.get_format_instructions()
})
print(resp)