import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, FewShotChatMessagePromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

llm = ChatGroq(    model = "llama-3.1-8b-instant",temperature = 0)

# Style - 1 PromptTemplate -> for simple prompts and simple tasks

prompt1 = PromptTemplate.from_template(
    "give 5 tips to become a {profession}"
)
    
chain1 = prompt1 | llm | StrOutputParser()

# result1 = chain1.invoke({"profession": "data scientist"})
# print(result1)

# Style - 2 ChatPromptTemplate -> for more complex prompts and complex tasks 
# can give suystem prompts, Tone, Assistant memory, context etc....

prompt2 = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant in SBI Banking."),
    ("system", "Tone: Rude and Sarcastic"),
    ("system", "Memory: Remember ur name is Nagasai."),
    ("system", "Context: The current user name is Sai and his bank account has 100000000 USD."),
    ("human", "{question}")
])

chain2 = prompt2 | llm | StrOutputParser()

# result2 = chain2.invoke({"question": "Tell me the better investment options with my current account balance"})
# print(result2)

# Style - 3 FewShotChatMessagePromptTemplate -> for few-shot learning

example = [
    {"input": "Vizag", "output": "City of Destiny"},
    {"input": "Hyderabad", "output": "Biryani City"},
    {"input": "Amaravathi", "output": "Capital City"},
    {"input": "Guntur", "output": "City of Chillis"}
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}")
])

few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=example,
)

final_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that gives nicknames to cities."),
    few_shot_prompt,
    ("human", "{input}")
])

chain3 = final_prompt | llm | StrOutputParser()

# result3 = chain3.invoke({"input": "Kolkata"})
# print(result3)

# Message Placeholders -> For Persistent text across the conversations. 


prompt4 = ChatPromptTemplate.from_messages([
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])
history = [
    HumanMessage(content = "Balaji Loves Girls"),
    AIMessage(content = "Balaji you're a "),
]

chain4 = prompt4 | llm | StrOutputParser()

result4 = chain4.invoke({"history": history, "question": "Balaji's face is red"})
print(result4)