import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

load_dotenv()

# LLM
llm = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    temperature=0
)

# Tool
@tool
def get_weather(city:str):
    """ use this tool to get weather information of the city"""

    weather_data = {
        "vizag": {
            "temp": 32,
            "condition": "Sunny"
        },
        "guntur": {
            "temp": 35,
            "condition": "Hot"
        },
        "eluru": {
            "temp": 33,
            "condition": "Hot"
        }
    }

    return weather_data.get(
        city.lower(),
        "City not found"
    )

# Tool List
tools = [get_weather]

# Binding the LLM with Tools
llm_with_tools = llm.bind_tools(tools)

# user Question
user_question = "What is the weather in Vizag and give me some tips to protect my skin from this weather?"

messages = [
    HumanMessage(content=user_question)
]

# LLM Call 1
response = llm_with_tools.invoke(messages)

# print response
print("\n\nAI Response: 1")
print(response)

# add response to messages
messages.append(response)

# # Check if tool call is present
if response.tool_calls:
    for tool_call in response.tool_calls:
        tool_name = tool_call['name']
        tool_args = tool_call['args']
        tool_id = tool_call['id']
        print(tool_name, tool_args, tool_id)
        
        if tool_name == "get_weather":
            weather_data = get_weather.invoke(tool_args)
            print(weather_data)
            messages.append(ToolMessage(
                content=str(weather_data),
                tool_call_id=tool_id
                )
            )
# Final Response
print("Final Response")
final = llm_with_tools.invoke(messages)
print(final.content)