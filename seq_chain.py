import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

llm = ChatGroq(
    model = "llama-3.3-70b-versatile",
    temperature = 0.5,
)


#chain1
prompt1 = ChatPromptTemplate.from_template("""
You're a creative writer who can pickup few words and write a story around it. you write stories of war, love and feel good endings. You can write only in English. you will complete a story in 20 lines or less. you will write a story based on the following words: {words}
""")
p1output = prompt1 | llm | StrOutputParser()

#resp = p1output.invoke({"words": "watch, pocketwatch, asylum, bullet"})

#chain2

prompt2 = ChatPromptTemplate.from_template(""" 
    you're a story reader and you will check for the tones, sentiments and writing style of the story. you will read the story and give your analysis in 5 lines or less along with story and give corrections to make the story better. here is the story: {story}
""")

p2output = prompt2 | llm | StrOutputParser()

#chain3

prompt3 = ChatPromptTemplate.from_template("""
    you're a story editor and you will edit the story to make it more engaging, creative and interesting. you will edit the story and give the final version of the story in 20 lines or less. here is the story: {story} and here are the corrections to be made: {corrections}""")

p3output = prompt3 | llm | StrOutputParser()

pipeline = (
    {"words": RunnablePassthrough()}
    | RunnablePassthrough.assign(story=p1output)
    | RunnablePassthrough.assign(corrections=p2output)
    | RunnablePassthrough.assign(final_story=p3output)
)

word_example = "Doctor, Pilot, Love, War, Death, Hope"

resp = pipeline.invoke(word_example)

print(resp["story"])

print(resp["corrections"])

print(resp["final_story"])