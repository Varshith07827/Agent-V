import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

load_dotenv()

llm = ChatGroq(
    model = "llama-3.3-70b-versatile",
    temperature = 0.7,
)

prompt1 = ChatPromptTemplate.from_template("""You're a public speaker and you will give a speech on the topic given to you. you will write a speech in English and the speech should be engaging, informative and persuasive. you will write a speech in 20 lines or less. here is the topic: {topic}""")

p1output = prompt1 | llm | StrOutputParser()

prompt2 = ChatPromptTemplate.from_template("""You're a public speaker and you will give a speech against the topic given to you. you will write a speech in English and the speech should be engaging, informative and persuasive. you will write a speech in 20 lines or less. here is the topic: {topic}""")

p2output = prompt2 | llm | StrOutputParser()

prompt3= ChatPromptTemplate.from_template("""You're a decison maker and you will have to make a decision on hearing two speeches. you will listen to both the speeches and give your decision on which speech is better and why. you will give your decision in 5 lines or less. here are the two speeches: Speech 1: {speech1} and Speech 2: {speech2}""")

p3output = prompt3 | llm | StrOutputParser()

parallel_analysis = RunnableParallel({
        "toSpeech":p1output,
        "againstSpeech":p2output
})

pipeline = (
    {"topic": RunnablePassthrough()}
    | parallel_analysis
    | RunnablePassthrough.assign(
        decision=(
            {
                "speech1": lambda x: x["toSpeech"],
                "speech2": lambda x: x["againstSpeech"],
            }
            | p3output
        )
    )
)

topic_example = input("Enter a topic for the debate: ")

resp = pipeline.invoke(topic_example)

print("Speech in favor of the topic: \n", resp["toSpeech"],"\n")

print("Speech against the topic: \n", resp["againstSpeech"], "\n")

print("Decision on which speech is better: \n", resp["decision"])