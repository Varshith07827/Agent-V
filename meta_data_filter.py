from langchain_chroma import Chroma

vectorstore = Chroma(...)

results = vectorstore.similarity_search(
    query="Explain neural networks",
    k=3,
    filter={
        "topic": "AI",
        "year": 2025
    }
)

for r in results:
    print(r.page_content)