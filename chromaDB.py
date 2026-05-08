from langchain_chroma import Chroma
from langchain_core import documents
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document

embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


data = [
    Document(
        page_content="The Numpy library is a powerful tool for numerical computing in Python. It provides support for large, multi-dimensional arrays and matrices, along with a collection of mathematical functions to operate on these arrays efficiently.",
        metadata={"source": "numpy_document.txt",
                   "page_number": 1,
                   "company": "Python"
                   }
    ),
    Document(
        page_content="Pandas is a popular data manipulation library in Python. It offers data structures like DataFrames and Series, which allow for easy handling and analysis of structured data. Pandas provides a wide range of functions for data cleaning, transformation, and analysis. It is often associated with Numpy.",
        metadata={"source": "pandas_document.txt",
                   "page_number": 2,
                   "company": "Python"
                   }
    ),
    Document(
        page_content="Matplotlib is a widely used plotting library in Python. It provides a variety of functions for creating static, animated, and interactive visualizations. Matplotlib allows users to create a wide range of plots, including line plots, scatter plots, bar charts, and histograms.",
        metadata={"source": "matplotlib_document.txt",
                   "page_number": 3,
                   "company": "Python"
                   }
    )
]

# Create a Chroma vector store and add documents
vector_store = Chroma.from_documents(documents=data, embedding=embedding_model, collection_name="my_collection")

#Similarity search
"""results = vector_store.similarity_search("What does Numpy Support?", k=2)
for result in results: 
    print(result.page_content)
    print(result.metadata)"""

test_query = "What is the purpose of the Pandas library?"
results = vector_store.similarity_search(query=test_query,filter={"source":"pandas_document.txt"})
for result in results: 
    print(result.page_content)
    print(result.metadata)