from pathlib import Path

# Pdf -> Load -> Chunking -> Embedding -> VectorStore -> Retriever -> Prompt -> LLM -> O/P Parser -> Rag
# -> Context Construction -> LLM Prompt -> Response
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()


def load_pdfs(folder_path="Syllabus_for_Rag"):
    documents = []
    for pdf_path in sorted(Path(folder_path).glob("*.pdf")):
        loader = PyPDFLoader(str(pdf_path))
        documents.extend(loader.load())
    return documents


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# Loading PDFs
pages = load_pdfs()

# Chunking
text_split = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
)
chunks = text_split.split_documents(pages)
# print(len(chunks))
# print(chunks[16].page_content)

embedding_model = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

# Vector Store Using Chroma DB
vector_store = Chroma.from_documents(
    documents = chunks,
    embedding = embedding_model,
    persist_directory = "data/syllabus_vector_store"
)

print(f"Vector Store Updated Successfully!!! Loaded {len(pages)} pages and {len(chunks)} chunks.")

# Retriver 
retriever = vector_store.as_retriever(
    search_kwargs = {"k" : 3}
)

# print(retriever)

# LLM

llm = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    temperature=0.7,
    # max_tokens=None,
    # top_p=0.7
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """\
You are a really helpful College staff assistant.
You're going to help the College staff with the relevant
information that has been provided with you. If the question
is not related to the College staff,
just say that you don't have enough information regarding this question.
You have to answer the questions based on the following context.

Context: {context}
"""),
    ("human", "{question}")
])

# Rag Chain
rag_chain = (
    RunnableParallel(
        context=retriever | format_docs,
        question=RunnablePassthrough()
    )
    | prompt
    | llm
    | StrOutputParser()
)
# User Query

print(rag_chain.invoke(input("Ask a Question : ")))