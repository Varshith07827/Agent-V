from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

text = """Artificial Intelligence has evolved rapidly over the last decade. 
Large Language Models are now capable of generating human-like responses, writing code, summarizing research papers, and assisting with complex reasoning tasks.

Retrieval-Augmented Generation, commonly called RAG, improves language models by combining external knowledge retrieval with text generation. 
Instead of relying only on pre-trained parameters, a RAG system retrieves relevant information from documents or databases before generating an answer.

A standard RAG pipeline usually contains five major components. 
The first component is document ingestion, where files such as PDFs, web pages, or databases are collected. 
The second component is chunking, where large documents are divided into smaller segments. 
The third component is embedding generation, where each chunk is converted into a numerical vector representation. 
The fourth component is vector storage using databases like FAISS, ChromaDB, or Pinecone. 
The fifth component is retrieval and generation using a Large Language Model.

Chunking plays a critical role in retrieval quality. 
If chunks are too large, retrieval becomes noisy and expensive. 
If chunks are too small, the system may lose important context. 
Most production systems use overlapping chunks to preserve continuity between sections.

Recursive chunking is one of the most commonly used methods in LangChain. 
The splitter attempts to preserve semantic structure by recursively splitting paragraphs, lines, spaces, and finally characters. 
This method provides better retrieval quality compared to fixed-size chunking.

Semantic chunking is more advanced because it groups text based on meaning instead of character count. 
These systems often use embeddings and similarity thresholds to determine where a chunk boundary should occur. 
Although semantic chunking improves contextual understanding, it requires additional computation.

Vector databases are optimized for similarity search. 
Instead of exact keyword matching, embeddings allow systems to retrieve conceptually related information. 
For example, a query about “vehicle speed” may still retrieve documents containing the phrase “car velocity.”

Modern embedding models convert text into high-dimensional vectors. 
These vectors capture semantic relationships between words and phrases. 
Open-source embedding models from Hugging Face and commercial models from OpenAI are commonly used in production systems.

Prompt engineering also affects RAG performance. 
A poorly structured prompt can produce hallucinations even when retrieval is correct. 
Good prompts clearly separate retrieved context, instructions, and user queries.

Evaluation is another important aspect of RAG systems. 
Developers often measure retrieval precision, answer relevance, latency, and hallucination rate. 
Continuous monitoring helps improve production-grade AI applications.

As AI systems continue evolving, RAG architectures are becoming increasingly important for enterprise applications. 
They provide a scalable way to connect language models with real-time and domain-specific knowledge sources."""

chunks = splitter.split_text(text)
print(chunks)