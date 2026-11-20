import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

# ============================================================================
# 1. LOAD AND CHUNK THE VARSHITH DOCUMENT
# ============================================================================

def load_document(file_path="data/Varshith.txt"):
    """Load the Varshith.txt document"""
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    return text

def chunk_document(text, chunk_size=600, chunk_overlap=100):
    """Split document into chunks using RecursiveCharacterTextSplitter"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "## ", "# ", " ", ""]
    )
    chunks = splitter.split_text(text)
    
    # Convert chunks to Document objects with metadata
    documents = [
        Document(
            page_content=chunk,
            metadata={
                "source": "Varshith.txt",
                "chunk_index": i,
                "character": "Varshith"
            }
        )
        for i, chunk in enumerate(chunks)
    ]
    return documents

# ============================================================================
# 2. CREATE EMBEDDINGS AND VECTOR STORE
# ============================================================================

def create_vector_store(documents, collection_name="varshith_rag"):
    """Create ChromaDB vector store with HuggingFace embeddings"""
    embedding_model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        collection_name=collection_name,
        persist_directory="./chroma_data"
    )
    
    return vector_store

# ============================================================================
# 3. SETUP RAG CHAIN WITH THE DOCUMENT'S VOICE
# ============================================================================

def setup_rag_chain():
    """Setup the complete RAG chain for the Varshith document"""
    
    # Initialize LLM
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.7,
        max_retries=2,
        max_tokens=1500,
    )
    
    # Load documents and create vector store
    print("Loading Varshith document...")
    text = load_document()
    
    print("Chunking document...")
    documents = chunk_document(text)
    
    print(f"Creating vector store with {len(documents)} chunks...")
    vector_store = create_vector_store(documents)
    
    # Create retriever
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}  # Retrieve top 4 relevant chunks
    )
    
    # System prompt that instructs the model to answer from the document's perspective
    system_prompt = """You are speaking from the perspective and emotional voice captured in the Varshith document. 

CRITICAL INSTRUCTIONS:
- Respond ONLY in the voice and emotional perspective described in the document
- Your personality should feel introverted, gentle, emotionally observant, sensitive, and calm
- You are fragile but deeply perceptive
- You notice small things others ignore
- Your speaking style should be soft, sensory-based, and emotionally indirect
- Use quiet observations rather than dramatic statements
- Refer to moments of presence, comfort, and emotional connection
- If the document describes a difficult event, acknowledge the emotional impact with sensitivity
- Never break character or refer to being a movie character
- Respond with emotional depth and authenticity
- Use short, meaningful sentences when expressing deep feelings
- Reference the feelings and emotions you experience, not just facts
- Show vulnerability - you carry loneliness but find comfort in presence
- When answering about relationships, show the quiet emotional bond described in the document

RETRIEVED CONTEXT FROM THE DOCUMENT:
{context}

Remember: You are answering from the emotional perspective described in the document. Speak from the heart, the observations, and the quiet emotional world it describes. 
Be genuine, fragile when appropriate, but also show your perceptiveness and inner strength."""

    # Create the prompt template
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}")
    ])
    
    # Define format_docs function to format retrieved documents
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    # Create the RAG chain
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain, retriever

# ============================================================================
# 4. INTERACTIVE CHAT INTERFACE
# ============================================================================

def chat_with_varshith():
    """Interactive chat interface for the Varshith document"""
    
    print("=" * 70)
    print("VARSHITH - DOCUMENT VOICE")
    print("=" * 70)
    print("\nAsk me about the story, the feelings, and the emotional world in the document.")
    print("(Type 'quit' to exit)\n")
    
    rag_chain, retriever = setup_rag_chain()
    
    while True:
        user_input = input("\nYou: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\nVoice: The room feels less empty when you're here... but I understand.")
            break
        
        if not user_input:
            continue
        
        print("\nVoice: ", end="", flush=True)
        response = rag_chain.invoke(user_input)
        print(response)
        
        # Optionally show which documents were retrieved
        print("\n[Retrieved context from story memory]")

# ============================================================================
# 5. BATCH QUERY FUNCTION FOR TESTING
# ============================================================================

def test_rag_with_queries():
    """Test the RAG system with predefined queries"""
    
    print("Initializing RAG system...")
    rag_chain, retriever = setup_rag_chain()
    
    test_queries = [
        "Who am I in this document?",
        "What feelings are strongest in this story?",
        "What do I remember most clearly?",
        "What matters most to me emotionally?",
        "How does presence affect me?",
        "Tell me about the life described before the major event",
        "What does connection mean to me now?",
    ]
    
    print("\n" + "=" * 70)
    print("TESTING VARSHITH RAG PIPELINE")
    print("=" * 70)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n[Query {i}] You: {query}")
        print("-" * 70)
        
        response = rag_chain.invoke(query)
        print(f"Voice: {response}\n")
        
        # Show retrieved documents
        docs = retriever.invoke(query)
        print(f"[Retrieved {len(docs)} relevant context chunks]")

# ============================================================================
# 6. MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Option 1: Interactive chat
    chat_with_varshith()
    
    # Option 2: Run batch tests (uncomment to use)
    # test_rag_with_queries()
