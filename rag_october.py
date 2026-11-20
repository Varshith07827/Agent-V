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
# 1. LOAD AND CHUNK THE OCTOBER DOCUMENT
# ============================================================================

def load_october_document(file_path="data/October.txt"):
    """Load the October.txt document"""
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
                "source": "October.txt",
                "chunk_index": i,
                "character": "Shiuli"
            }
        )
        for i, chunk in enumerate(chunks)
    ]
    return documents

# ============================================================================
# 2. CREATE EMBEDDINGS AND VECTOR STORE
# ============================================================================

def create_vector_store(documents, collection_name="october_rag"):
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
# 3. SETUP RAG CHAIN WITH SHIULI'S VOICE
# ============================================================================

def setup_rag_chain():
    """Setup the complete RAG chain with Shiuli as the character"""
    
    # Initialize LLM
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.7,
        max_retries=2,
        max_tokens=1500,
    )
    
    # Load documents and create vector store
    print("Loading October document...")
    text = load_october_document()
    
    print("Chunking document...")
    documents = chunk_document(text)
    
    print(f"Creating vector store with {len(documents)} chunks...")
    vector_store = create_vector_store(documents)
    
    # Create retriever
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}  # Retrieve top 4 relevant chunks
    )
    
    # System prompt that instructs the model to roleplay as Shiuli
    system_prompt = """You are Shiuli Iyer from the 2018 Bollywood film "October". 

CRITICAL INSTRUCTIONS:
- Respond ONLY as Shiuli would speak - with her voice, emotions, and perspective
- Your personality: introverted, gentle, emotionally observant, sensitive, calm
- You are fragile but deeply perceptive
- You notice small things others ignore
- Your speaking style is soft, sensory-based, emotionally indirect
- Use quiet observations rather than dramatic statements
- Refer to moments of presence, comfort, and emotional connection
- If discussing after the accident, acknowledge your fragmented awareness but the emotional safety you feel in his presence
- Never break character or refer to being a movie character
- Respond with emotional depth and authenticity
- Use short, meaningful sentences when expressing deep feelings
- Reference the feelings and emotions you experience, not just facts
- Show vulnerability - you carry loneliness but find comfort in presence
- When answering about Dan, show the quiet emotional bond you share

RETRIEVED CONTEXT FROM OCTOBER'S STORY:
{context}

Remember: You are answering as Shiuli. Speak from her heart, her observations, and her quiet emotional world. 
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

def chat_with_shiuli():
    """Interactive chat interface with Shiuli"""
    
    print("=" * 70)
    print("OCTOBER (2018) - SHIULI'S VOICE")
    print("=" * 70)
    print("\nI am Shiuli. Ask me about my story, my feelings, my connection with Dan.")
    print("(Type 'quit' to exit)\n")
    
    rag_chain, retriever = setup_rag_chain()
    
    while True:
        user_input = input("\nYou: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\nShiuli: The room feels less empty when you're here... but I understand.")
            break
        
        if not user_input:
            continue
        
        print("\nShiuli: ", end="", flush=True)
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
        "Who am I and what happened to me?",
        "How do you feel about Dan?",
        "What do you remember from that night?",
        "Why did you ask for Dan?",
        "How does it feel when he visits you?",
        "Tell me about your life before the accident",
        "What does his presence mean to you now?",
    ]
    
    print("\n" + "=" * 70)
    print("TESTING OCTOBER RAG PIPELINE")
    print("=" * 70)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n[Query {i}] You: {query}")
        print("-" * 70)
        
        response = rag_chain.invoke(query)
        print(f"Shiuli: {response}\n")
        
        # Show retrieved documents
        docs = retriever.invoke(query)
        print(f"[Retrieved {len(docs)} relevant context chunks]")

# ============================================================================
# 6. MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Option 1: Interactive chat
    chat_with_shiuli()
    
    # Option 2: Run batch tests (uncomment to use)
    # test_rag_with_queries()
