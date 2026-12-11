import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma

# Step 1: Load Gemini API key from environment (or local .env file)
if not os.environ.get("GOOGLE_API_KEY") and os.path.exists(".env"):
    with open(".env") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

if not os.environ.get("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY environment variable is not set. Set it or add it to a .env file.")

# Step 2: Set up the embedding model (turns text into numbers for searching)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# File and database folder paths
pdf_file = "bhagavad_gita.pdf"
db_folder = "chroma_db"

# Step 3: Load the saved ChromaDB if it already exists, otherwise build it from the PDF
if os.path.exists(db_folder):
    print("Loading saved ChromaDB...")
    db = Chroma(persist_directory=db_folder, embedding_function=embeddings)
else:
    print("Reading the Bhagavad Gita PDF...")
    loader = PyPDFLoader(pdf_file)
    pages = loader.load()
    print(f"Loaded {len(pages)} pages.")

    # Step 4: Split the PDF text into smaller chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=200)
    chunks = splitter.split_documents(pages)
    print(f"Split into {len(chunks)} text chunks.")

    # Step 5: Save the chunks in ChromaDB (this takes a few seconds the first time)
    print("Saving chunks into ChromaDB...")
    db = Chroma.from_documents(chunks, embeddings, persist_directory=db_folder)
    print("ChromaDB created and saved!")

# Step 6: Set up the Gemini chat model
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

print("\n--- Bhagavad Gita RAG Chatbot ---")
print("Ask any question about the Bhagavad Gita! Type 'exit' or 'quit' to stop.\n")

# Step 7: Simple terminal chat loop
while True:
    try:
        question = input("You: ")
    except (EOFError, KeyboardInterrupt):
        print("\nGoodbye!")
        break

    if question.strip().lower() in ["exit", "quit"]:
        print("Goodbye!")
        break

    if question.strip() == "":
        continue

    # Step 8: Search ChromaDB for the 3 most relevant chunks
    docs = db.similarity_search(question, k=3)

    # Combine the chunks into one context text
    context = ""
    for doc in docs:
        context += doc.page_content + "\n\n"

    # Step 9: Create a simple prompt with the retrieved context and user's question
    prompt = f"""You are a helpful assistant answering questions about the Bhagavad Gita.
Use only the context below to answer the question. If the answer is not in the context, say you do not know based on the text.

Context:
{context}

Question: {question}

Answer:"""

    # Step 10: Ask Gemini and print the answer
    response = llm.invoke(prompt)
    print(f"\nBot: {response.text}\n")
