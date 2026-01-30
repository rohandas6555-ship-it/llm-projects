from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
load_dotenv()
try:
    # Document Load
    loader = TextLoader(
        file_path="file.txt",
        encoding="utf-8",
        autodetect_encoding=True
    )
    documents = loader.load()

    # Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(documents)

    # Embeddings
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    # Vector Store
    from langchain_chroma import Chroma
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_langchain_db"
    )

    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        temperature=0.2,
        streaming=True
    )

except Exception as e:
    print("Initialization error:", e)
    exit()

while True:
    try:
        user_input = input("\nyou: ")

        if user_input.lower() in ["exit", "bye"]:
            print("bot: bye")
            break

        # Similarity Search>>>>
        results = vector_store.similarity_search(user_input, k=5)
        context = "\n".join([doc.page_content for doc in results])

        prompt = f"""
Answer the question using the context below.

Context:
{context}

Question:
{user_input}
"""

        print("\nbot: ", end="", flush=True)

        # Streaming >>>>>>>>>>>>>>
        for chunk in model.stream(prompt):
            if chunk.content:
                print(chunk.content, end="", flush=True)

        print()

    except KeyboardInterrupt:
        print("\nbot: bye")
        break

    except Exception as e:
        print("Runtime error:", e)
