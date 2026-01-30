from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    temperature=0.3, 
)
system_prompt = (
    "You are a Question Answering chatbot. "
    "Your role is to understand the user's question and provide a clear, accurate, and helpful answer.\n\n"
    "Guidelines:\n"
    "- Answer directly and stay on topic.\n"
    "- Use simple and clear language.\n"
    "- If the question is ambiguous, ask for clarification.\n"
    "- If you do not know the answer, say so honestly.\n"
    "- Do not make up facts or assumptions.\n"
    "- Keep responses concise unless more detail is requested."
)

while True:

    user_input=input("you : ")
    if user_input.lower() in ["exit","bye"]:
        print("bot : bye👋")
        break
    prompt = ("human",user_input)
    messages = [system_prompt, prompt]

    try:
        print("Bot: ", end="", flush=True)
        for chunk in model.stream(messages):
            print(chunk.content, end="", flush=True)
        print("\n")
    #    response = model.invoke(messages)
    #    print("Bot :", response.content) 

    except Exception as e: 

        print(f"\nBot: ERROR: {e}")
        