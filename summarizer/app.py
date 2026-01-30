from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    temperature=0.3, 
)
system_prompt = ("system","You are a helpful Text summarizer assistant, summarize the following text in simple langauge, Give 5 bullets points")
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
        