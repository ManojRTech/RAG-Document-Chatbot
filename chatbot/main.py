import os
from dotenv import load_dotenv
#import sdk
from google import genai

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

#API key is required to use the SDK and create client via it
client = genai.Client(api_key=api_key)
System_prompt="You are a short sharp and direct answer technical tutor. Use points only wherever required."

conversation_history = []

def chat(user_input):
    messages = conversation_history + [
        {
            "role": "user", 
            "parts": [{"text": user_input}]
        }
    ]
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        config={
            "system_instruction": System_prompt,
        },
        contents=messages
    )
    reply=response.text
    conversation_history.append({"role": "user", "parts": [{"text": user_input}]})
    conversation_history.append({"role": "model", "parts": [{"text": reply}]})
    return reply

def main():
    print("===========================")
    print("Python AI Chatbot!")
    print("===========================")
    print("Type '/exit' to end the conversation.")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "/exit":
            print("Bot: Goodbye!")
            break
        if not user_input:
            continue

        try:
            answer = chat(user_input)
            print(f"\nBot: {answer}\n")
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()

# print(chat("Explain python in simple words."))