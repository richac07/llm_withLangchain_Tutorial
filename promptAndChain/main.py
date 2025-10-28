
"""
This script demonstrates how to interact with Google's Gemini LLM using LangChain and environment variables for API key management.
It provides a simple CLI for generating jokes about user-specified topics, with safety settings configured for the LLM.
Modules Used:
- dotenv: Loads environment variables from a .env file.
- langchain_google_genai: Integrates Gemini LLM with LangChain.
- langchain_core: Provides message, prompt, and output parsing utilities.
- google.generativeai.types: Supplies enums for safety settings.
- colorama: Adds color to CLI output.
- os, time, pprint: Standard Python utilities.
Functions:
- generate_joke(text): Invokes the LLM chain to generate a joke about the given topic.
- start(): Displays the main menu and handles user navigation.
- ask(): Handles user input for joke generation and displays responses.
Execution:
- Loads API key from .env file and initializes Gemini LLM with safety settings.
- Presents a menu for users to ask for jokes or exit.
- Handles errors gracefully and provides debug output for the LLM chain.
"""
from dotenv import  load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from google.generativeai.types import HarmCategory, HarmBlockThreshold
from colorama import Fore, Style, init
import time
import pprint
import os

load_dotenv(dotenv_path=".env", verbose=True)
key = os.getenv("GOOGLE_API_KEY")

if key:
    print("SUCCESS: Key loaded!")
    print(f"Key preview: {key[:6]}...{key[-4:]}")
else:
    print("FAILED: Key is None")
    print("Check: .env file exists? No quotes? Correct path?")

init(autoreset=True)

# Configure Gemini LLM with safety settings, use enums and not strings
safety_settings = {
    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
}
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", # <-- current free model
    temperature=0.7,
    max_output_tokens=1000,
    top_k=40,
    top_p=0.95,
    #transport="rest",
    safety_settings=safety_settings
)


prompt_template = ChatPromptTemplate.from_template("Tell me a joke about {topic}?")
output_parser = StrOutputParser()
chain = prompt_template | llm |output_parser
print(chain)


def generate_joke(text):
    try:
        result = chain.invoke({"topic": text})
        return result
    except Exception as e:
        print("Error during LLM invocation:", str(e))
        return "Sorry, I couldn't process your request."

    

def start():
    instructions = (
        "Type your question and press ENTER. Type 'x' to go back to the MAIN menu.\n"
    )
    print(Fore.BLUE + "\n\x1B[3m" + instructions + "\x1B[0m" + Fore.RESET)

    print("MENU")
    print("====")
    print("[1]- Ask a question")
    print("[2]- Exit")
    choice = input("Enter your choice: ")
    if choice == "1":
        ask()
    elif choice == "2":
        print("Goodbye!")
        exit()
    else:
        print("Invalid choice")
        start()


def ask():
    while True:
        user_input = input("\nQ: ")
        # Exit
        if user_input.lower() == "x":
            start()
        else:
            print(Fore.GREEN + Style.BRIGHT + f"DEBUG Chain: {chain}" + Style.RESET_ALL)
            response = generate_joke(user_input)
            print(Fore.BLUE + f"A: {response}" + Style.RESET_ALL)
            print(Fore.WHITE + "\n-------------------------------------------------")


if __name__ == "__main__":
    start()
    """ print("Testing Gemini directly...")
    test = generate("List the states of India")
    print(Fore.GREEN + "Direct Test → " + test + Style.RESET_ALL)
    print("\nStarting chat...")
    ask()"""
