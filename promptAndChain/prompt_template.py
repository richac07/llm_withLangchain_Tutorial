"""
This script is a command-line application that interacts with the Gemini language model 
via the LangChain framework. It allows users to ask questions and receive responses 
from the model. The application includes safety settings for the model and provides 
a simple menu-driven interface.
Modules:
- dotenv: Loads environment variables from a .env file.
- langchain_google_genai: Provides the ChatGoogleGenerativeAI class for interacting 
    with the Gemini language model.
- langchain_core.messages: Provides the HumanMessage class for creating user messages.
- colorama: Used for terminal text styling.
- time: Provides time-related functions.
- google.generativeai.types: Provides enums for configuring safety settings.
Functions:
- generate(text): Sends a user query to the Gemini model and returns the response.
- start(): Displays the main menu and handles user navigation.
- ask(): Handles the question-asking loop, allowing users to input queries and receive responses.
Usage:
- Run the script to start the application.
- Select option [1] to ask a question or [2] to exit.
- Type 'x' to return to the main menu while in the question-asking loop.
Safety Settings:
- Configures the Gemini model to allow or block specific categories of harmful content 
    using enums from the `google.generativeai.types` module.
Entry Point:
- The script starts by testing the Gemini model directly with a sample query, 
    then transitions to the interactive chat interface.
"""
#from langchain_openai import OpenAI
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from colorama import Fore, Style, init
import time
from google.generativeai.types import HarmCategory, HarmBlockThreshold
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

prompt_template = PromptTemplate.from_template("Tell me a joke about {topic}?")

def generate(text):
    # LangChain expects a list of messages
    prompt = prompt_template.format(topic=text)
    print(prompt)
    resp = llm.invoke([HumanMessage(content=prompt)])
    print("DEBUG Response:", resp)  #
    pprint.pprint(resp.__dict__)  
    if not resp.content:
        print(Fore.RED + "⚠️ Warning: No content returned from Gemini model." + Style.RESET_ALL)
        print(resp)
    return resp.content
    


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
        user_input = input("Q: ")
        # Exit
        if user_input == "x":
            start()
        else:
            response = generate(user_input)
            #print(Fore.BLUE + f"A: " + response + Fore.RESET)
            print(Fore.BLUE + f"A: {response}" + Style.RESET_ALL)
            print(Fore.WHITE + "\n-------------------------------------------------")


if __name__ == "__main__":
    start()
    """ print("Testing Gemini directly...")
    test = generate("List the states of India")
    print(Fore.GREEN + "Direct Test → " + test + Style.RESET_ALL)
    print("\nStarting chat...")
    ask()"""
