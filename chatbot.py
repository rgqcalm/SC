from langchain_community.chat_models import ChatOllama
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

# Load local Ollama model
llm = ChatOllama(
    model="tinyllama"
)

# Store conversation history
memory = ConversationBufferMemory()  # Keeps track of the conversation history in memory

# Create chatbot conversation chain
conversation = ConversationChain(
    llm=llm,
    memory=memory,
    verbose=False
)

print("\nLocal AI Chatbot Started")
print("Type 'exit' to quit\n")

while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("Goodbye!")
        break

    try:

        response = conversation.predict(
            input=user_input
        )

        print("\nAI:")
        print(response)
        print()

    except Exception as e:
        print("Error:", e)