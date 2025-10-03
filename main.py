# This is a sample Python script.

# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.


from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

model = OllamaLLM(model="llama3.2")
template = """
    You are an expert in answering question about a pizza restaurant
    Here are some relevant reviews: {reviews}
    
    Here is the question to answer: {question}
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model
result = chain.invoke({"reviews": [], "question": "What is the best pizza place in town?"})
print(result)
# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    pass
    # print_hi('PyCharm')

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
