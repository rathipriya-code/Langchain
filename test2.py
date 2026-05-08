from langchain_anthropic import ChatAnthropic
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver


model = ChatAnthropic(model="claude-haiku-4-5-20251001")
memory = InMemorySaver()

@tool 
def add_numbers(num1: int, num2: int)->int:
    """Add two numbers."""
    return num1 + num2
@tool
def mul_numbers(num1: int, num2: int)->int:
    """Multiply two numbers."""
    return num1 * num2
@tool
def sub_numbers(num1: int, num2: int)->int:
    """Subtract two numbers."""
    return num1 - num2
@tool
def div_numbers(num1: int, num2: int)->int:
    """Divide two numbers."""
    return num1 / num2
tools = [add_numbers, mul_numbers, sub_numbers, div_numbers]
agent = create_agent(model, tools=tools, checkpointer = memory, system_prompt = """
                     Assume you are an expert in mathematics and you have to answer the user question in correct way by using the tools provided to you. 
                        Guidelines:
                        - use tools, which are provided to you, and give an correct answer 
                        - if the user question is like "what is the sum of A and B ? or "what is the sum of & and * ? means then you have to throw a error message to the user like "only numbers are valid and applicable and no alphabets and special characters are applicable"
                        - if the users question is not in number means then throw an error message to the user like "your question is invalidable one so, pls give an valid question"
                        - always make sure to provide answer in a professional way.
                        output format :
                        eg: " the sum of 2 and 3 is 5"
                     """)

def main(query):

    input_query = {
    "role": "user",
    "content": query,
    }
    result = agent.invoke({"messages": [input_query]}, config={"configurable": {"thread_id": "user1"}})
    final_msg = result["messages"][-1].content

    if isinstance(final_msg, list):
        output = final_msg[0].get("text", "") # it gets only the 0 th index value or if you use  output = " ".join([item.get("text", "") for item in final_msg]) -> then you can get all texts not only 0 th index values.
    else:
        output = final_msg

    print(output)

while True:
    user_input = input("Enter your question: ")
    main(user_input)
    if user_input.lower() == "exit":
        print("Exiting the program.")
        break
    
