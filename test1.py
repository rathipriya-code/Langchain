from langchain_anthropic import ChatAnthropic 
from langchain.agents import create_agent
from langchain.tools import tool


model = ChatAnthropic(model="claude-haiku-4-5-20251001")
@tool
def get_Indian_national_bird() -> str:
    """Get the Indian national bird."""
    return "The Indian national bird is the peacock."
@tool
def get_Indian_national_animal() -> str:
    """Get the Indian national animal."""
    return "The Indian national animal is the tiger."
@tool
def get_Indian_national_fruit() -> str:
    """Get the Indian national fruit."""
    return "The Indian national fruit is the mango."
@tool
def get_Indian_national_flower() -> str:
    """Get the Indian national flower."""
    return "The Indian national flower is the lotus."
@tool
def get_Indian_national_tree() -> str:
    """Get the Indian national tree."""
    return "The Indian national tree is the banyan tree."
@tool
def get_Indian_national_song() -> str:
    """Get the Indian national song."""
    return "The Indian national song is 'Vande Mataram'."
@tool
def get_Indian_national_sport() -> str:
    """Get the Indian national sport."""
    return "The Indian national sport is field hockey."
tools = [
    get_Indian_national_bird,
    get_Indian_national_animal,
    get_Indian_national_fruit,
    get_Indian_national_flower,
    get_Indian_national_tree,
    get_Indian_national_song,
    get_Indian_national_sport
]
agent = create_agent(model, tools=tools, system_prompt = """
You are an expert in assissting Indian national symbols.

Guidelines:
- use tools, and give correct answer.
- give an correct answer and talk with an professional and polite tone.
- always make sure to provide answer in a professional way. 
- your way of english should be very professional.
- if the user question is not matched your tools means then give a answer like "your question is not a matchable one ".

Output format:
- Give only the final answer (don't give extra expalantion or anyother words.)
- always give a answer as a json file format like eg: {
    "answer": "The Indian national sport is field hockey"
""")
input_query = {
    "role": "user",
    "content": "Which is our national dress code?",
}

result = agent.invoke({"messages": [input_query]})
final_msg = result["messages"][-1].content

if isinstance(final_msg, list):
    output = final_msg[0].get("text", "")
else:
    output = final_msg

print(output)