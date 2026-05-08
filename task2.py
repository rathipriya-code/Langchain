from langchain_huggingface.llms import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_core.prompts import PromptTemplate

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=50)
hf = HuggingFacePipeline(pipeline=pipe)
template = """
You are a knowledgeable AI assistant.

Answer the following question with correct and professionally and your answer should be concise and answer must be accurate.

Question: {question}

Answer:
"""
prompt = PromptTemplate.from_template(template)

chain = prompt | hf

question = "which is the national animal of india ?"

print(chain.invoke({"question": question}))