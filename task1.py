from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
 

hf = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    task="text-generation",
    pipeline_kwargs={"max_new_tokens": 50},
)




template = """
Answer the following question professionally.

Question: {question}

Answer: Give a professional answer.
"""

prompt = PromptTemplate.from_template(template)


chain = prompt | hf.bind(skip_prompt=True)


question = "Which is the national bird of India?"


result = chain.invoke({
    "question": question
})

print(result)


