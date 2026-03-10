from langchain_groq import ChatGroq
from vector_database import faiss_db
from langchain_core.prompts import ChatPromptTemplate

# NEW imports for Ollama
from langchain_ollama import ChatOllama

#step 1: setup LLM(use Deepseek R1 with Ollama)
llm_model = ChatOllama(
    model="deepseek-r1:1.5b",
    base_url="http://localhost:11434",  # default Ollama URL
    temperature=0
)

#step 2: Retrieve Docs jo ka similar hon ga
def retrieve_docs(query):
   return faiss_db.similarity_search(query)

#bohat sara meta data bhi include ho ga , page num , chunks , and etc
def get_context(documents):
    context="\n\n".join([doc.page_content for doc in documents])
    return context  #  2 lines ki space da ka sara doc ak sath da do ,

#step 3: Answer Question
#first we create system prompt
custom_prompt_template=  """" use the pieces of information provide in the context to answer
user's question.if you dont know the answer, just say that you dont try to 
make up an answer.Dont provide anything out of the given context
Question: {question}
Context: {context}
Answer:
"""  # ya wala prompt llm ko jya ga , or llm us ki reasoning capabilities ko use kr ka ans kra ga

def answer_query(documents,model,query):
   #sab sa pahla hum context get krain ga
   context = get_context(documents)
   prompt = ChatPromptTemplate.from_template(custom_prompt_template)
   chain = prompt | model      #is prompt kis model ma pipe krna ha
   return chain.invoke({"question":query,"context": context})

#question="if a government forbids the right to assemble peacefully which articles are violted and why ?"
#retrieved_docs = retrieve_docs(question)

#print("AI Lawyer:", answer_query(documents=retrieved_docs, model=llm_model, query=question))
