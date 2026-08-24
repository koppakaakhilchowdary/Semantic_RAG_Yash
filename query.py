import os
import warnings
from transformers import pipeline, AutoModelForCausalLM
from dotenv import load_dotenv
from hdbcli import dbapi
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import LlamaCpp
load_dotenv()
warnings.filterwarnings("ignore")

conn = dbapi.connect(
    address= os.getenv("HANA_ADDRESS"),
    port = 443,
    user = "DBADMIN",
    password = os.getenv("HANA_PASSWORD")
)

cursor = conn.cursor()
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

model_path = "./models/qwen2.5-0.5b-instruct-q4_k_m.gguf"

llm =  LlamaCpp(model_path = model_path,max_tokens = 128,temperature = 0.1, threads = 2, verbose=False)
# pipe = pipeline("text-generation", model = "HuggingFaceTB/SmolLM2-135M-Instruct", 
#                 max_new_tokens = 150, max_length = None, truncation = True,
#                 return_full_text = False)

print("success in downloading models")

# llm = HuggingFacePipeline(pipeline = pipe)

def ask_bot(user_question):
    question_vector = embeddings.embed_query(user_question)
    question_vector_str = str(question_vector)
    search_sql = f"""SELECT TOP 2 CHUNK_TEXT FROM RAG_DOCUMENTS_HF
                ORDER BY COSINE_SIMILARITY(VECTOR_EMBEDDING, TO_REAL_VECTOR('{question_vector_str}'))
                DESC"""
    cursor.execute(search_sql)
    retrieved_rows = cursor.fetchall()
    context = "\n---\n".join([row[0] for row in retrieved_rows])
    # print(context)
    # prompt = " You are an expert AI assistant. Answer the user's query strictly based on the context provided.If the context is not relavent to the question asked by the user, politely say that you don't have enough information."
    # formatted_prompt = f"""<|system|>
    # {prompt}
    # <|user|>
    # Context: {context}
    # question: {user_question}
    # <|assistant|>
    # Answer:"""
    formatted_prompt = f"""<|im_start|>system
    You are a professional AI assistant.Answer the user's query strictly based on the context provided.If the context is not relavent to the question asked by the user, politely say that you don't have enough information.<|im_end|>
    <|im_start|>user
    Context:
    {context}
    Question:
    {user_question}<|im_end|>
    <|im_start|>assistant
    """
    # response = llm.invoke(formatted_prompt)
    response = llm.invoke(
       formatted_prompt,
       stop=["<|im_end|>", "<|im_start|>"]
   )
    return response.strip()

if __name__=="__main__":
    test_question = "What is SAP HANA Cloud Vector Engine?"
    print(f"Question: {test_question}")
    answer = ask_bot(test_question)
    print(f"Answer is: {answer}")