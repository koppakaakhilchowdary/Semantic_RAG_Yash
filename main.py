import os
import uuid
import warnings
import shutil
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from hdbcli import dbapi
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import LlamaCpp

load_dotenv()
warnings.filterwarnings("ignore")
app = FastAPI(title="SAP RAG Microservice")

try:
   conn = dbapi.connect(
       address=os.getenv("HANA_ADDRESS"),
       port=443,
       user="DBADMIN",
       password=os.getenv("HANA_PASSWORD")
   )
except Exception as e:
   print(f"Database connection failed: {e}")

print("Loading Embeddings Model...")
embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
print("Loading Qwen 2.5 Generative Model...")
MODEL_PATH = "./models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
llm = LlamaCpp(
   model_path=MODEL_PATH,
   temperature=0.1,
   max_tokens=128,
   n_ctx=2048,
   n_threads=2,
   verbose=False
)
print("All models loaded securely!")

class UserQuery(BaseModel):
   question: str

#To upload documents
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
   if not file.filename.endswith(".pdf"):
       raise HTTPException(status_code=400, detail="Only PDF files are supported.")
   filename = file.filename
   temp_file_path = f"./{filename}"
   try:
       # Save uploaded file temporarily to the local BAS/Container disk
       with open(temp_file_path, "wb") as buffer:
           shutil.copyfileobj(file.file, buffer)
       cursor = conn.cursor()
       # Safe Update: Delete old chunks from this specific file to prevent duplicates
       delete_sql = f"DELETE FROM RAG_DOCUMENTS_HF WHERE ID LIKE '{filename}_%'"
       cursor.execute(delete_sql)
       # Load and Split the PDF
       loader = PyPDFLoader(temp_file_path)
       documents = loader.load()
       splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
       chunks = splitter.split_documents(documents)
       # Embed and Push to HANA
       for chunk in chunks:
           chunk_id = f"{filename}_{uuid.uuid4()}"
           chunk_text = chunk.page_content
           vector_str = str(embeddings_model.embed_query(chunk_text))
           sql = """
               INSERT INTO RAG_DOCUMENTS_HF (ID, CHUNK_TEXT, VECTOR_EMBEDDING)
               VALUES (?, ?, TO_REAL_VECTOR(?))
           """
           cursor.execute(sql, (chunk_id, chunk_text, vector_str))
       conn.commit()
       return {"status": "success", "message": f"Successfully processed and uploaded {len(chunks)} chunks from {filename}."}
   except Exception as e:
       raise HTTPException(status_code=500, detail=str(e))
   finally:
       # Always clean up the temporary PDF file to save space
       if os.path.exists(temp_file_path):
           os.remove(temp_file_path)

# To ask questions.
@app.post("/ask")
def ask_bot(query: UserQuery):
   try:
       cursor = conn.cursor()
       question_vector_str = str(embeddings_model.embed_query(query.question))
       search_sql = f"""
           SELECT TOP 2 CHUNK_TEXT
           FROM RAG_DOCUMENTS_HF
           ORDER BY COSINE_SIMILARITY(VECTOR_EMBEDDING, TO_REAL_VECTOR('{question_vector_str}')) DESC
       """
       cursor.execute(search_sql)
       retrieved_rows = cursor.fetchall()
       if not retrieved_rows:
            return {"answer": "I don't have enough context in the database to answer that."}
       context = "\n---\n".join([row[0] for row in retrieved_rows])
       formatted_prompt = f"""<|im_start|>system
       You are a professional AI assistant.Answer the user's query strictly based on the context provided.If the context is not relavent to the question asked by the user, politely say that you don't have enough information.<|im_end|>
       <|im_start|>user
       Context:
       {context}
       Question:
       {query.question}<|im_end|>
       <|im_start|>assistant"""
       response = llm.invoke(
           formatted_prompt,
           stop=["<|im_end|>", "<|im_start|>", "user:", "Context:"]
       )
       return {"answer": response.strip()}
   except Exception as e:
       raise HTTPException(status_code=500, detail=str(e))