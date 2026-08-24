# import os
# from dotenv import load_dotenv
# from hdbcli import dbapi
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_core.documents import Document
# # from langchain_community.vectorstores import HanaDB
# load_dotenv()

# connection = dbapi.connect(
#     address = os.getenv("HANA_HOST"),
#     port = os.getenv("HANA_PORT"),
#     user = os.getenv("HANA_USER"),
#     password= os.getenv("HANA_PASSWORD")
# )

# cursor = connection.cursor();

# cursor.execute("SELECT SCHEMA_NAME, TABLE_NAME FROM TABLES WHERE TABLE_NAME LIKE '%DATA_V1%'")
# exact_schema = None
# exact_table = None
# for row in cursor.fetchall():
#     exact_schema = row[0]
#     exact_table = row[1]
# print(exact_table)

# embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# # # vector_store = HanaDB(
# # #     connection = connection,
# # #     embedding= embeddings,
# # #     table_name = "DATA_V2",
# # #     content_column = "CONTENT",
# # #     metadata_column = "METADATA",
# # #     vector_column = "VECTOR_EMBEDDING"
# # # )

# data = ["The 2026 Q1 focuses entirely on Agentic AI and RAG pipelines.",
# "Employees are permitted to expense upto 50 dollars per month for home internet.",
# "SAP is growing fastly at rapid pace."]

# for i,text in enumerate(data):
#     vector = embeddings.embed_query(text)
#     vector_str = f"[{','.join(map(str,vector))}]"
#     sql = f"""
#     INSERT INTO "{exact_schema}"."{exact_table}" ("ID","CONTENT","METADATA","VECTOR_EMBEDDING")
#     VALUES (?,?,?,TO_REAL_VECTOR(?))
#     """
#     cursor.execute(sql,(str(i),text,'{"source":"internal"}', vector_str))
# connection.commit()
# # # docs = [Document(page_content=text, metadata = {"source":"internal_policy"}) for text in data]
# # # vector_store.add_documents(docs)
# print("success")
import os
import uuid
from dotenv import load_dotenv
from hdbcli import dbapi
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
load_dotenv()

conn = dbapi.connect(
    address= os.getenv("HANA_ADDRESS"),
    port = 443,
    user = "DBADMIN",
    password = os.getenv("HANA_PASSWORD")
)

cursor = conn.cursor()
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
pdf_path = "Generative AI Hub.pdf"
file_name = os.path.basename(pdf_path)
print("Loading success")

delete_sql = f"DELETE FROM RAG_DOCUMENTS_HF WHERE ID LIKE '{file_name}_%'"
cursor.execute(delete_sql)
conn.commit()
print(f"Cleared any old versions of {file_name} from the database.")

Loader = PyPDFLoader(pdf_path)
documents = Loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size = 500, chunk_overlap = 75)
chunks = splitter.split_documents(documents)
print(f"PDF split into {len(chunks)} chunks")

for chunk in chunks:
    chunk_id = f"{file_name}_{uuid.uuid4()}"
    chunk_text = chunk.page_content
    vector = embeddings.embed_query(chunk_text)
    vector_str = str(vector)
    sql  = """INSERT INTO RAG_DOCUMENTS_HF(ID, CHUNK_TEXT, VECTOR_EMBEDDING)
            VALUES (?,?, TO_REAL_VECTOR(?))"""
    cursor.execute(sql,(chunk_id,chunk_text,vector_str))
conn.commit()
print("Successfully added {len(chunks)} chunks from {file_name} to SAP HANA Cloud.")
