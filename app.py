import os
import re
import numpy as np
import uuid
import requests
import warnings
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from hdbcli import dbapi
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import json
import requests
from langgraph.graph import StateGraph, END
from typing import TypedDict
from gen_ai_hub.proxy.langchain.init_models import init_embedding_model, init_llm
from numpy.linalg import norm #For our new cosine similarity function in our intent parsing

load_dotenv()
warnings.filterwarnings("ignore")
app = Flask(__name__)

CORS(app, resources = {r"/*": {"origins": "*"}}, supports_credentials = True)

try:
   conn = dbapi.connect(
       address=os.getenv("HANA_ADDRESS",""),
       port=443,
       user="DBADMIN",
       password=os.getenv("HANA_PASSWORD", ""),
   )
   print("Successfully connected to the HANA database.")
except Exception as e:
   print(f"Database connection failed: {e}")

print("Loading Embeddings Model from SAP AI Core...")
# embeddings_model = HuggingFaceEmbeddings(model_name='./local_model') #offline
# embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2") #Online
embeddings_model = init_embedding_model('text-embedding-ada-002')
print("Loading Generative AI Model from SAP AI Core...")
# MODEL_PATH = "./models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
# model_id = "Qwen/Qwen2.5-0.5B-Instruct" #If cloud foundry able to download the model online use this
# model_id = './local_smollm' #If the cloud foundry not able to download online, use this one.
# tokenizer = AutoTokenizer.from_pretrained(model_id)
# model = AutoModelForCausalLM.from_pretrained(model_id, device_map="cpu")

# pipe = pipeline("text-generation", model= model, tokenizer = tokenizer, max_new_tokens = 60,
#                 temperature = 0.1, return_full_text = False)

# llm = HuggingFacePipeline(pipeline=pipe)
llm = init_llm(
    'gpt-4o',
    temperature= 0.1,
    max_tokens=60
)
print("All models loaded securely!")

# envi = AppEnv()
def get_xsuaa_token():
    vcap_env = os.environ.get("VCAP_SERVICES")
    if not vcap_env:
        print("Debug: VCAP_SERVICES environment variable is not set.")
        return None
    try:
        services = json.loads(vcap_env)
        xsuaa_creds = services['xsuaa'][0]['credentials']
        client_id = xsuaa_creds['clientid']
        client_secret = xsuaa_creds['clientsecret']
        token_url = f"{xsuaa_creds['url']}/oauth/token"
        response = requests.post(token_url, data={'grant_type': 'client_credentials'}, auth=(client_id, client_secret), timeout=10)
        response.raise_for_status()
        return response.json().get('access_token')
    except Exception as e:
        print(f"Error fetching XSUAA token: {e}")
        return None
    # xsuaa_service = envi.get_service(label="xsuaa")
    # if not xsuaa_service:
    #     print("Debug: XSUAA service not found in the environment.")
    #     return None
    # credentials = xsuaa_service.credentials
    # client_id = credentials.get('clientid')
    # client_secret = credentials.get('clientsecret')
    # url = credentials.get('url')
    # token_url = f"{url}/oauth/token"
    # payload = {'grant_type': 'client_credentials'}
    # try:
    #     response = requests.post(token_url, data = payload, auth =(client_id, client_secret), timeout=10)
    #     response.raise_for_status()
    #     return response.json().get('access_token')
    # except Exception as e:
    #     print(f"Error fetching XSUAA token: {e}")
    #     return None

class HuggingFaceNLPEngine:
   def __init__(self):
    #    self.model = SentenceTransformer('all-MiniLM-L6-v2')
       self.intent_examples = {
           "greet": ["Hi", "Hello", "Good morning", "Greetings"],
           "goodbye": ["Bye", "Exit", "Logout", "See ya"],
           "help": ["Help", "What can you do?", "Support", "Show commands","Show menu"],
           "get_customer_info": ["Show Client details", "Customer info", "Client data"],
           "get_sales_orders": ["Show Sales order", "Order status"],
           "check_stock": ["Check material inventory", "Show stock", "Availability"]
       }
       self.intents = []
       self.phrases = []
       for intent, examples in self.intent_examples.items():
           for example in examples:
               self.intents.append(intent)
               self.phrases.append(example)
    #    self.phrase_embeddings = self.model.encode(self.phrases, convert_to_tensor=True)
       self.phrase_embeddings = np.array(embeddings_model.embed_documents(self.phrases))
   def extract_entity(self, text):
       patterns = {
           "material_id": r"\bMAT(?:[-_\s]+[A-Z0-9_]+|\d+)\b",
           "sales_order": r"\bS[O0](?:[-_\s]+[A-Z0-9_]+|\d+)\b",
           "customer_id": r"\bCUST(?:[-_\s]+[A-Z0-9_]+|\d+)\b"
       }
       extracted_entities = {}
       for entity_type, pattern in patterns.items():
           match = re.search(pattern, text, re.IGNORECASE)
           if match:
               raw_value = match.group().upper()
               if entity_type == "Sales order":
                   raw_value = raw_value.replace("S0", "SO")
               prefix_matcher = r"^(MAT|CUST|SO)[-_\s]*"
               match_prefix = re.match(prefix_matcher, raw_value)
               if match_prefix:
                   actual_prefix = match_prefix.group(1)
                   id_part = raw_value[match_prefix.end():]
                   clean_value = f"{actual_prefix}-{id_part}"
               else:
                   clean_value = raw_value
               extracted_entities[entity_type] = clean_value
       return extracted_entities
   def process(self, text):
       entities = self.extract_entity(text)
    #    query_embedding = self.model.encode(text, convert_to_tensor=True)
       query_embedding = np.array(embeddings_model.embed_query(text))
    #    cosine_scores = util.cos_sim(query_embedding, self.phrase_embeddings)[0]
       cosine_scores = np.dot(self.phrase_embeddings, query_embedding)/ (
        norm(self.phrase_embeddings, axis=1)*norm(query_embedding)
       )
       best_match_index = np.argmax(cosine_scores)
       confidence = cosine_scores[best_match_index]
       predicted_intent = self.intents[best_match_index]
       print(predicted_intent)
    #    if confidence < 0.35:
        #    predicted_intent = "unknown"
       return {
           "confidence": round(float(confidence), 2),
           "entities": entities,
           "intent": predicted_intent
       }
nlp_engine = HuggingFaceNLPEngine()
@app.route('/parse', methods=['POST'])
def parse_query():
   data = request.json
   if not data or 'query' not in data:
       return jsonify({"error": "Missing 'query' field"}), 400
   user_query = data['query']
   result = nlp_engine.process(user_query)
   return jsonify(result)


#To upload the files
@app.route("/upload", methods=["POST"])
def upload_document():
   # Check if the post request has the file part
   if 'file' not in request.files:
       return jsonify({"error": "No file part provided in the request."}), 400
   file = request.files['file']
   if file.filename == '':
       return jsonify({"error": "No selected file."}), 400
   if not file.filename.lower().endswith(".pdf"):
       return jsonify({"error": "Only PDF files are supported."}), 400
   filename = secure_filename(file.filename)
   temp_file_path = f"./{filename}"
   try:
       file.save(temp_file_path)
       cursor = conn.cursor()
       delete_sql = f"DELETE FROM RAG_DOCUMENTS_HF WHERE ID LIKE '{filename}_%'"
       cursor.execute(delete_sql)
       loader = PyPDFLoader(temp_file_path)
       documents = loader.load()
       splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
       chunks = splitter.split_documents(documents)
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
       return jsonify({"status": "success", "message": f"Successfully processed and uploaded {len(chunks)} chunks from {filename}."}), 200
   except Exception as e:
       return jsonify({"error": str(e)}), 500
   finally:
       if os.path.exists(temp_file_path):
           os.remove(temp_file_path)

#To ask the questions
@app.route("/ask", methods=["POST"])
def ask_bot():
    data = request.get_json()
    if not data or 'question' not in data:
        return jsonify({"error": "A JSON payload containing a 'question' key is required."}), 400
    question = data['question']
    try:
        cursor = conn.cursor()
        question_vector = embeddings_model.embed_query(question)
        question_vector_str = str(question_vector)

        cache_check_sql = f"""
                SELECT TOP 1 AI_ANSWER, 
                COSINE_SIMILARITY(QUESTION_VECTOR, TO_REAL_VECTOR('{question_vector_str}'))
                as SIMILARITY
                FROM FAQ_CACHE
                ORDER BY SIMILARITY DESC
        """
        cursor.execute(cache_check_sql)
        cache_result = cursor.fetchone()
        if cache_result and cache_result[1]>0.95:
            print("CACHE HIT! Serving response fom HANA Cache.")
            return jsonify({"answer": cache_result[0]}), 200
        print("CACHE MISS! Generating from the PDF.")
        search_sql = f"""
            SELECT TOP 5 CHUNK_TEXT, 
            COSINE_SIMILARITY(VECTOR_EMBEDDING, TO_REAL_VECTOR('{question_vector_str}')) as SCORE
            FROM RAG_DOCUMENTS_HF
            ORDER BY SCORE DESC
        """
        cursor.execute(search_sql)
        retrieved_rows = cursor.fetchall()
        if not retrieved_rows:
            return jsonify({"answer": "I don't have enough context in the database to answer that."}), 200
        context = "\n---\n".join([row[0] for row in retrieved_rows])
        # print(context)
        formatted_prompt = f"""System: You are a professional AI assistant.Answer the user's query strictly based on the context provided.If the context is not relavent to the question asked by the user, politely say that you don't have enough information.
       User:
       Context:
       {context}
       Question:
       {question}
       Assistant:"""
        response = llm.invoke(
            formatted_prompt
        )
        answer_text = response.content
        response = answer_text.strip()
        new_cache_id = str(uuid.uuid4())
        safe_question = question.replace("'","''")
        safe_answer = response.replace("'","''")
        insert_cache_sql = f"""INSERT INTO FAQ_CACHE (ID, QUESTION_TEXT, QUESTION_VECTOR, AI_ANSWER)
        VALUES('{new_cache_id}','{safe_question}',TO_REAL_VECTOR('{question_vector_str}'),'{safe_answer}')
        """
        cursor.execute(insert_cache_sql)
        conn.commit()
        return jsonify({"answer": answer_text}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/ask_agent", methods=["POST"])
def ask_agent():
    data = request.get_json()
    if not data or 'question' not in data:
        return jsonify({"error": "Question is required."}),400
    question  = data['question']
    sap_data = data.get('sap_data')
    try:
        if sap_data:
            prompt = f"""System: You are a professional SAP AI assistant. Answer the user's query clearly and concisely using ONLY the provided SAP JSON data.
            User:
            S/4HANA Data: {sap_data}
            User Question: {question}
            Assistant:"""
            response = llm.invoke(prompt)
            answer_text = response.content
            return jsonify({"answer": answer_text}),200
        else:
            prompt = f"""System: You are an intent classification AI. Read the user's query and decide what data is needed.
            - If they ask about a Sales Order, reply strictly with this JSON: {{"tool": "SalesOrder", "id": "<order_number>"}}
            - If they ask about a Purchase Order, reply strictly with this JSON: {{"tool": "PurchaseOrder", "id": "<order_number>"}}
            - If neither, reply with: {{"tool": "None", "id": "None"}}
            Do not include any other text or markdown formatting. Output pure JSON only.
            User:
            {question}
            Assistant:"""
            response = llm.invoke(prompt)
            answer_text = response.content
            return jsonify({"intent_json": answer_text}), 200
    except Exception as e:
        print(f"Agent routing error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/classify_sap_intent", methods=["POST"])
def classify_sap_intent():
    data = request.get_json()
    if not data or "question" not in data:
        return jsonify({"error": "Question is required."}),400
    question = data["question"].strip()
    try:
        q_lower = question.lower()
        sales_keywords = ["sales order", "sale order", "so ", "salesorder"]
        purchase_keywords = ["purchase order", "po ", "purchaseorder"]
        number_matches = re.findall(r"\b\d+\b",question)
        if any(keyword in q_lower for keyword in sales_keywords):
            order_id = number_matches[0] if number_matches else "None"
            return jsonify({
                "tool": "SalesOrder",
                "id": order_id,
                "confidence": 0.95,
                "method": "rule"
            }), 200
        if any(keyword in q_lower for keyword in purchase_keywords):
            order_id = number_matches[0] if number_matches else "None"
            return jsonify({
                "tool": "PurchaseOrder",
                "id": order_id,
                "confidence": 0.95,
                "method": "rule"
            }), 200
        
        prompt = f"""System: You are an SAP intent classification assistant.
        Classify the user question into exactly one of these tools:
        1.SalesOrder
        2.PurchaseOrder
        3.None

        Return only valid JSON in this format:
        {{"tool": "SalesOrder", "id":"<order_number>"}}
        or
        {{"tool":"PurchaseOrder", "id":<order_number>"}}
        or
        {{"tool": "None", "id": "None"}}
        Rules:
        - If the user asks about sales order, use SalesOrder.
        - If the user asks about purchase order or PO, use PurchaseOrder.
        - If order number is missing, keep id as "None".
        - Do not add markdown.
        - Do not add explanation.
        User:
        {question}
        Assistant:"""
        response = llm.invoke(prompt).strip()
        response = response.content
        json_match = re.search(r"\{.*\}",response, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group())
            return jsonify(parsed), 200
        return jsonify({
            "tool": "None",
            "id": "None",
            "confidence": 0.0,
            "method": "fallback"
        }), 200
    except Exception as e:
        print(f"SAP intent classification error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/format_sap_answer", methods=["POST"])
def format_sap_answer():
    data = request.get_json();
    if not data or "question" not in data or "sap_data" not in data:
        return jsonify({"error": "question and sap_data are required."}), 400
    question = data["question"]
    sap_data = data["sap_data"]
    tool = data.get("tool", "SAP")
    object_id = data.get("id", "")
    source = data.get("source","SAP S/4HANA OData")

    try:
        prompt = f"""<System: You are a professional SAP Assistant.
        Answer the user's question using ONLY the SAP JSON data provided.
        Do not invent missing values with hallucinations.
        If a field is missing or it is not available in the SAP response.
        Keep the answer conscise and business friendly.
        At the end, include the source
        User:
        User Question:
        {question}
        SAP Object Type:
        {tool}
        SAP Object ID:
        {object_id}
        SAP JSON data:
        {json.dumps(sap_data,indent=2)}
        Source:
        {source}
        Assistant:"""
        response = llm.invoke(prompt)
        final_answer = response.content
        if "Source" not in final_answer:
            final_answer += f"\n\nSource: {source}"
        return jsonify({
            "answer": final_answer,
            "source": source,
            "tool": tool,
            "id":object_id
        }), 200
    except Exception as e:
        print(f"SAP answer formatting error: {e}")
        return jsonify({"error": str(e)}), 500


class AgentState(TypedDict):
    question: str
    session_id: str
    tool_name: str
    order_id: str
    sap_data: str
    final_answer: str

def agent_classifier(state: AgentState):
    question = state["question"]
    prompt = f"""System: You are an intent classification AI. Read the user's query and decide what data is needed.
    - If they ask about a Sales Order, reply strictly with this JSON: {{"tool": "SalesOrder", "id": "<order_number>"}}
    - If they ask about a Purchase Order, reply strictly with this JSON: {{"tool": "PurchaseOrder", "id": "<order_number>"}}
    - If neither, reply with: {{"tool": "None", "id": "None"}}
    Do not include any other text or markdown formatting. Output pure JSON only.
    User:
    {question}
    Assistant:"""
    response = llm.invoke(prompt)
    answer_text = response.content
    try:
        data = json.loads(answer_text)
        # print(f"Agent classified tool: {data.get('tool','None')}, order_id: {data.get('id','None')}")
        return {"tool_name": data.get("tool","None"), "order_id":data.get("id","None")}
    except Exception:
        return {"tool_name": "None", "order_id": "None"}
    
def execute_sap_tool(state:AgentState):
    tool_name = state["tool_name"]
    order_id = state["order_id"]

    CAP_LOCAL_API_URL = os.getenv("CAP_LOCAL_API_URL")
    print(CAP_LOCAL_API_URL)
    sap_payload = ""
    token = get_xsuaa_token()
    if token:
        print("Successfully obtained XSUAA token.")
        headers={"Authorization": f"Bearer {token}","Content-Type": "application/json"}
    else:
        print("Failed to obtain XSUAA token. Using Basic Auth as fallback.")
        headers={"Authorization": "Basic alice:","Content-Type": "application/json"}
    try:
        if tool_name == "SalesOrder":
            url = f"{CAP_LOCAL_API_URL}/getSalesOrder(orderId='{order_id}')"
            response = requests.get(url,headers = headers, timeout=30)
            print(f"CAP Service Response Status: {response.status_code}")
            sap_payload = response.text
        elif tool_name == "PurchaseOrder":
            url = f"{CAP_LOCAL_API_URL}/getPurchaseOrder(orderId='{order_id}')"
            response = requests.get(url, headers=headers, timeout=30)
            print(f"CAP Service Response Status: {response.status_code}")
            print(f"CAP Service Response: {response.text}")
            sap_payload = response.text
    except Exception as e:
        sap_payload = f"Error calling CAP service: {str(e)}"
    return {"sap_data": sap_payload}

def synthesize_response(state:AgentState):
    question = state["question"]
    sap_data = state["sap_data"] if state["sap_data"] else "No SAP data available."
    prompt = f"""System: You are a professional SAP AI assistant. Answer the user's query clearly and concisely using ONLY the provided SAP JSON data.
    User:
    S/4HANA Data: {sap_data}
    User Question: {question}
    Assistant:"""
    response = llm.invoke(prompt)
    res = response.content
    return {"final_answer": res}

def route_decision(state:AgentState):
    if state["tool_name"] in ["SalesOrder", "PurchaseOrder"] and state["order_id"]!=None:
        return "execute_tool"
    return "synthesize"

workflow = StateGraph(AgentState)
workflow.add_node("classifier",agent_classifier)
workflow.add_node("execute_tool", execute_sap_tool)
workflow.add_node("synthesize", synthesize_response)

workflow.set_entry_point("classifier")
workflow.add_conditional_edges("classifier",route_decision, {
    "execute_tool": "execute_tool",
    "synthesize": "synthesize"
})
workflow.add_edge("execute_tool","synthesize")
workflow.add_edge("synthesize",END)

agentic_app = workflow.compile()


@app.route("/sap_agent",methods=["POST"])
def run_sap_agent():
    data = request.get_json()
    if not data or "question" not in data or "session_id" not in data:
        return jsonify({"error": "question and session_id are required."}), 400
    initial_state = {
        "question": data["question"],
        "session_id": data["session_id"],
        "tool_name": "",
        "order_id": "",
        "sap_data": "",
        "final_answer": ""
    }
    # print(f"Running agent for question: {data['question']} with session_id: {data['session_id']}")
    final_output = agentic_app.invoke(initial_state)
    return jsonify({"answer": final_output["final_answer"]}),200

if __name__ == "__main__":
   app.run(host="0.0.0.0", port=8000, debug=True)