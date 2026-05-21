import os
import base64
from flask import Flask, render_template, request, jsonify, Response
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from rag_engine import build_or_refresh_vector_store, get_existing_vector_store

app = Flask(__name__)
UPLOAD_FOLDER = './data'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Hardware-aligned inference loading
def get_llm():
    return Ollama(
        base_url="http://localhost:11434", 
        model="phi3",
        temperature=0.0,    
        num_ctx=2048,       
        num_thread=2        # Calibrated directly to your 2-core physical setup
    )

llm = get_llm()

def get_rag_chain():
    retriever = get_existing_vector_store()
    if not retriever:
        return None
    
    raw_prompt = """Task: Use the following context to answer the question directly.
    Rules: Provide raw, concrete facts immediately. Do not say "Based on the context".

    Context: {context}
    Question: {question}
    Answer:"""
    prompt = ChatPromptTemplate.from_template(raw_prompt)
    
    return (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    user_query = data.get('message', '')

# Simple background router logic for fast execution
    if user_query.strip().startswith(("http://", "https://")):
        build_or_refresh_vector_store(web_urls=[user_query.strip()])
        return Response("✅ Web link successfully indexed into vector memory maps.")

    rag_chain = get_rag_chain()
    
    def generate_tokens():
        chain_engine = rag_chain if rag_chain else llm
        for chunk in chain_engine.stream(user_query):
            yield chunk

    return Response(generate_tokens(), mimetype='text/plain')

@app.route('/upload-doc', methods=['POST'])
def upload_doc():
    if 'file' not in request.files:
        return jsonify({"status": "error", "message": "Missing file boundary"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"status": "error", "message": "Empty file name"}), 400

    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)
    build_or_refresh_vector_store()
    return jsonify({"status": "success", "message": f"Successfully indexed {file.filename}"})

@app.route('/upload-camera', methods=['POST'])
def upload_camera():
    """Decodes live base64 web snapshot frames instantly on the host processor."""
    data = request.json
    img_data = data.get('image', '')
    if not img_data:
        return jsonify({"status": "error", "message": "No data data received"}), 400
        
    try:
        # Strip string prefix info if present
        if "base64," in img_data:
            img_data = img_data.split("base64,")[1]
            
        file_path = os.path.join(UPLOAD_FOLDER, f"camera_snap_{os.urandom(3).hex()}.jpg")
        with open(file_path, "wb") as f:
            f.write(base64.b64decode(img_data))
            
        build_or_refresh_vector_store()
        return jsonify({"status": "success", "message": "Camera snapshot content fully indexed!"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)