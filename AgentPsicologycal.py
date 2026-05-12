import os
import ollama
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings # Versión actualizada

class AgentePsicologia:
    def __init__(self, archivo_pdf, modelo_llm="deepseek-r1:1.5b"):
        self.archivo_pdf = archivo_pdf
        self.modelo_llm = modelo_llm
        self.vectorstore = None
        
    def procesar_conocimiento(self):
        """
        Algoritmo RAG: Carga, fragmenta e indexa el contenido del PDF.
        """
        print(f"[*] Analizando bibliografía: {self.archivo_pdf}...")
        
        if not os.path.exists(self.archivo_pdf):
            print(f"[!] Error: El archivo {self.archivo_pdf} no existe.")
            return

        # 1. Carga del documento
        loader = PyPDFLoader(self.archivo_pdf)
        paginas = loader.load()
        
        # 2. Segmentación (Chunking) para no saturar el contexto del modelo
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=150
        )
        chunks = text_splitter.split_documents(paginas)
        
        # 3. Creación de Embeddings e Indexación en base de datos vectorial local
        print("[*] Generando base de datos vectorial indexada local...")
        try:
            self.vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=OllamaEmbeddings(model="nomic-embed-text"),
                persist_directory="./db_psicologia"
            )
            print("[+] Base de conocimientos lista.\n")
        except Exception as e:
            print(f"[!] Error de conexión: Asegúrate de que Ollama esté corriendo.")
            print(f"Detalle: {e}")

    def consultar(self, pregunta):
        """
        Algoritmo de Recuperación y Generación (RAG).
        """
        if not self.vectorstore:
            return "Error: No hay conocimiento cargado."

        # 4. Búsqueda de similitud (Recupera los 3 fragmentos más relevantes)
        docs_relevantes = self.vectorstore.similarity_search(pregunta, k=3)
        contexto = "\n\n".join([doc.page_content for doc in docs_relevantes])
        
        # 5. Construcción del Prompt para el Agente
        prompt_agente = f"""
        Actúa como un experto en psicología clínica. 
        Responde la siguiente pregunta basándote exclusivamente en el contexto del libro proporcionado.
        Si la información no está en el texto, indícalo.

        CONTEXTO:
        {contexto}

        PREGUNTA:
        {pregunta}
        """
        
        print(f"[*] El agente está consultando en el DSM-5...")
        try:
            respuesta = ollama.chat(model=self.modelo_llm, messages=[
                {'role': 'user', 'content': prompt_agente},
            ])
            return respuesta['message']['content']
        except Exception as e:
            return f"Error al generar respuesta: {e}"

# --- BLOQUE DE EJECUCIÓN PARA EL VIDEO ---
if __name__ == "__main__":
    # Nombre del archivo que mencionaste en tus logs
    NOMBRE_PDF = "dsm5.pdf" 
    
    agente = AgentePsicologia(NOMBRE_PDF)
    
    # Paso 1: Ingesta de datos
    agente.procesar_conocimiento()
    
    # Paso 2: Consulta de prueba
    if agente.vectorstore:
        pregunta = "¿Cuáles son los criterios diagnósticos principales mencionados en este fragmento?"
        resultado = agente.consultar(pregunta)
        
        print("\n" + "="*30)
        print("RESULTADO DEL AGENTE:")
        print("="*30)
        print(resultado)
