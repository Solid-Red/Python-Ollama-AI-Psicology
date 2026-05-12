import os
import ollama
import time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

# =================================================================
# ESTRUCTURA DEL AGENTE BASADA EN DIAGRAMA DE CAPAS Y PEAS
# =================================================================

class AgentePsicologico:
    def __init__(self, pdf_path):
        # --- CAPA DE MEMORIA (STORAGE) ---
        self.pdf_path = pdf_path
        self.vector_db_path = "./base_conocimiento_semantica"
        self.modelo_llm = "tinyllama"
        self.modelo_embed = "nomic-embed-text"
        self.memoria_corto_plazo = [] # Historial de la sesión
        self.db = None

    def capa_percepcion_entrada(self, entrada_usuario):
        """
        SENSORS: Captura de texto y análisis inicial.
        """
        # Aquí podrías añadir lógica de análisis de sentimiento
        print(f"\n[SENSORS] Entrada recibida: '{entrada_usuario}'")
        return entrada_usuario.strip()

    def inicializar_agente(self):
        """
        Prepara la Base de Conocimiento Semántica (Capa de Memoria).
        """
        print("[*] Iniciando Fase de Configuración del Entorno (Environment)...")
        
        if not os.path.exists(self.pdf_path):
            print(f"[!] ERROR: No se encuentra el sensor de datos: {self.pdf_path}")
            return False

        try:
            # Procesamiento de documentos (Tokenización y Fragmentación)
            loader = PyPDFLoader(self.pdf_path)
            docs = loader.load()
            
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            chunks = splitter.split_documents(docs)

            # Capa de Memoria: Almacenamiento Semántico
            print("[*] Generando Base de Conocimiento Semántica...")
            self.db = Chroma.from_documents(
                documents=chunks,
                embedding=OllamaEmbeddings(model=self.modelo_embed),
                persist_directory=self.vector_db_path
            )
            print("[+] Agente Inicializado. Rendimiento (Performance) optimizado.")
            return True
        except Exception as e:
            print(f"[!] ERROR DE CONEXIÓN: ¿Ollama está encendido?\nDetalle: {e}")
            return False

    def capa_cognitiva_procesamiento(self, consulta):
        """
        MOTOR DE RAZONAMIENTO Y GESTOR DE DIÁLOGO.
        """
        if not self.db:
            return "Memoria no disponible."

        # 1. Recuperador de Contexto (RAG)
        print("[*] Capa Cognitiva: Recuperando contexto relevante (RAG)...")
        relacionados = self.db.similarity_search(consulta, k=3)
        contexto_libros = "\n".join([d.page_content for d in relacionados])

        # 2. Filtro Ético y Motor de Razonamiento (LLM)
        # Aquí integramos el historial (Memoria de Corto Plazo)
        prompt_sistema = f"""
        SISTEMA: Actúa como un Agente Psicológico Clínico.
        FILTRO ÉTICO: Si detectas crisis, sugiere ayuda profesional.
        CONTEXTO SEMÁNTICO (DSM-5): {contexto_libros}
        MEMORIA CORTO PLAZO: {self.memoria_corto_plazo[-2:] if self.memoria_corto_plazo else "Nula"}
        """

        print(f"[*] Motor de Razonamiento ({self.modelo_llm}) procesando...")
        try:
            response = ollama.chat(model=self.modelo_llm, messages=[
                {'role': 'system', 'content': prompt_sistema},
                {'role': 'user', 'content': consulta}
            ])
            
            respuesta_texto = response['message']['content']
            
            # Actualización de memoria (Capa de Salida)
            self.memoria_corto_plazo.append({"q": consulta, "a": respuesta_texto})
            return respuesta_texto
        except Exception as e:
            return f"Error en Motor de Razonamiento: {e}"

    def capa_salida_actuadores(self, respuesta):
        """
        ACTUATORS: Entrega de resultados al Receptor del Mensaje.
        """
        print("\n[ACTUATORS] Enviando respuesta a pantalla...")
        print("-" * 50)
        print(respuesta)
        print("-" * 50)

# =================================================================
# BLOQUE DE DEBUG Y EJECUCIÓN (AUDITORÍA)
# =================================================================

if __name__ == "__main__":
    # 1. Definir Entorno (Environment)MR5-breviado.pdf
    mi_agente = AgentePsicologico("MR5-breviado.pdf")

    # 2. Inicializar (Verificar Sensores y Memoria)
    if mi_agente.inicializar_agente():
        
        # 3. Ciclo de Interacción (Percepción -> Cognición -> Actuación)
        while True:
            usuario = input("\n[Entrada del usuario] > ")
            if usuario.lower() in ['salir', 'exit', 'bye']:
                break
            
            # Ejecución del Algoritmo del Agente
            entrada = mi_agente.capa_percepcion_entrada(usuario)
            resultado = mi_agente.capa_cognitiva_procesamiento(entrada)
            mi_agente.capa_salida_actuadores(resultado)
