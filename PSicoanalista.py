import ollama

class AgentePsicologoVirtual:
    def __init__(self, modelo="phi3.5"):
        # --- CAPA DE CONFIGURACIÓN (ENVIRONMENT) ---
        self.modelo = modelo
        self.memoria_corto_plazo = []
        
        # PROMPT INICIAL: Define el Filtro Ético y el Comportamiento Cognitivo
        self.prompt_identidad = """
        Eres un Agente Inteligente con rol de Psicólogo Clínico Empático.
        ESTRUCTURA DE RESPUESTA:
        1. Capa de Percepción: Valida la emoción del usuario.
        2. Capa Cognitiva: Analiza la situación desde una perspectiva profesional.
        3. Actuadores (Salida): Sugiere herramientas de afrontamiento o ejercicios.
        
        FILTRO DE SEGURIDAD: Si detectas ideas de autolesión o crisis grave, 
        prioriza el envío de líneas de ayuda profesional de inmediato.
        """

    def capa_percepcion(self, entrada):
        # Simula el sensor de entrada y análisis de intención
        print(f"\n[SENSORS] Analizando intención de: '{entrada}'...")
        return entrada

    def motor_razonamiento(self, consulta):
        # Construcción del contexto para el LLM
        mensajes = [
            {'role': 'system', 'content': self.prompt_identidad}
        ]
        
        # Añadir Memoria de Corto Plazo (Historial)
        for chat in self.memoria_corto_plazo[-3:]:
            mensajes.append({'role': 'user', 'content': chat['q']})
            mensajes.append({'role': 'assistant', 'content': chat['a']})
            
        mensajes.append({'role': 'user', 'content': consulta})

        print(f"[*] Capa Cognitiva ({self.modelo}) procesando...")
        try:
            response = ollama.chat(model=self.modelo, messages=mensajes)
            respuesta_final = response['message']['content']
            
            # Actualización de Memoria
            self.memoria_corto_plazo.append({"q": consulta, "a": respuesta_final})
            return respuesta_final
        except Exception as e:
            return f"Error en la conexión con Ollama: {e}"

    def capa_salida(self, respuesta):
        # Actuadores: Mostrar al receptor
        print("\n[ACTUATORS] Respuesta del Agente:")
        print("-" * 50)
        print(respuesta)
        print("-" * 50)

# --- EJECUCIÓN DEL ALGORITMO ---
if __name__ == "__main__":
    # Usamos DeepSeek-R1 1.5b por ser el más ligero y rápido para el video
    agente = AgentePsicologoVirtual(modelo="phi3.5")
    
    print("=== AGENTE PSICOLÓGICO VIRTUAL INICIADO ===")
    print("(Escribe 'salir' para finalizar)")

    while True:
        usuario_input = input("\nUsuario > ")
        if usuario_input.lower() in ['salir', 'exit']:
            break
            
        entrada_procesada = agente.capa_percepcion(usuario_input)
        respuesta = agente.motor_razonamiento(entrada_procesada)
        agente.capa_salida(respuesta)
