import ollama
import time # Importamos la librería de tiempo

class AgentePsicologoVirtual:
    def __init__(self, modelo="phi3.5"):
        # --- CAPA DE CONFIGURACIÓN (ENVIRONMENT) ---
        self.modelo = modelo
        self.memoria_corto_plazo = []
        
        self.prompt_identidad = """
        Eres un Agente Inteligente con rol de Psicólogo Clínico Empático.
        ESTRUCTURA DE RESPUESTA:
        1. Capa de Percepción: Valida la emoción del usuario.
        2. Capa Cognitiva: Analiza la situación desde una perspectiva profesional.
        3. Actuadores (Salida): Sugiere herramientas de afrontamiento.
        
        FILTRO DE SEGURIDAD: Si detectas crisis grave, prioriza líneas de ayuda.
        """

    def capa_percepcion(self, entrada):
        print(f"\n[SENSORS] Analizando intención de: '{entrada}'...")
        return entrada

    def motor_razonamiento(self, consulta):
        # --- INICIO DEL CRONÓMETRO ---
        inicio = time.time()
        
        mensajes = [{'role': 'system', 'content': self.prompt_identidad}]
        
        for chat in self.memoria_corto_plazo[-3:]:
            mensajes.append({'role': 'user', 'content': chat['q']})
            mensajes.append({'role': 'assistant', 'content': chat['a']})
            
        mensajes.append({'role': 'user', 'content': consulta})

        print(f"[*] Capa Cognitiva ({self.modelo}) procesando...")
        try:
            response = ollama.chat(model=self.modelo, messages=mensajes)
            respuesta_final = response['message']['content']
            
            # --- FIN DEL CRONÓMETRO ---
            fin = time.time()
            tiempo_total = fin - inicio # Cálculo del tiempo transcurrido
            
            self.memoria_corto_plazo.append({"q": consulta, "a": respuesta_final})
            return respuesta_final, tiempo_total
            
        except Exception as e:
            return f"Error: {e}", 0

    def capa_salida(self, respuesta, tiempo):
        # Actuadores: Mostrar al receptor con métrica de rendimiento
        print(f"\n[ACTUATORS] Respuesta enviada en {tiempo:.2f} segundos.")
        print("-" * 50)
        print(respuesta)
        print("-" * 50)

# --- EJECUCIÓN DEL ALGORITMO ---
if __name__ == "__main__":
    agente = AgentePsicologoVirtual(modelo="deepseek-r1:1.5b")
    
    print("=== AGENTE PSICOLÓGICO VIRTUAL INICIADO ===")
    print("Métrica de Rendimiento (PEAS) Activa")

    while True:
        usuario_input = input("\nUsuario > ")
        if usuario_input.lower() in ['salir', 'exit']:
            break
            
        entrada_procesada = agente.capa_percepcion(usuario_input)
        # Recibimos la respuesta y el tiempo calculado
        respuesta, segundos = agente.motor_razonamiento(entrada_procesada)
        agente.capa_salida(respuesta, segundos)
