"""
SARSA en Grid World
===================

Este script implementa el algoritmo SARSA (State-Action-Reward-State-Action)
para resolver un problema de navegación en un entorno de cuadrícula (Grid World).

DIFERENCIA CLAVE CON Q-LEARNING:
- Q-Learning: Off-policy (aprende la política óptima independiente de lo que hace)
- SARSA: On-policy (aprende basándose en las acciones que realmente toma)

Autor: Estudiante de Maestría en Analítica y Ciencia de Datos - EAFIT
Materia: Aprendizaje Automático
Tema: Aprendizaje por Refuerzo - SARSA
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List
import warnings
from matplotlib.patches import Rectangle, FancyBboxPatch
warnings.filterwarnings('ignore')

# Configuración del estilo de los gráficos
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Habilitar modo interactivo para visualizaciones en tiempo real
plt.ion()


class GridWorld:
    """
    Clase que representa el entorno de Grid World.
    
    El agente debe navegar desde la posición inicial (S) hasta la meta (G),
    evitando obstáculos (#) y maximizando la recompensa acumulada.
    """
    
    def __init__(self, size: int = 5):
        """
        Inicializa el entorno Grid World.
        
        Args:
            size: Tamaño de la cuadrícula (size x size)
        """
        self.size = size
        self.start = (0, 0)
        self.goal = (4, 4)
        
        # Obstáculos en el grid (misma configuración que Q-Learning para comparar)
        self.obstacles = [
            (1, 1),  # Obstáculo central-izquierda
            (2, 3),  # Obstáculo derecha-medio
            (3, 0),  # Obstáculo abajo-izquierda
            (3, 1),  # Obstáculo abajo-izquierda
            (0, 3),  # Obstáculo arriba-derecha
            (0, 4),  # Obstáculo arriba-derecha
        ]
        
        # Acciones posibles: 0=Arriba, 1=Derecha, 2=Abajo, 3=Izquierda
        self.actions = [0, 1, 2, 3]
        self.action_names = ['Arriba', 'Derecha', 'Abajo', 'Izquierda']
        
        # Movimientos correspondientes a cada acción
        self.action_effects = {
            0: (-1, 0),  # Arriba
            1: (0, 1),   # Derecha
            2: (1, 0),   # Abajo
            3: (0, -1),  # Izquierda
        }
        
        # Estado actual del agente
        self.current_state = self.start
        
    def reset(self) -> Tuple[int, int]:
        """
        Reinicia el entorno al estado inicial.
        
        Returns:
            Estado inicial (posición de inicio)
        """
        self.current_state = self.start
        return self.current_state
    
    def step(self, action: int) -> Tuple[Tuple[int, int], float, bool]:
        """
        Ejecuta una acción en el entorno.
        
        Args:
            action: Acción a ejecutar (0-3)
            
        Returns:
            Tuple: (nuevo_estado, recompensa, done)
        """
        # Calcular nueva posición
        delta = self.action_effects[action]
        new_state = (
            self.current_state[0] + delta[0],
            self.current_state[1] + delta[1]
        )
        
        # Verificar si el movimiento es válido
        if self._is_valid_state(new_state):
            self.current_state = new_state
            
            # Verificar si llegó a la meta
            if new_state == self.goal:
                return new_state, 100.0, True
            else:
                # Penalización pequeña por cada paso (incentiva rutas cortas)
                return new_state, -0.1, False
        else:
            # Penalización por movimiento inválido (choque con obstáculo o pared)
            return self.current_state, -1.0, False
    
    def _is_valid_state(self, state: Tuple[int, int]) -> bool:
        """
        Verifica si un estado es válido.
        
        Args:
            state: Estado a verificar
            
        Returns:
            True si el estado es válido, False en caso contrario
        """
        row, col = state
        
        # Verificar límites del grid
        if row < 0 or row >= self.size or col < 0 or col >= self.size:
            return False
        
        # Verificar obstáculos
        if state in self.obstacles:
            return False
        
        return True
    
    def render(self, ax=None, path: List[Tuple[int, int]] = None, 
               current_pos: Tuple[int, int] = None, rewards: List[float] = None,
               episode_info: str = ""):
        """
        Renderiza el entorno Grid World con el camino del agente.
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 10))
        
        ax.clear()
        
        # Crear grid
        for i in range(self.size):
            for j in range(self.size):
                # Color de fondo
                if (i, j) == self.start:
                    color = 'lightblue'
                    label = 'S'
                elif (i, j) == self.goal:
                    color = 'lightgreen'
                    label = 'G'
                elif (i, j) in self.obstacles:
                    color = 'darkred'
                    label = 'X'
                else:
                    color = 'lightyellow'
                    label = ''
                
                # Dibujar celda
                rect = Rectangle((j, self.size - 1 - i), 1, 1,
                                linewidth=2, edgecolor='black',
                                facecolor=color, alpha=0.7)
                ax.add_patch(rect)
                
                # Agregar etiqueta
                if label:
                    ax.text(j + 0.5, self.size - 1 - i + 0.5, label,
                           ha='center', va='center', fontsize=20,
                           fontweight='bold', color='black')
        
        # Dibujar camino si existe
        if path and len(path) > 1:
            for idx in range(len(path) - 1):
                start_pos = path[idx]
                end_pos = path[idx + 1]
                
                # Convertir coordenadas para el plot
                start_x = start_pos[1] + 0.5
                start_y = self.size - 1 - start_pos[0] + 0.5
                end_x = end_pos[1] + 0.5
                end_y = self.size - 1 - end_pos[0] + 0.5
                
                # Determinar color según la recompensa
                if rewards and idx < len(rewards):
                    reward = rewards[idx]
                    if reward > 50:  # Llegó a la meta
                        color = 'lime'
                        linewidth = 4
                        alpha = 1.0
                    elif reward < -0.5:  # Choque
                        color = 'red'
                        linewidth = 3
                        alpha = 0.8
                    else:  # Movimiento válido
                        color = 'orange'
                        linewidth = 2.5
                        alpha = 0.7
                else:
                    color = 'blue'
                    linewidth = 2.5
                    alpha = 0.7
                
                # Dibujar flecha
                ax.annotate('', xy=(end_x, end_y), xytext=(start_x, start_y),
                           arrowprops=dict(arrowstyle='->', lw=linewidth,
                                         color=color, alpha=alpha))
        
        # Marcar posición actual si existe
        if current_pos:
            curr_x = current_pos[1] + 0.5
            curr_y = self.size - 1 - current_pos[0] + 0.5
            ax.plot(curr_x, curr_y, 'y*', markersize=30, 
                   markeredgecolor='black', markeredgewidth=2)
        
        # Configurar ejes
        ax.set_xlim(0, self.size)
        ax.set_ylim(0, self.size)
        ax.set_aspect('equal')
        ax.set_xticks(range(self.size + 1))
        ax.set_yticks(range(self.size + 1))
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('Columna', fontsize=12, fontweight='bold')
        ax.set_ylabel('Fila', fontsize=12, fontweight='bold')
        
        # Título con información del episodio
        if episode_info:
            ax.set_title(episode_info, fontsize=14, fontweight='bold', pad=20)
        else:
            ax.set_title('Grid World - Entorno de Aprendizaje por Refuerzo (SARSA)', 
                        fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()


class SARSAAgent:
    """
    Agente que implementa el algoritmo SARSA.
    
    SARSA es un algoritmo ON-POLICY: aprende el valor de la política
    que está siguiendo actualmente (incluyendo exploración).
    
    Diferencia con Q-Learning:
    - Q-Learning: Q(s,a) <- Q(s,a) + α[r + γ*max(Q(s',a')) - Q(s,a)]  [OFF-POLICY]
    - SARSA:      Q(s,a) <- Q(s,a) + α[r + γ*Q(s',a') - Q(s,a)]       [ON-POLICY]
                                              ^
                                              |
                  Usa la acción REALMENTE tomada, no la mejor posible
    """
    
    def __init__(self, env: GridWorld, learning_rate: float = 0.1, 
                 discount_factor: float = 0.95, epsilon: float = 1.0,
                 epsilon_decay: float = 0.995, epsilon_min: float = 0.01):
        """
        Inicializa el agente SARSA.
        
        Args:
            env: Entorno Grid World
            learning_rate (α): Tasa de aprendizaje
            discount_factor (γ): Factor de descuento
            epsilon (ε): Probabilidad de exploración inicial
            epsilon_decay: Factor de decaimiento de epsilon
            epsilon_min: Valor mínimo de epsilon
        """
        self.env = env
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Q-table: diccionario {(estado, acción): valor}
        self.q_table = {}
        
        # Inicializar Q-table con ceros
        for i in range(env.size):
            for j in range(env.size):
                state = (i, j)
                if state not in env.obstacles:
                    for action in env.actions:
                        self.q_table[(state, action)] = 0.0
        
    def get_q_value(self, state: Tuple[int, int], action: int) -> float:
        """Obtiene el valor Q para un par estado-acción."""
        return self.q_table.get((state, action), 0.0)
    
    def choose_action(self, state: Tuple[int, int]) -> int:
        """
        Elige una acción usando estrategia ε-greedy.
        
        Args:
            state: Estado actual
            
        Returns:
            Acción elegida
        """
        # Exploración: acción aleatoria
        if np.random.random() < self.epsilon:
            return np.random.choice(self.env.actions)
        
        # Explotación: mejor acción según Q-table
        q_values = [self.get_q_value(state, action) for action in self.env.actions]
        max_q = max(q_values)
        
        # Si hay múltiples acciones con el mismo valor máximo, elegir aleatoriamente
        best_actions = [action for action in self.env.actions 
                       if self.get_q_value(state, action) == max_q]
        
        return np.random.choice(best_actions)
    
    def update_q_value(self, state: Tuple[int, int], action: int, 
                       reward: float, next_state: Tuple[int, int], 
                       next_action: int):
        """
        Actualiza el valor Q usando la ecuación de SARSA.
        
        ECUACIÓN SARSA (ON-POLICY):
        Q(s,a) <- Q(s,a) + α[r + γ*Q(s',a') - Q(s,a)]
        
        Donde a' es la acción REALMENTE tomada en s' (no necesariamente la óptima)
        
        Args:
            state: Estado actual
            action: Acción tomada
            reward: Recompensa recibida
            next_state: Siguiente estado
            next_action: Siguiente acción (REALMENTE tomada, no la óptima)
        """
        current_q = self.get_q_value(state, action)
        next_q = self.get_q_value(next_state, next_action)
        
        # Ecuación de actualización SARSA
        new_q = current_q + self.alpha * (reward + self.gamma * next_q - current_q)
        
        self.q_table[(state, action)] = new_q
    
    def decay_epsilon(self):
        """Reduce el valor de epsilon para disminuir la exploración con el tiempo."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def get_optimal_path(self) -> List[Tuple[int, int]]:
        """
        Obtiene el camino óptimo desde el inicio hasta la meta usando la Q-table aprendida.
        
        Returns:
            Lista de estados que forman el camino óptimo
        """
        path = [self.env.start]
        current_state = self.env.start
        visited = set()
        max_steps = 100
        steps = 0
        
        while current_state != self.env.goal and steps < max_steps:
            visited.add(current_state)
            
            # Elegir mejor acción (sin exploración)
            q_values = [self.get_q_value(current_state, action) 
                       for action in self.env.actions]
            best_action = self.env.actions[np.argmax(q_values)]
            
            # Simular paso
            delta = self.env.action_effects[best_action]
            next_state = (
                current_state[0] + delta[0],
                current_state[1] + delta[1]
            )
            
            # Verificar si es válido y no visitado (evitar loops)
            if self.env._is_valid_state(next_state) and next_state not in visited:
                path.append(next_state)
                current_state = next_state
            else:
                break
            
            steps += 1
        
        return path


def visualize_episode_live(env: GridWorld, agent: SARSAAgent, 
                           episode_num: int, max_steps: int = 200, 
                           delay: float = 0.3):
    """
    Visualiza un episodio completo en tiempo real, mostrando cada paso del agente.
    
    Args:
        env: Entorno de Grid World
        agent: Agente SARSA
        episode_num: Número del episodio
        max_steps: Máximo de pasos permitidos
        delay: Tiempo de pausa entre pasos (segundos)
    """
    # Crear figura
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Reiniciar entorno
    state = env.reset()
    action = agent.choose_action(state)  # SARSA necesita acción inicial
    
    path = [state]
    rewards = []
    total_reward = 0
    steps = 0
    done = False
    
    while not done and steps < max_steps:
        # Ejecutar acción
        next_state, reward, done = env.step(action)
        
        # Elegir siguiente acción (IMPORTANTE para SARSA)
        next_action = agent.choose_action(next_state)
        
        # Actualizar Q-table con SARSA
        agent.update_q_value(state, action, reward, next_state, next_action)
        
        # Guardar información
        path.append(next_state)
        rewards.append(reward)
        total_reward += reward
        steps += 1
        
        # Visualizar paso actual
        ax.clear()
        info = (f"EPISODIO {episode_num} - Paso {steps}/{max_steps}\n"
                f"Recompensa acumulada: {total_reward:.2f} | "
                f"Epsilon: {agent.epsilon*100:.1f}% | "
                f"Estado: {next_state}")
        env.render(ax=ax, path=path, current_pos=next_state, 
                  rewards=rewards, episode_info=info)
        
        plt.draw()
        plt.pause(delay)
        
        # Actualizar estado y acción para siguiente iteración
        state = next_state
        action = next_action  # SARSA usa esta acción (ya elegida)
    
    # Mostrar resultado final por 2 segundos
    ax.clear()
    final_info = (f"EPISODIO {episode_num} COMPLETADO\n"
                 f"Pasos: {steps} | Recompensa total: {total_reward:.2f} | "
                 f"Estado final: {'META ALCANZADA' if done else 'Maximo de pasos'}")
    env.render(ax=ax, path=path, rewards=rewards, episode_info=final_info)
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='lime', label='Meta alcanzada (+100)'),
        Patch(facecolor='orange', label='Movimiento valido (-0.1)'),
        Patch(facecolor='red', label='Movimiento invalido (-1.0)')
    ]
    ax.legend(handles=legend_elements, loc='upper center', 
             bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=10)
    
    plt.draw()
    plt.pause(2.0)
    plt.close(fig)
    
    # Reducir epsilon
    agent.decay_epsilon()
    
    return total_reward, steps


def train_agent(env: GridWorld, agent: SARSAAgent, 
                n_episodes: int = 500, visualize_episodes: List[int] = None,
                delay: float = 0.3) -> Tuple[List[float], List[int]]:
    """
    Entrena el agente SARSA en el entorno Grid World.
    
    Args:
        env: Entorno de Grid World
        agent: Agente SARSA
        n_episodes: Número de episodios de entrenamiento
        visualize_episodes: Lista de números de episodio a visualizar en tiempo real
        delay: Tiempo de pausa entre pasos en visualización (segundos)
        
    Returns:
        Tuple: (recompensas_por_episodio, pasos_por_episodio)
    """
    rewards_per_episode = []
    steps_per_episode = []
    
    if visualize_episodes is None:
        visualize_episodes = [1, 50, 200, 500]
    
    print("="*60)
    print("INICIANDO ENTRENAMIENTO DEL AGENTE SARSA")
    print("="*60)
    
    if visualize_episodes:
        print(f"Se visualizaran los episodios: {visualize_episodes}")
    
    for episode in range(1, n_episodes + 1):
        # Visualizar episodios seleccionados
        if episode in visualize_episodes:
            print(f"\n>>> Visualizando episodio {episode}...")
            episode_reward, episode_steps = visualize_episode_live(
                env, agent, episode, max_steps=200, delay=delay
            )
        else:
            # Entrenar sin visualización (más rápido)
            state = env.reset()
            action = agent.choose_action(state)  # Acción inicial
            
            episode_reward = 0
            episode_steps = 0
            done = False
            max_steps = 200
            
            while not done and episode_steps < max_steps:
                # Ejecutar acción
                next_state, reward, done = env.step(action)
                
                # Elegir siguiente acción
                next_action = agent.choose_action(next_state)
                
                # Actualizar Q-table con SARSA
                agent.update_q_value(state, action, reward, next_state, next_action)
                
                episode_reward += reward
                episode_steps += 1
                
                # Actualizar para siguiente iteración
                state = next_state
                action = next_action
            
            # Reducir epsilon
            agent.decay_epsilon()
        
        # Guardar métricas
        rewards_per_episode.append(episode_reward)
        steps_per_episode.append(episode_steps)
        
        # Mostrar progreso cada 50 episodios
        if episode % 50 == 0:
            avg_reward = np.mean(rewards_per_episode[-50:])
            avg_steps = np.mean(steps_per_episode[-50:])
            print(f"Episodio {episode}/{n_episodes} | "
                  f"Recompensa promedio (ultimos 50): {avg_reward:.2f} | "
                  f"Pasos promedio: {avg_steps:.1f} | "
                  f"Epsilon: {agent.epsilon*100:.1f}%")
    
    print("\n" + "="*60)
    print("ENTRENAMIENTO COMPLETADO")
    print("="*60)
    
    return rewards_per_episode, steps_per_episode


def visualize_results(env: GridWorld, agent: SARSAAgent, 
                     rewards: List[float], steps: List[int]):
    """
    Genera visualizaciones del proceso de aprendizaje y resultados.
    
    Args:
        env: Entorno de Grid World
        agent: Agente entrenado
        rewards: Lista de recompensas por episodio
        steps: Lista de pasos por episodio
    """
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Entorno Grid World
    ax1 = plt.subplot(2, 3, 1)
    env.render(ax=ax1)
    
    # 2. Progreso de recompensas
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(rewards, alpha=0.3, color='blue', label='Recompensa por episodio')
    
    # Promedio móvil de recompensas
    window = 50
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax2.plot(range(window-1, len(rewards)), moving_avg, 
                color='red', linewidth=2, label=f'Promedio movil ({window} episodios)')
    
    ax2.set_xlabel('Episodio', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Recompensa Total', fontsize=11, fontweight='bold')
    ax2.set_title('Progreso del Aprendizaje - Recompensas', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Progreso de eficiencia (pasos)
    ax3 = plt.subplot(2, 3, 3)
    ax3.plot(steps, alpha=0.5, color='green', label='Pasos por episodio')
    
    # Promedio móvil de pasos
    if len(steps) >= window:
        moving_avg_steps = np.convolve(steps, np.ones(window)/window, mode='valid')
        ax3.plot(range(window-1, len(steps)), moving_avg_steps, 
                color='orange', linewidth=2, label=f'Promedio movil ({window} episodios)')
    
    ax3.set_xlabel('Episodio', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Numero de Pasos', fontsize=11, fontweight='bold')
    ax3.set_title('Progreso del Aprendizaje - Eficiencia', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Trayectoria óptima aprendida
    ax4 = plt.subplot(2, 3, 4)
    optimal_path = agent.get_optimal_path()
    env.render(ax=ax4, path=optimal_path)
    ax4.set_title(f'Trayectoria Optima Aprendida ({len(optimal_path)-1} pasos)', 
                 fontsize=12, fontweight='bold')
    
    # 5. Mapa de calor de valores Q máximos
    ax5 = plt.subplot(2, 3, 5)
    q_max_grid = np.zeros((env.size, env.size))
    
    for i in range(env.size):
        for j in range(env.size):
            state = (i, j)
            if state in env.obstacles:
                q_max_grid[i, j] = np.nan
            else:
                q_values = [agent.get_q_value(state, action) for action in env.actions]
                q_max_grid[i, j] = max(q_values) if q_values else 0
    
    sns.heatmap(q_max_grid, annot=True, fmt='.1f', cmap='YlGnBu', 
               ax=ax5, cbar_kws={'label': 'Valor Q Maximo'}, 
               linewidths=0.5, linecolor='black')
    ax5.set_title('Mapa de Calor - Valores Q Maximos', fontsize=12, fontweight='bold')
    ax5.set_xlabel('Columna', fontsize=11, fontweight='bold')
    ax5.set_ylabel('Fila', fontsize=11, fontweight='bold')
    
    # 6. Estadísticas del entrenamiento
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    stats_text = f"""
    ESTADISTICAS DEL ENTRENAMIENTO
    =====================================
    
    Episodios totales: {len(rewards)}
    
    Recompensas:
    • Promedio (ultimos 100): {np.mean(rewards[-100:]):.2f}
    • Maxima: {max(rewards):.2f}
    • Minima: {min(rewards):.2f}
    
    Pasos por episodio:
    • Promedio (ultimos 100): {np.mean(steps[-100:]):.2f}
    • Minimo: {min(steps)}
    • Maximo: {max(steps)}
    
    Trayectoria optima: {len(optimal_path)-1} pasos
    
    Parametros del algoritmo:
    • Tasa de aprendizaje (alpha): {agent.alpha}
    • Factor de descuento (gamma): {agent.gamma}
    • Epsilon final: {agent.epsilon:.4f}
    """
    
    ax6.text(0.1, 0.9, stats_text, transform=ax6.transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('sarsa_resultados.png', dpi=300, bbox_inches='tight')
    print("\nResultados guardados en: sarsa_resultados.png")
    plt.show()


def compare_with_qlearning():
    """
    Muestra una comparación teórica entre SARSA y Q-Learning.
    """
    print("\n" + "="*70)
    print("COMPARACION: SARSA vs Q-LEARNING")
    print("="*70)
    
    comparison = """
    CARACTERISTICA           | Q-LEARNING (Off-Policy)  | SARSA (On-Policy)
    -------------------------+---------------------------+---------------------------
    Tipo de politica         | Off-policy               | On-policy
    Ecuacion de             | Q(s,a) += α[r + γ·max    | Q(s,a) += α[r + γ·Q(s',a')
    actualizacion           | Q(s',a') - Q(s,a)]       | - Q(s,a)]
    Que aprende             | Politica optima          | Politica que sigue
                            | (independiente)          | (incluyendo exploracion)
    Convergencia            | Mas rapida               | Mas lenta
    Seguridad               | Arriesgado               | Conservador
    Exploracion             | Aprende la mejor         | Aprende considerando
                            | accion posible           | la exploracion
    Uso en la practica      | Problemas deterministicos| Entornos estocasticos
                            | Simulaciones             | Robots reales
    
    EJEMPLO PRACTICO:
    
    Imagina un robot aprendiendo a caminar cerca de un precipicio:
    
    • Q-Learning: "La mejor accion es caminar por el borde (maximo reward),
                   aunque a veces explores y caigas"
                   → Aprende la politica optima pero puede ser peligroso
    
    • SARSA: "Como a veces exploro aleatoriamente y caigo, mejor aprendo
              una ruta mas segura lejos del borde"
              → Aprende una politica mas conservadora y segura
    
    CUANDO USAR CADA UNO:
    
    ✓ Usa Q-Learning cuando:
      - El entorno es deterministico
      - Puedes hacer muchas simulaciones sin consecuencias reales
      - Quieres la politica absolutamente optima
      - Ejemplos: Juegos, simulaciones, planificacion
    
    ✓ Usa SARSA cuando:
      - El entorno es estocastico (aleatorio)
      - Las acciones tienen consecuencias reales (robots, drones)
      - Prefieres una politica mas segura
      - Ejemplos: Control de robots, vehiculos autonomos, trading
    """
    
    print(comparison)
    print("="*70)


def main():
    """
    Función principal que ejecuta el entrenamiento completo del agente SARSA.
    """
    print("\n" + "="*70)
    print("ALGORITMO SARSA EN GRID WORLD")
    print("State-Action-Reward-State-Action (On-Policy)")
    print("="*70)
    
    # Crear entorno
    env = GridWorld(size=5)
    
    # Crear agente SARSA
    agent = SARSAAgent(
        env=env,
        learning_rate=0.1,      # α: tasa de aprendizaje
        discount_factor=0.95,   # γ: factor de descuento
        epsilon=1.0,            # ε: exploración inicial (100%)
        epsilon_decay=0.995,    # decaimiento de epsilon
        epsilon_min=0.08        # epsilon mínimo (8%)
    )
    
    # Entrenar agente
    rewards, steps = train_agent(
        env=env,
        agent=agent,
        n_episodes=500,
        visualize_episodes=[1, 50, 200, 500],  # Episodios a visualizar
        delay=0.2  # Segundos entre pasos en visualización
    )
    
    # Visualizar resultados
    print("\nGenerando visualizaciones finales...")
    visualize_results(env, agent, rewards, steps)
    
    # Mostrar comparación con Q-Learning
    compare_with_qlearning()
    
    # Resumen final
    print("\n" + "="*70)
    print("RESUMEN FINAL")
    print("="*70)
    print(f"Recompensa final promedio: {np.mean(rewards[-100:]):.2f}")
    print(f"Pasos finales promedio: {np.mean(steps[-100:]):.2f}")
    print(f"Trayectoria optima encontrada: {len(agent.get_optimal_path())-1} pasos")
    print(f"Epsilon final: {agent.epsilon*100:.1f}%")
    print("="*70)


if __name__ == "__main__":
    main()
