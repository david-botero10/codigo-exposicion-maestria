"""
Q-Learning en Grid World
=========================

Este script implementa el algoritmo Q-Learning para resolver un problema
de navegación en un entorno de cuadrícula (Grid World).

Autor: Estudiante de Maestría en Analítica y Ciencia de Datos - EAFIT
Materia: Aprendizaje Automático
Tema: Aprendizaje por Refuerzo
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List
import warnings
import time
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.animation import FuncAnimation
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
            size (int): Tamaño de la cuadrícula (size x size)
        """
        self.size = size
        self.start = (0, 0)  # Posición inicial
        self.goal = (size - 1, size - 1)  # Posición meta
        
        # Definir obstáculos (posiciones bloqueadas)
        # Configuración según tu imagen con círculos
        self.obstacles = [
            # Fila 0: Agregar obstáculos donde marcaste círculos rojos
            (0, 3), (0, 4),
            
            # Fila 1
            (1, 1),
            
            # Fila 2: Quitar (2,2) porque tiene círculo verde
            (2, 3),
            
            # Fila 3: Quitar (3,2) porque tiene círculo verde, mantener (3,0) y (3,1)
            (3, 0), (3, 1),
            
            # NOTA: Posiciones con círculo VERDE están LIBRES: (2,2), (3,2)
            # NOTA: Posiciones con círculo ROJO son OBSTÁCULOS: (0,3), (0,4)
        ]
        
        # Visualización del grid resultante:
        # [S][ ][ ][X][X]    S = Start (0,0)
        # [ ][X][ ][ ][ ]    G = Goal (4,4)
        # [ ][ ][✓][X][ ]    X = Obstáculo
        # [X][X][✓][ ][ ]    ✓ = LIBRE (círculo verde)
        # [ ][ ][ ][ ][G]    [X] = OBSTÁCULO (círculo rojo en fila 0)
        
        # Definir las acciones posibles: arriba, abajo, izquierda, derecha
        self.actions = {
            0: (-1, 0),  # Arriba
            1: (1, 0),   # Abajo
            2: (0, -1),  # Izquierda
            3: (0, 1)    # Derecha
        }
        
        self.n_actions = len(self.actions)
        self.current_state = self.start
        
    def reset(self) -> Tuple[int, int]:
        """
        Reinicia el entorno al estado inicial.
        
        Returns:
            Tuple[int, int]: Posición inicial del agente
        """
        self.current_state = self.start
        return self.current_state
    
    def step(self, action: int) -> Tuple[Tuple[int, int], float, bool]:
        """
        Ejecuta una acción en el entorno.
        
        Args:
            action (int): Acción a ejecutar (0-3)
            
        Returns:
            Tuple: (nuevo_estado, recompensa, terminado)
        """
        # Calcular nueva posición
        move = self.actions[action]
        new_state = (
            self.current_state[0] + move[0],
            self.current_state[1] + move[1]
        )
        
        # Verificar límites del entorno
        if not self._is_valid_state(new_state):
            # Si la acción lleva fuera del grid o a un obstáculo,
            # el agente permanece en su posición actual
            new_state = self.current_state
            reward = -1.0  # Penalización por movimiento inválido
            done = False
        elif new_state == self.goal:
            # Llegó a la meta
            reward = 100.0  # Recompensa grande por alcanzar la meta
            done = True
        else:
            # Movimiento válido pero no ha llegado a la meta
            reward = -0.1  # Pequeña penalización para incentivar rutas cortas
            done = False
        
        self.current_state = new_state
        return new_state, reward, done
    
    def _is_valid_state(self, state: Tuple[int, int]) -> bool:
        """
        Verifica si un estado es válido (dentro del grid y sin obstáculos).
        
        Args:
            state (Tuple[int, int]): Estado a verificar
            
        Returns:
            bool: True si el estado es válido
        """
        row, col = state
        
        # Verificar límites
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
        Visualiza el entorno Grid World.
        
        Args:
            ax: Eje de matplotlib para dibujar
            path: Trayectoria del agente (opcional)
            current_pos: Posición actual del agente (opcional)
            rewards: Lista de recompensas para colorear la trayectoria (opcional)
            episode_info: Información del episodio a mostrar (opcional)
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 8))
        
        # Crear matriz para visualización
        grid = np.zeros((self.size, self.size))
        
        # Marcar obstáculos
        for obs in self.obstacles:
            grid[obs] = -1
        
        # Marcar inicio y meta
        grid[self.start] = 0.5
        grid[self.goal] = 1.0
        
        # Dibujar cuadrícula
        cmap = sns.color_palette("RdYlGn", as_cmap=True)
        sns.heatmap(grid, annot=False, cmap=cmap, cbar=False, 
                    square=True, linewidths=2, linecolor='black',
                    vmin=-1, vmax=1, ax=ax)
        
        # Añadir etiquetas
        ax.text(self.start[1] + 0.5, self.start[0] + 0.5, 'S', 
                ha='center', va='center', fontsize=20, fontweight='bold', color='blue')
        ax.text(self.goal[1] + 0.5, self.goal[0] + 0.5, 'G', 
                ha='center', va='center', fontsize=20, fontweight='bold', color='green')
        
        for obs in self.obstacles:
            ax.text(obs[1] + 0.5, obs[0] + 0.5, '✗', 
                    ha='center', va='center', fontsize=20, fontweight='bold', color='red')
        
        # Dibujar trayectoria si se proporciona
        if path and len(path) > 0:
            path_x = [p[1] + 0.5 for p in path]
            path_y = [p[0] + 0.5 for p in path]
            
            # Si hay recompensas, colorear la trayectoria según ellas
            if rewards and len(rewards) > 0:
                for i in range(len(path) - 1):
                    # Verde para recompensas positivas/meta, rojo para negativas
                    if i < len(rewards):
                        reward = rewards[i]
                        if reward >= 50:  # Llegó a la meta
                            color = 'lime'
                            alpha = 1.0
                            linewidth = 5
                        elif reward < 0:  # Penalización
                            color = 'red'
                            alpha = 0.6
                            linewidth = 2
                        else:  # Movimiento normal
                            color = 'orange'
                            alpha = 0.7
                            linewidth = 3
                        
                        ax.plot([path_x[i], path_x[i+1]], [path_y[i], path_y[i+1]], 
                               color=color, linewidth=linewidth, alpha=alpha, zorder=3)
                        ax.plot(path_x[i], path_y[i], 'o', color=color, 
                               markersize=8, alpha=alpha, zorder=4)
                
                # Dibujar último punto
                if len(path) > 0:
                    color = 'lime' if path[-1] == self.goal else 'orange'
                    ax.plot(path_x[-1], path_y[-1], 'o', color=color, markersize=10, zorder=4)
            else:
                ax.plot(path_x, path_y, 'b-o', linewidth=3, markersize=8, 
                       alpha=0.7, zorder=3)
            
        # Marcar posición actual si se proporciona
        if current_pos:
            ax.plot(current_pos[1] + 0.5, current_pos[0] + 0.5, 'D', 
                   color='yellow', markersize=25, markeredgecolor='black', 
                   markeredgewidth=3, label='🤖 Agente', zorder=5)
        
        # Título con información del episodio
        title = 'Grid World - Entorno de Aprendizaje por Refuerzo'
        if episode_info:
            title = f'{title}\n{episode_info}'
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Columna', fontsize=12)
        ax.set_ylabel('Fila', fontsize=12)
        ax.invert_yaxis()


class QLearningAgent:
    """
    Agente que implementa el algoritmo Q-Learning.
    
    El agente aprende una política óptima mediante la actualización iterativa
    de la Q-table basándose en la ecuación de Bellman.
    """
    
    def __init__(self, env: GridWorld, learning_rate: float = 0.1, 
                 discount_factor: float = 0.95, epsilon: float = 1.0,
                 epsilon_decay: float = 0.995, epsilon_min: float = 0.01):
        """
        Inicializa el agente Q-Learning.
        
        Args:
            env: Entorno Grid World
            learning_rate (α): Tasa de aprendizaje (0-1)
            discount_factor (γ): Factor de descuento (0-1)
            epsilon (ε): Probabilidad de exploración inicial
            epsilon_decay: Factor de decaimiento de epsilon
            epsilon_min: Valor mínimo de epsilon
        """
        self.env = env
        self.alpha = learning_rate  # α: Tasa de aprendizaje
        self.gamma = discount_factor  # γ: Factor de descuento
        self.epsilon = epsilon  # ε: Exploración
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Inicializar Q-table: Q(estado, acción) = valor esperado
        # Dimensiones: (size, size, n_actions)
        self.q_table = np.zeros((env.size, env.size, env.n_actions))
        
    def choose_action(self, state: Tuple[int, int]) -> int:
        """
        Selecciona una acción usando la estrategia ε-greedy.
        
        Exploración vs Explotación:
        - Con probabilidad ε: explorar (acción aleatoria)
        - Con probabilidad 1-ε: explotar (mejor acción conocida)
        
        Args:
            state: Estado actual del agente
            
        Returns:
            int: Acción seleccionada
        """
        if np.random.random() < self.epsilon:
            # Exploración: acción aleatoria
            return np.random.randint(0, self.env.n_actions)
        else:
            # Explotación: mejor acción según Q-table
            return np.argmax(self.q_table[state[0], state[1], :])
    
    def update_q_value(self, state: Tuple[int, int], action: int, 
                       reward: float, next_state: Tuple[int, int]):
        """
        Actualiza el valor Q usando la ecuación de Bellman.
        
        Ecuación de Q-Learning:
        Q(s,a) ← Q(s,a) + α[r + γ·max(Q(s',a')) - Q(s,a)]
        
        Args:
            state: Estado actual
            action: Acción ejecutada
            reward: Recompensa recibida
            next_state: Nuevo estado
        """
        # Valor Q actual
        current_q = self.q_table[state[0], state[1], action]
        
        # Mejor valor Q posible desde el nuevo estado
        max_next_q = np.max(self.q_table[next_state[0], next_state[1], :])
        
        # Actualización de Q-Learning
        new_q = current_q + self.alpha * (
            reward + self.gamma * max_next_q - current_q
        )
        
        self.q_table[state[0], state[1], action] = new_q
    
    def decay_epsilon(self):
        """
        Reduce epsilon para disminuir la exploración con el tiempo.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def get_optimal_path(self) -> List[Tuple[int, int]]:
        """
        Obtiene la trayectoria óptima desde el inicio hasta la meta
        usando la política aprendida.
        
        Returns:
            List: Lista de estados que forman la trayectoria óptima
        """
        path = []
        state = self.env.reset()
        path.append(state)
        
        max_steps = 100  # Prevenir bucles infinitos
        steps = 0
        
        while state != self.env.goal and steps < max_steps:
            # Seleccionar mejor acción (sin exploración)
            action = np.argmax(self.q_table[state[0], state[1], :])
            state, _, _ = self.env.step(action)
            path.append(state)
            steps += 1
        
        return path


def visualize_episode_live(env: GridWorld, agent: QLearningAgent, 
                           episode_num: int, max_steps: int = 200, 
                           delay: float = 0.3):
    """
    Visualiza un episodio completo en tiempo real, mostrando cada paso del agente.
    
    Args:
        env: Entorno de Grid World
        agent: Agente Q-Learning
        episode_num: Número del episodio
        max_steps: Máximo de pasos permitidos
        delay: Tiempo de pausa entre pasos (segundos)
    """
    # Crear figura
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Reiniciar entorno
    state = env.reset()
    path = [state]
    rewards = []
    total_reward = 0
    steps = 0
    done = False
    
    while not done and steps < max_steps:
        # Limpiar y redibujar
        ax.clear()
        
        # Información del episodio
        info = (f"Episodio: {episode_num} | Paso: {steps + 1} | "
                f"Recompensa acumulada: {total_reward:.2f} | "
                f"Epsilon: {agent.epsilon:.3f}")
        
        # Dibujar estado actual
        env.render(ax=ax, path=path, current_pos=state, 
                  rewards=rewards, episode_info=info)
        
        # Mostrar leyenda de colores
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='lime', label='✓ Meta alcanzada (+100)'),
            Patch(facecolor='orange', label='→ Movimiento válido (-0.1)'),
            Patch(facecolor='red', label='✗ Movimiento inválido (-1.0)')
        ]
        ax.legend(handles=legend_elements, loc='upper center', 
                 bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=10)
        
        plt.draw()
        plt.pause(delay)
        
        # Seleccionar y ejecutar acción
        action = agent.choose_action(state)
        next_state, reward, done = env.step(action)
        
        # Actualizar Q-table
        agent.update_q_value(state, action, reward, next_state)
        
        # Actualizar estado y métricas
        path.append(next_state)
        rewards.append(reward)
        state = next_state
        total_reward += reward
        steps += 1
    
    # Mostrar resultado final por 2 segundos
    ax.clear()
    final_info = (f"🎯 Episodio {episode_num} COMPLETADO\n"
                 f"Pasos: {steps} | Recompensa total: {total_reward:.2f} | "
                 f"Estado final: {'✓ META' if done else '✗ Máximo de pasos'}")
    env.render(ax=ax, path=path, rewards=rewards, episode_info=final_info)
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='lime', label='✓ Meta alcanzada (+100)'),
        Patch(facecolor='orange', label='→ Movimiento válido (-0.1)'),
        Patch(facecolor='red', label='✗ Movimiento inválido (-1.0)')
    ]
    ax.legend(handles=legend_elements, loc='upper center', 
             bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=10)
    
    plt.draw()
    plt.pause(2.0)
    plt.close(fig)
    
    # Reducir epsilon
    agent.decay_epsilon()
    
    return total_reward, steps


def train_agent(env: GridWorld, agent: QLearningAgent, 
                n_episodes: int = 500, visualize_episodes: List[int] = None,
                delay: float = 0.3) -> Tuple[List[float], List[int]]:
    """
    Entrena el agente Q-Learning en el entorno Grid World.
    
    Args:
        env: Entorno de Grid World
        agent: Agente Q-Learning
        n_episodes: Número de episodios de entrenamiento
        visualize_episodes: Lista de números de episodio a visualizar en tiempo real
        delay: Tiempo de pausa entre pasos en visualización (segundos)
        
    Returns:
        Tuple: (recompensas_por_episodio, pasos_por_episodio)
    """
    rewards_per_episode = []
    steps_per_episode = []
    
    if visualize_episodes is None:
        visualize_episodes = []
    
    print("="*60)
    print("INICIANDO ENTRENAMIENTO DEL AGENTE Q-LEARNING")
    print("="*60)
    
    if visualize_episodes:
        print(f"\n📺 Se visualizarán los episodios: {visualize_episodes}")
        print("   (El entrenamiento se pausará para mostrar estos episodios)\n")
    
    for episode in range(n_episodes):
        # Verificar si este episodio debe visualizarse
        if (episode + 1) in visualize_episodes:
            print(f"\n{'='*60}")
            print(f"📺 VISUALIZANDO EPISODIO {episode + 1}")
            print(f"{'='*60}\n")
            total_reward, steps = visualize_episode_live(
                env, agent, episode + 1, max_steps=200, delay=delay
            )
        else:
            # Entrenar sin visualización (más rápido)
            state = env.reset()
            total_reward = 0
            steps = 0
            done = False
            
            # Ejecutar episodio
            while not done and steps < 200:  # Máximo 200 pasos por episodio
                # Seleccionar y ejecutar acción
                action = agent.choose_action(state)
                next_state, reward, done = env.step(action)
                
                # Actualizar Q-table
                agent.update_q_value(state, action, reward, next_state)
                
                # Actualizar estado y métricas
                state = next_state
                total_reward += reward
                steps += 1
            
            # Reducir exploración
            agent.decay_epsilon()
        
        # Guardar métricas
        rewards_per_episode.append(total_reward)
        steps_per_episode.append(steps)
        
        # Mostrar progreso cada 50 episodios
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(rewards_per_episode[-50:])
            avg_steps = np.mean(steps_per_episode[-50:])
            print(f"Episodio {episode + 1}/{n_episodes} | "
                  f"Recompensa promedio: {avg_reward:.2f} | "
                  f"Pasos promedio: {avg_steps:.2f} | "
                  f"Epsilon: {agent.epsilon:.4f}")
    
    print("\n" + "="*60)
    print("ENTRENAMIENTO COMPLETADO")
    print("="*60)
    
    return rewards_per_episode, steps_per_episode


def visualize_results(env: GridWorld, agent: QLearningAgent, 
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
                color='red', linewidth=2, label=f'Promedio móvil ({window} episodios)')
    
    ax2.set_xlabel('Episodio', fontsize=12)
    ax2.set_ylabel('Recompensa Total', fontsize=12)
    ax2.set_title('Progreso del Aprendizaje - Recompensas', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Progreso de pasos
    ax3 = plt.subplot(2, 3, 3)
    ax3.plot(steps, alpha=0.3, color='green', label='Pasos por episodio')
    
    # Promedio móvil de pasos
    if len(steps) >= window:
        moving_avg_steps = np.convolve(steps, np.ones(window)/window, mode='valid')
        ax3.plot(range(window-1, len(steps)), moving_avg_steps, 
                color='orange', linewidth=2, label=f'Promedio móvil ({window} episodios)')
    
    ax3.set_xlabel('Episodio', fontsize=12)
    ax3.set_ylabel('Número de Pasos', fontsize=12)
    ax3.set_title('Progreso del Aprendizaje - Eficiencia', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Trayectoria óptima aprendida
    ax4 = plt.subplot(2, 3, 4)
    optimal_path = agent.get_optimal_path()
    env.render(ax=ax4, path=optimal_path)
    ax4.set_title(f'Trayectoria Óptima Aprendida ({len(optimal_path)-1} pasos)', 
                  fontsize=14, fontweight='bold')
    
    # 5. Mapa de calor de valores Q máximos
    ax5 = plt.subplot(2, 3, 5)
    max_q_values = np.max(agent.q_table, axis=2)
    sns.heatmap(max_q_values, annot=True, fmt='.1f', cmap='viridis', 
                square=True, linewidths=1, cbar_kws={'label': 'Valor Q máximo'}, ax=ax5)
    ax5.set_title('Mapa de Calor - Valores Q Máximos', fontsize=14, fontweight='bold')
    ax5.set_xlabel('Columna', fontsize=12)
    ax5.set_ylabel('Fila', fontsize=12)
    
    # 6. Estadísticas finales
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    # Calcular estadísticas
    final_rewards = rewards[-100:] if len(rewards) >= 100 else rewards
    final_steps = steps[-100:] if len(steps) >= 100 else steps
    
    stats_text = f"""
    ESTADÍSTICAS DEL ENTRENAMIENTO
    {'='*40}
    
    Episodios totales: {len(rewards)}
    
    Recompensas:
    • Promedio (últimos 100): {np.mean(final_rewards):.2f}
    • Máxima: {np.max(rewards):.2f}
    • Mínima: {np.min(rewards):.2f}
    
    Pasos por episodio:
    • Promedio (últimos 100): {np.mean(final_steps):.2f}
    • Mínimo: {np.min(steps)}
    • Máximo: {np.max(steps)}
    
    Trayectoria óptima: {len(optimal_path)-1} pasos
    
    Parámetros del algoritmo:
    • Tasa de aprendizaje (α): {agent.alpha}
    • Factor de descuento (γ): {agent.gamma}
    • Epsilon final: {agent.epsilon:.4f}
    """
    
    ax6.text(0.1, 0.95, stats_text, transform=ax6.transAxes,
             fontsize=11, verticalalignment='top', family='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('q_learning_resultados.png', dpi=300, bbox_inches='tight')
    print("\n✓ Visualizaciones guardadas en 'q_learning_resultados.png'")
    plt.show()


def main():
    """
    Función principal que ejecuta el ejemplo de Q-Learning.
    """
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*58 + "║")
    print("║" + "  Q-LEARNING EN GRID WORLD".center(58) + "║")
    print("║" + "  Ejemplo de Aprendizaje por Refuerzo".center(58) + "║")
    print("║" + " "*58 + "║")
    print("╚" + "="*58 + "╝")
    print("\n")
    
    # 1. Crear el entorno
    print("📍 Paso 1: Creando entorno Grid World...")
    env = GridWorld(size=5)
    print("   ✓ Entorno creado exitosamente")
    print(f"   • Tamaño: {env.size}x{env.size}")
    print(f"   • Inicio: {env.start}")
    print(f"   • Meta: {env.goal}")
    print(f"   • Obstáculos: {len(env.obstacles)}")
    
    # 2. Crear el agente
    print("\n🤖 Paso 2: Inicializando agente Q-Learning...")
    agent = QLearningAgent(
        env=env,
        learning_rate=0.1,      # α: Qué tan rápido aprende
        discount_factor=0.95,   # γ: Importancia de recompensas futuras
        epsilon=1.0,            # ε: Exploración inicial (100%)
        epsilon_decay=0.995,    # Decaimiento de exploración
        epsilon_min=0.01        # Exploración mínima (1%)
    )
    print("   ✓ Agente inicializado exitosamente")
    print(f"   • Tasa de aprendizaje: {agent.alpha}")
    print(f"   • Factor de descuento: {agent.gamma}")
    print(f"   • Estrategia: ε-greedy")
    
    # 3. Entrenar el agente
    print("\n🎓 Paso 3: Entrenando agente...")
    print("\n" + "⚠️  IMPORTANTE ".center(60, "="))
    print("Se visualizarán algunos episodios en tiempo real para ver")
    print("cómo el agente aprende paso a paso.")
    print("="*60 + "\n")
    
    # Seleccionar episodios clave para visualizar:
    # - Episodio 1: Agente sin conocimiento (exploración pura)
    # - Episodio 50: Aprendiendo las bases
    # - Episodio 200: Casi experto
    # - Episodio 500: Política óptima
    episodes_to_show = [1, 50, 200, 500]
    
    print(f"📺 Episodios a visualizar: {episodes_to_show}")
    print("   (Los demás episodios se entrenarán sin visualización)\n")
    
    rewards, steps = train_agent(
        env, agent, 
        n_episodes=500, 
        visualize_episodes=episodes_to_show,
        delay=0.2  # 0.2 segundos entre pasos (ajustable)
    )
    
    # 4. Visualizar resultados
    print("\n📊 Paso 4: Generando visualizaciones...")
    visualize_results(env, agent, rewards, steps)
    
    # 5. Mostrar trayectoria óptima
    print("\n🎯 Paso 5: Trayectoria óptima aprendida:")
    optimal_path = agent.get_optimal_path()
    print(f"   Número de pasos: {len(optimal_path)-1}")
    print(f"   Trayectoria: {' → '.join([str(pos) for pos in optimal_path])}")
    
    print("\n" + "="*60)
    print("🎉 ¡PROCESO COMPLETADO EXITOSAMENTE!")
    print("="*60)
    print("\nEl agente ha aprendido a navegar de forma óptima en el Grid World")
    print("utilizando el algoritmo Q-Learning.")
    print("\n")


if __name__ == "__main__":
    main()