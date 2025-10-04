"""
Deep Q-Network (DQN) en Grid World
===================================

Este script implementa el algoritmo Deep Q-Network (DQN) usando redes neuronales
para resolver un problema de navegación en un entorno de cuadrícula (Grid World).

EVOLUCIÓN DE Q-LEARNING A DQN:
- Q-Learning clásico: Usa Q-table (diccionario) → Limitado a espacios pequeños
- DQN: Usa Red Neuronal para aproximar Q(s,a) → Escala a espacios grandes

INNOVACIONES CLAVE DE DQN:
1. Red Neuronal en lugar de Q-table
2. Experience Replay: Aprende de experiencias pasadas almacenadas
3. Target Network: Red separada para estabilizar aprendizaje

Autor: Estudiante de Maestría en Analítica y Ciencia de Datos - EAFIT
Materia: Aprendizaje Automático
Tema: Aprendizaje por Refuerzo - Deep Q-Learning
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Deque
from collections import deque
import random
import warnings
from matplotlib.patches import Rectangle
warnings.filterwarnings('ignore')

# Intentar importar PyTorch (red neuronal)
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False
    print("WARNING: PyTorch no encontrado. Instalando...")
    print("Por favor ejecuta: pip install torch")

# Configuración del estilo de los gráficos
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Habilitar modo interactivo para visualizaciones en tiempo real
plt.ion()


class GridWorld:
    """
    Clase que representa el entorno de Grid World.
    Mismo entorno que Q-Learning y SARSA para comparación.
    """
    
    def __init__(self, size: int = 5):
        """Inicializa el entorno Grid World."""
        self.size = size
        self.start = (0, 0)
        self.goal = (4, 4)
        
        # Obstáculos (misma configuración que Q-Learning/SARSA)
        self.obstacles = [
            (1, 1), (2, 3), (3, 0), (3, 1), (0, 3), (0, 4)
        ]
        
        # Acciones: 0=Arriba, 1=Derecha, 2=Abajo, 3=Izquierda
        self.actions = [0, 1, 2, 3]
        self.action_names = ['Arriba', 'Derecha', 'Abajo', 'Izquierda']
        
        self.action_effects = {
            0: (-1, 0),  # Arriba
            1: (0, 1),   # Derecha
            2: (1, 0),   # Abajo
            3: (0, -1),  # Izquierda
        }
        
        self.current_state = self.start
        
    def reset(self) -> Tuple[int, int]:
        """Reinicia el entorno al estado inicial."""
        self.current_state = self.start
        return self.current_state
    
    def step(self, action: int) -> Tuple[Tuple[int, int], float, bool]:
        """Ejecuta una acción en el entorno."""
        delta = self.action_effects[action]
        new_state = (
            self.current_state[0] + delta[0],
            self.current_state[1] + delta[1]
        )
        
        if self._is_valid_state(new_state):
            self.current_state = new_state
            if new_state == self.goal:
                return new_state, 100.0, True
            else:
                return new_state, -0.1, False
        else:
            return self.current_state, -1.0, False
    
    def _is_valid_state(self, state: Tuple[int, int]) -> bool:
        """Verifica si un estado es válido."""
        row, col = state
        if row < 0 or row >= self.size or col < 0 or col >= self.size:
            return False
        if state in self.obstacles:
            return False
        return True
    
    def state_to_vector(self, state: Tuple[int, int]) -> np.ndarray:
        """
        Convierte estado (tupla) a vector numérico para la red neuronal.
        
        INNOVACIÓN DQN: La red neuronal necesita entrada numérica.
        Aquí usamos codificación simple: [fila, columna, fila_normalizada, col_normalizada]
        
        En problemas más complejos (ej: Atari), usarías imágenes como entrada.
        """
        row, col = state
        # Normalizar entre 0 y 1
        row_norm = row / (self.size - 1)
        col_norm = col / (self.size - 1)
        
        # Vector de características: [fila, columna, fila_norm, col_norm]
        return np.array([row, col, row_norm, col_norm], dtype=np.float32)
    
    def render(self, ax=None, path: List[Tuple[int, int]] = None, 
               current_pos: Tuple[int, int] = None, rewards: List[float] = None,
               episode_info: str = ""):
        """Renderiza el entorno Grid World."""
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 10))
        
        ax.clear()
        
        # Crear grid
        for i in range(self.size):
            for j in range(self.size):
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
                
                rect = Rectangle((j, self.size - 1 - i), 1, 1,
                                linewidth=2, edgecolor='black',
                                facecolor=color, alpha=0.7)
                ax.add_patch(rect)
                
                if label:
                    ax.text(j + 0.5, self.size - 1 - i + 0.5, label,
                           ha='center', va='center', fontsize=20,
                           fontweight='bold', color='black')
        
        # Dibujar camino
        if path and len(path) > 1:
            for idx in range(len(path) - 1):
                start_pos = path[idx]
                end_pos = path[idx + 1]
                
                start_x = start_pos[1] + 0.5
                start_y = self.size - 1 - start_pos[0] + 0.5
                end_x = end_pos[1] + 0.5
                end_y = self.size - 1 - end_pos[0] + 0.5
                
                if rewards and idx < len(rewards):
                    reward = rewards[idx]
                    if reward > 50:
                        color = 'lime'
                        linewidth = 4
                        alpha = 1.0
                    elif reward < -0.5:
                        color = 'red'
                        linewidth = 3
                        alpha = 0.8
                    else:
                        color = 'orange'
                        linewidth = 2.5
                        alpha = 0.7
                else:
                    color = 'blue'
                    linewidth = 2.5
                    alpha = 0.7
                
                ax.annotate('', xy=(end_x, end_y), xytext=(start_x, start_y),
                           arrowprops=dict(arrowstyle='->', lw=linewidth,
                                         color=color, alpha=alpha))
        
        # Marcar posición actual
        if current_pos:
            curr_x = current_pos[1] + 0.5
            curr_y = self.size - 1 - current_pos[0] + 0.5
            ax.plot(curr_x, curr_y, 'y*', markersize=30, 
                   markeredgecolor='black', markeredgewidth=2)
        
        ax.set_xlim(0, self.size)
        ax.set_ylim(0, self.size)
        ax.set_aspect('equal')
        ax.set_xticks(range(self.size + 1))
        ax.set_yticks(range(self.size + 1))
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('Columna', fontsize=12, fontweight='bold')
        ax.set_ylabel('Fila', fontsize=12, fontweight='bold')
        
        if episode_info:
            ax.set_title(episode_info, fontsize=14, fontweight='bold', pad=20)
        else:
            ax.set_title('Grid World - Deep Q-Network (DQN)', 
                        fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()


class DQNetwork(nn.Module):
    """
    Red Neuronal que aproxima la función Q(s,a).
    
    ARQUITECTURA:
    Input: Vector de estado (4 dimensiones en nuestro caso)
    Hidden Layer 1: 128 neuronas + ReLU
    Hidden Layer 2: 128 neuronas + ReLU
    Output: 4 neuronas (una por cada acción) → Q-values
    
    DIFERENCIA CLAVE CON Q-TABLE:
    - Q-Table: Almacena un valor para cada par (estado, acción) → Requiere memoria exponencial
    - DQN: Aproxima Q(s,a) con una función (red neuronal) → Generaliza a estados no vistos
    """
    
    def __init__(self, state_dim: int, action_dim: int):
        """
        Inicializa la red neuronal.
        
        Args:
            state_dim: Dimensión del vector de estado (4 en nuestro caso)
            action_dim: Número de acciones posibles (4: arriba, derecha, abajo, izquierda)
        """
        super(DQNetwork, self).__init__()
        
        # Capas de la red
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_dim)
        
    def forward(self, state):
        """
        Propagación hacia adelante (forward pass).
        
        Args:
            state: Tensor con el estado (batch_size, state_dim)
            
        Returns:
            Q-values para cada acción (batch_size, action_dim)
        """
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        q_values = self.fc3(x)
        return q_values


class ReplayMemory:
    """
    Memoria de Experiencias (Experience Replay).
    
    INNOVACIÓN CLAVE DE DQN #1:
    En lugar de aprender solo de la experiencia actual, DQN almacena experiencias
    pasadas y aprende de muestras aleatorias de ellas.
    
    BENEFICIOS:
    1. Rompe correlación temporal entre experiencias consecutivas
    2. Permite reutilizar experiencias múltiples veces
    3. Estabiliza el aprendizaje
    """
    
    def __init__(self, capacity: int = 10000):
        """
        Inicializa la memoria de replay.
        
        Args:
            capacity: Máximo número de experiencias a almacenar
        """
        self.memory = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """
        Almacena una experiencia en la memoria.
        
        Experiencia = (estado, acción, recompensa, siguiente_estado, terminado)
        """
        self.memory.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int):
        """
        Muestrea un batch aleatorio de experiencias.
        
        Args:
            batch_size: Número de experiencias a muestrear
            
        Returns:
            Batch de experiencias
        """
        return random.sample(self.memory, batch_size)
    
    def __len__(self):
        """Retorna el número de experiencias almacenadas."""
        return len(self.memory)


class DQNAgent:
    """
    Agente que implementa el algoritmo Deep Q-Network (DQN).
    
    COMPONENTES CLAVE:
    1. Policy Network: Red neuronal que predice Q-values
    2. Target Network: Copia de la policy network que se actualiza lentamente
    3. Replay Memory: Memoria de experiencias pasadas
    4. Epsilon-Greedy: Estrategia de exploración/explotación
    """
    
    def __init__(self, env: GridWorld, learning_rate: float = 0.001,
                 discount_factor: float = 0.95, epsilon: float = 1.0,
                 epsilon_decay: float = 0.995, epsilon_min: float = 0.01,
                 memory_capacity: int = 10000, batch_size: int = 64,
                 target_update_freq: int = 10):
        """
        Inicializa el agente DQN.
        
        Args:
            env: Entorno Grid World
            learning_rate: Tasa de aprendizaje para el optimizador
            discount_factor (gamma): Factor de descuento
            epsilon: Probabilidad inicial de exploración
            epsilon_decay: Factor de decaimiento de epsilon
            epsilon_min: Valor mínimo de epsilon
            memory_capacity: Capacidad de la memoria de replay
            batch_size: Tamaño del batch para entrenamiento
            target_update_freq: Frecuencia de actualización de target network
        """
        self.env = env
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        # Dimensiones
        self.state_dim = 4  # [fila, columna, fila_norm, col_norm]
        self.action_dim = len(env.actions)
        
        # Redes neuronales
        self.policy_net = DQNetwork(self.state_dim, self.action_dim)
        self.target_net = DQNetwork(self.state_dim, self.action_dim)
        
        # INNOVACIÓN #2: Target Network
        # Copiar pesos de policy_net a target_net
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Modo evaluación (no entrenar)
        
        # Optimizador (Adam)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        
        # Memoria de replay
        self.memory = ReplayMemory(capacity=memory_capacity)
        
        # Contador de actualizaciones
        self.update_count = 0
        
    def choose_action(self, state: Tuple[int, int]) -> int:
        """
        Elige una acción usando estrategia epsilon-greedy.
        
        Args:
            state: Estado actual (tupla)
            
        Returns:
            Acción elegida
        """
        # Exploración: acción aleatoria
        if random.random() < self.epsilon:
            return random.choice(self.env.actions)
        
        # Explotación: usar red neuronal
        state_vector = self.env.state_to_vector(state)
        state_tensor = torch.FloatTensor(state_vector).unsqueeze(0)
        
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        
        return q_values.argmax().item()
    
    def store_experience(self, state, action, reward, next_state, done):
        """Almacena una experiencia en la memoria de replay."""
        state_vector = self.env.state_to_vector(state)
        next_state_vector = self.env.state_to_vector(next_state)
        self.memory.push(state_vector, action, reward, next_state_vector, done)
    
    def train_step(self):
        """
        Realiza un paso de entrenamiento usando Experience Replay.
        
        PROCESO:
        1. Muestrear batch de experiencias de la memoria
        2. Calcular Q-values actuales (policy network)
        3. Calcular Q-values objetivo (target network)
        4. Calcular pérdida (MSE entre Q actual y Q objetivo)
        5. Backpropagation y actualización de pesos
        """
        # Verificar si hay suficientes experiencias
        if len(self.memory) < self.batch_size:
            return
        
        # Muestrear batch de experiencias
        batch = self.memory.sample(self.batch_size)
        
        # Separar componentes del batch
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convertir a tensores
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones)
        
        # Q-values actuales (policy network)
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1))
        
        # Q-values objetivo (target network)
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        # Calcular pérdida (Mean Squared Error)
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)
        
        # Optimización
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Actualizar contador
        self.update_count += 1
        
        # Actualizar target network periódicamente
        if self.update_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        
        return loss.item()
    
    def decay_epsilon(self):
        """Reduce epsilon para disminuir exploración."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def get_optimal_path(self) -> List[Tuple[int, int]]:
        """Obtiene el camino óptimo usando la policy network."""
        path = [self.env.start]
        current_state = self.env.start
        visited = set()
        max_steps = 100
        steps = 0
        
        while current_state != self.env.goal and steps < max_steps:
            visited.add(current_state)
            
            # Usar red neuronal para elegir acción (sin exploración)
            state_vector = self.env.state_to_vector(current_state)
            state_tensor = torch.FloatTensor(state_vector).unsqueeze(0)
            
            with torch.no_grad():
                q_values = self.policy_net(state_tensor)
            
            best_action = q_values.argmax().item()
            
            # Simular paso
            delta = self.env.action_effects[best_action]
            next_state = (
                current_state[0] + delta[0],
                current_state[1] + delta[1]
            )
            
            if self.env._is_valid_state(next_state) and next_state not in visited:
                path.append(next_state)
                current_state = next_state
            else:
                break
            
            steps += 1
        
        return path


def visualize_episode_live(env: GridWorld, agent: DQNAgent, 
                           episode_num: int, max_steps: int = 200, 
                           delay: float = 0.3):
    """Visualiza un episodio completo en tiempo real."""
    fig, ax = plt.subplots(figsize=(10, 10))
    
    state = env.reset()
    path = [state]
    rewards = []
    total_reward = 0
    steps = 0
    done = False
    
    while not done and steps < max_steps:
        # Elegir acción
        action = agent.choose_action(state)
        
        # Ejecutar acción
        next_state, reward, done = env.step(action)
        
        # Almacenar experiencia
        agent.store_experience(state, action, reward, next_state, done)
        
        # Entrenar (si hay suficientes experiencias)
        agent.train_step()
        
        # Guardar información
        path.append(next_state)
        rewards.append(reward)
        total_reward += reward
        steps += 1
        
        # Visualizar
        ax.clear()
        info = (f"EPISODIO {episode_num} - Paso {steps}/{max_steps}\n"
                f"Recompensa acumulada: {total_reward:.2f} | "
                f"Epsilon: {agent.epsilon*100:.1f}% | "
                f"Memoria: {len(agent.memory)} exp")
        env.render(ax=ax, path=path, current_pos=next_state, 
                  rewards=rewards, episode_info=info)
        
        plt.draw()
        plt.pause(delay)
        
        state = next_state
    
    # Resultado final
    ax.clear()
    final_info = (f"EPISODIO {episode_num} COMPLETADO\n"
                 f"Pasos: {steps} | Recompensa: {total_reward:.2f} | "
                 f"Estado: {'META ALCANZADA' if done else 'Maximo pasos'}")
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
    
    agent.decay_epsilon()
    
    return total_reward, steps


def train_agent(env: GridWorld, agent: DQNAgent, 
                n_episodes: int = 500, visualize_episodes: List[int] = None,
                delay: float = 0.3):
    """Entrena el agente DQN."""
    rewards_per_episode = []
    steps_per_episode = []
    losses = []
    
    if visualize_episodes is None:
        visualize_episodes = [1, 50, 200, 500]
    
    print("="*70)
    print("INICIANDO ENTRENAMIENTO DEL AGENTE DQN")
    print("="*70)
    print(f"Red Neuronal: {agent.state_dim} input -> 128 -> 128 -> {agent.action_dim} output")
    print(f"Memoria de Replay: Capacidad {agent.memory.memory.maxlen}")
    print(f"Target Network: Actualiza cada {agent.target_update_freq} steps")
    
    if visualize_episodes:
        print(f"Se visualizaran los episodios: {visualize_episodes}")
    
    for episode in range(1, n_episodes + 1):
        if episode in visualize_episodes:
            print(f"\n>>> Visualizando episodio {episode}...")
            episode_reward, episode_steps = visualize_episode_live(
                env, agent, episode, max_steps=200, delay=delay
            )
        else:
            state = env.reset()
            episode_reward = 0
            episode_steps = 0
            done = False
            max_steps = 200
            
            while not done and episode_steps < max_steps:
                action = agent.choose_action(state)
                next_state, reward, done = env.step(action)
                
                agent.store_experience(state, action, reward, next_state, done)
                loss = agent.train_step()
                
                if loss is not None:
                    losses.append(loss)
                
                episode_reward += reward
                episode_steps += 1
                state = next_state
            
            agent.decay_epsilon()
        
        rewards_per_episode.append(episode_reward)
        steps_per_episode.append(episode_steps)
        
        if episode % 50 == 0:
            avg_reward = np.mean(rewards_per_episode[-50:])
            avg_steps = np.mean(steps_per_episode[-50:])
            avg_loss = np.mean(losses[-100:]) if losses else 0
            print(f"Episodio {episode}/{n_episodes} | "
                  f"Recompensa: {avg_reward:.2f} | "
                  f"Pasos: {avg_steps:.1f} | "
                  f"Loss: {avg_loss:.4f} | "
                  f"Epsilon: {agent.epsilon*100:.1f}%")
    
    print("\n" + "="*70)
    print("ENTRENAMIENTO COMPLETADO")
    print("="*70)
    
    return rewards_per_episode, steps_per_episode, losses


def visualize_results(env: GridWorld, agent: DQNAgent, 
                     rewards: List[float], steps: List[int], losses: List[float]):
    """Genera visualizaciones del proceso de aprendizaje."""
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Grid World
    ax1 = plt.subplot(2, 3, 1)
    env.render(ax=ax1)
    
    # 2. Progreso de recompensas
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(rewards, alpha=0.3, color='blue', label='Recompensa por episodio')
    window = 50
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax2.plot(range(window-1, len(rewards)), moving_avg, 
                color='red', linewidth=2, label=f'Promedio movil ({window} eps)')
    ax2.set_xlabel('Episodio', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Recompensa Total', fontsize=11, fontweight='bold')
    ax2.set_title('Progreso del Aprendizaje - Recompensas', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Progreso de eficiencia
    ax3 = plt.subplot(2, 3, 3)
    ax3.plot(steps, alpha=0.5, color='green', label='Pasos por episodio')
    if len(steps) >= window:
        moving_avg_steps = np.convolve(steps, np.ones(window)/window, mode='valid')
        ax3.plot(range(window-1, len(steps)), moving_avg_steps, 
                color='orange', linewidth=2, label=f'Promedio movil ({window} eps)')
    ax3.set_xlabel('Episodio', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Numero de Pasos', fontsize=11, fontweight='bold')
    ax3.set_title('Progreso del Aprendizaje - Eficiencia', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Trayectoria óptima
    ax4 = plt.subplot(2, 3, 4)
    optimal_path = agent.get_optimal_path()
    env.render(ax=ax4, path=optimal_path)
    ax4.set_title(f'Trayectoria Optima Aprendida ({len(optimal_path)-1} pasos)', 
                 fontsize=12, fontweight='bold')
    
    # 5. Pérdida de entrenamiento
    ax5 = plt.subplot(2, 3, 5)
    if losses:
        ax5.plot(losses, alpha=0.3, color='purple', label='Loss por batch')
        if len(losses) >= 100:
            moving_avg_loss = np.convolve(losses, np.ones(100)/100, mode='valid')
            ax5.plot(range(99, len(losses)), moving_avg_loss, 
                    color='darkred', linewidth=2, label='Promedio movil (100 batches)')
    ax5.set_xlabel('Training Step', fontsize=11, fontweight='bold')
    ax5.set_ylabel('MSE Loss', fontsize=11, fontweight='bold')
    ax5.set_title('Perdida de Entrenamiento (DQN)', fontsize=12, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Estadísticas
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    stats_text = f"""
    ESTADISTICAS DEL ENTRENAMIENTO DQN
    =====================================
    
    Episodios totales: {len(rewards)}
    
    Recompensas:
    - Promedio (ultimos 100): {np.mean(rewards[-100:]):.2f}
    - Maxima: {max(rewards):.2f}
    - Minima: {min(rewards):.2f}
    
    Pasos por episodio:
    - Promedio (ultimos 100): {np.mean(steps[-100:]):.2f}
    - Minimo: {min(steps)}
    - Maximo: {max(steps)}
    
    Trayectoria optima: {len(optimal_path)-1} pasos
    
    Red Neuronal:
    - Arquitectura: {agent.state_dim}-128-128-{agent.action_dim}
    - Parametros totales: {sum(p.numel() for p in agent.policy_net.parameters())}
    - Experiencias en memoria: {len(agent.memory)}
    
    Parametros:
    - Gamma: {agent.gamma}
    - Epsilon final: {agent.epsilon:.4f}
    - Batch size: {agent.batch_size}
    """
    
    ax6.text(0.1, 0.9, stats_text, transform=ax6.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig('dqn_resultados.png', dpi=300, bbox_inches='tight')
    print("\nResultados guardados en: dqn_resultados.png")
    plt.show()


def compare_algorithms():
    """Muestra comparación entre Q-Learning, SARSA y DQN."""
    print("\n" + "="*80)
    print("COMPARACION: Q-LEARNING vs SARSA vs DQN")
    print("="*80)
    
    comparison = """
    CARACTERISTICA        | Q-LEARNING      | SARSA           | DQN (Deep Q-Network)
    ----------------------+------------------+-----------------+---------------------------
    Representacion Q      | Q-table         | Q-table         | Red Neuronal
                          | (diccionario)   | (diccionario)   | (aproximador universal)
    ----------------------+------------------+-----------------+---------------------------
    Tipo de politica      | Off-policy      | On-policy       | Off-policy
    ----------------------+------------------+-----------------+---------------------------
    Escalabilidad         | Limitada        | Limitada        | ALTA
                          | (espacios       | (espacios       | (millones de estados)
                          | pequenos)       | pequenos)       |
    ----------------------+------------------+-----------------+---------------------------
    Memoria               | No              | No              | SI (Experience Replay)
    ----------------------+------------------+-----------------+---------------------------
    Estabilidad           | Estable         | Estable         | Target Network
                          |                 |                 | (doble red)
    ----------------------+------------------+-----------------+---------------------------
    Generalizacion        | No              | No              | SI (aprende patrones)
    ----------------------+------------------+-----------------+---------------------------
    Complejidad           | Simple          | Simple          | Compleja
    ----------------------+------------------+-----------------+---------------------------
    Velocidad             | Rapida          | Rapida          | Mas lenta (entrenamiento)
                          |                 |                 | Rapida (inferencia)
    ----------------------+------------------+-----------------+---------------------------
    Ejemplos de uso       | Grid World 5x5  | Grid World 5x5  | Atari games
                          | Laberintos      | Robots reales   | Go, Chess
                          | simples         |                 | Robotica compleja
    
    
    EVOLUCION HISTORICA:
    
    1989: Q-Learning (Watkins)
          ↓
          Limitado a espacios de estados pequenos
          ↓
    1996: SARSA (Rummery & Niranjan)
          ↓
          Mas seguro para aplicaciones reales, pero misma limitacion
          ↓
    2013: DQN (DeepMind - Mnih et al.)
          ↓
          REVOLUCION: Combina Deep Learning + Q-Learning
          ↓
    2015: DQN juega Atari a nivel humano (Nature paper)
          ↓
    2016: AlphaGo derrota al campeon mundial de Go
    
    
    INNOVACIONES CLAVE DE DQN:
    
    1. RED NEURONAL en lugar de Q-table
       → Permite aproximar Q(s,a) para estados nunca vistos
       → Escala a espacios de estados gigantes (ej: imagenes)
    
    2. EXPERIENCE REPLAY
       → Almacena experiencias pasadas en memoria
       → Aprende de muestras aleatorias (rompe correlacion temporal)
       → Reutiliza experiencias multiples veces
    
    3. TARGET NETWORK
       → Red separada que se actualiza lentamente
       → Estabiliza el aprendizaje
       → Evita "perseguir un objetivo movil"
    
    
    CUANDO USAR CADA UNO:
    
    Q-Learning Clasico:
    - Espacio de estados pequeno (< 1000 estados)
    - Problema bien definido y simple
    - Necesitas solucion rapida y entendible
    - Ejemplo: Grid World 5x5, Tic-Tac-Toe
    
    SARSA:
    - Espacio de estados pequeno
    - Aplicacion con consecuencias reales (robot)
    - Prefieres seguridad sobre optimalidad
    - Ejemplo: Robot navegando, vehiculo autonomo simple
    
    DQN:
    - Espacio de estados GRANDE (millones)
    - Input de alta dimension (imagenes, sensores)
    - Necesitas generalizacion
    - Tienes poder de computo (GPU)
    - Ejemplo: Juegos Atari, Go, robotica compleja
    """
    
    print(comparison)
    print("="*80)


def main():
    """Función principal."""
    if not PYTORCH_AVAILABLE:
        print("\nERROR: PyTorch no esta instalado.")
        print("Por favor ejecuta: pip install torch")
        return
    
    print("\n" + "="*80)
    print("DEEP Q-NETWORK (DQN) EN GRID WORLD")
    print("Red Neuronal + Experience Replay + Target Network")
    print("="*80)
    
    # Crear entorno
    env = GridWorld(size=5)
    
    # Crear agente DQN
    agent = DQNAgent(
        env=env,
        learning_rate=0.001,    # Tasa de aprendizaje para Adam
        discount_factor=0.95,   # Gamma
        epsilon=1.0,            # Exploración inicial
        epsilon_decay=0.995,    # Decaimiento
        epsilon_min=0.08,       # Exploración mínima
        memory_capacity=10000,  # Capacidad de replay memory
        batch_size=64,          # Tamaño de batch
        target_update_freq=10   # Frecuencia actualización target network
    )
    
    # Entrenar
    rewards, steps, losses = train_agent(
        env=env,
        agent=agent,
        n_episodes=500,
        visualize_episodes=[1, 50, 200, 500],
        delay=0.2
    )
    
    # Visualizar resultados
    print("\nGenerando visualizaciones finales...")
    visualize_results(env, agent, rewards, steps, losses)
    
    # Comparación
    compare_algorithms()
    
    # Resumen
    print("\n" + "="*80)
    print("RESUMEN FINAL")
    print("="*80)
    print(f"Recompensa final promedio: {np.mean(rewards[-100:]):.2f}")
    print(f"Pasos finales promedio: {np.mean(steps[-100:]):.2f}")
    print(f"Trayectoria optima: {len(agent.get_optimal_path())-1} pasos")
    print(f"Epsilon final: {agent.epsilon*100:.1f}%")
    print(f"Experiencias almacenadas: {len(agent.memory)}")
    print(f"Parametros de la red: {sum(p.numel() for p in agent.policy_net.parameters())}")
    print("="*80)


if __name__ == "__main__":
    main()
