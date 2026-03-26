import torch
import random
import numpy as np
from collections import deque
import json
import os

from tetris_game import TetrisGame
from model import Linear_QNet, QTrainer
from helper import plot

MAX_MEMORY = 100_000
BATCH_SIZE = 128
LR = 0.0005

# Inicjalizacja agenta oraz modelu sieci
class Agent:
    def __init__(self):
        self.n_games = 0
        self.epsilon = 0 
        self.gamma = 0.99 
        self.memory = deque(maxlen=MAX_MEMORY)
        self.model = Linear_QNet(28, 256, 40)
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)
        
        # Wczytanie zapisanego modelu i ustawienie bazowej liczby gier
        if self.model.load():
            self.n_games = 190 

    # Pobranie aktualnego wektora stanu ze środowiska gry
    def get_state(self, game):
        return game._get_state()

    # Zapisanie kroku do pamięci powtórek
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    # Trening modelu na większej próbce danych
    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE)
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    # Aktualizacja wag modelu na podstawie pojedynczego, ostatniego kroku
    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    # Wybór akcji
    def get_action(self, state):
        self.epsilon = max(5, 200 - (self.n_games // 10))
        
        final_move = [0] * 40

        if random.randint(0, 200) < self.epsilon:
            move = random.randint(0, 39)
            final_move[move] = 1
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1

        return final_move

# Główna pętla treningowa łącząca agenta ze środowiskiem gry
def train():
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0
    agent = Agent()
    game = TetrisGame()
    
    history_path = './model/history.json'
    
    # Wczytanie zachowanej historii treningu z pliku JSON
    if os.path.exists(history_path):
        try:
            with open(history_path, 'r') as f:
                history_data = json.load(f)
                plot_scores = history_data.get('plot_scores', [])
                plot_mean_scores = history_data.get('plot_mean_scores', [])
                total_score = history_data.get('total_score', 0)
                record = history_data.get('record', 0)
                agent.n_games = history_data.get('n_games', agent.n_games)
                print(f"Wczytano historię: Kontynuacja od gry {agent.n_games}, aktualny rekord: {record}")
        except Exception as e:
            print("Nie udało się wczytać pliku historii (może być uszkodzony):", e)

    print("Rozpoczynam trening (GUI Zawsze Włączone)...")
    
    while True:
        state_old = agent.get_state(game)
        final_move = agent.get_action(state_old)
        
        reward, done, score, reset_signal = game.play_step(final_move)
        
        # Reset parametrów agenta i historii treningu z poziomu UI
        if reset_signal:
            print("\nZresetowano postęp AI i wyzerowano model.\n")
            agent = Agent() 
            agent.n_games = 0
            game.reset()
            plot_scores = []
            plot_mean_scores = []
            total_score = 0
            record = 0
            agent.model.save() 
            
            if os.path.exists(history_path):
                os.remove(history_path)
            continue

        state_new = agent.get_state(game)

        agent.train_short_memory(state_old, final_move, reward, state_new, done)
        agent.remember(state_old, final_move, reward, state_new, done)

        if done:
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)

            if score > record:
                record = score
                agent.model.save()

            # Zapisywanie postępów po każdej pełnej iteracji gry
            if not os.path.exists('./model'):
                os.makedirs('./model')
            with open(history_path, 'w') as f:
                json.dump({
                    'plot_scores': plot_scores,
                    'plot_mean_scores': plot_mean_scores,
                    'total_score': total_score,
                    'record': record,
                    'n_games': agent.n_games
                }, f)
            
            print(f'Gra: {agent.n_games} | Wynik: {score} | Rekord: {record}')
            plot(plot_scores, plot_mean_scores)

if __name__ == '__main__':
    train()