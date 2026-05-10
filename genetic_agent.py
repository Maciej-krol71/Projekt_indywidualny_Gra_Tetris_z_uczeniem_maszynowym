import torch
import numpy as np
import random
import copy
import os
import json
from tetris_game import TetrisGame
from model import Linear_QNet
from helper import plot_genetic

# --- STAŁE KONFIGURACYJNE ---
POP_SIZE = 20
GENERATIONS = 500
MUTATION_RATE = 0.05
HISTORY_PATH = './model/history_ga.json'
POPULATION_PATH = './model/population_ga.pth'

# --- KLASA AGENTA GENETYCZNEGO ---
class GeneticAgent:
    def __init__(self, model=None):
        self.model = model if model else Linear_QNet(13, 64, 1)
        self.fitness = 0

    # Wybór najlepszego ruchu na podstawie oceny wszystkich możliwych stanów planszy
    def get_action(self, game):
        next_states = game.get_next_states()
        
        if not next_states:
            return (0, 0) 
            
        best_value = -float('inf')
        best_action = None
        
        for action, state in next_states.items():
            state_tensor = torch.tensor(state, dtype=torch.float)
            with torch.no_grad():
                value = self.model(state_tensor).item()
            
            if value > best_value:
                best_value = value
                best_action = action
                
        return best_action

    # Losowa mutacja wag sieci neuronowej agenta
    def mutate(self, rate):
        for param in self.model.parameters():
            if random.random() < rate:
                mutation = torch.randn_like(param) * 0.1
                param.data += mutation

# --- OBSŁUGA ZAPISU I ODCZYTU STANU EWOLUCJI ---
def save_checkpoint(population, generation, best_fitness, history_scores, history_mean):
    if not os.path.exists('./model'): os.makedirs('./model')
    with open(HISTORY_PATH, 'w') as f:
        json.dump({
            'generation': generation, 'best_fitness': float(best_fitness),
            'history_scores': history_scores, 'history_mean': history_mean
        }, f)
    pop_states = [agent.model.state_dict() for agent in population]
    torch.save(pop_states, POPULATION_PATH)

def load_checkpoint():
    if os.path.exists(HISTORY_PATH) and os.path.exists(POPULATION_PATH):
        try:
            with open(HISTORY_PATH, 'r') as f: data = json.load(f)
            pop_states = torch.load(POPULATION_PATH)
            population = []
            for state in pop_states:
                model = Linear_QNet(13, 64, 1) 
                model.load_state_dict(state)
                population.append(GeneticAgent(model))
            print(f"Wczytano ewolucję od generacji: {data['generation']}")
            return population, data['generation'], data['best_fitness'], data['history_scores'], data['history_mean']
        except Exception:
            pass
    return None, 1, -999999, [], []

# --- GŁÓWNA PĘTLA TRENINGOWA (ALGORYTM GENETYCZNY) ---
def train_genetic():
    game = TetrisGame()
    population, current_gen, best_overall_fitness, history_scores, history_mean = load_checkpoint()
    
    if not population:
        population = [GeneticAgent() for _ in range(POP_SIZE)]

    while current_gen <= GENERATIONS:
        triggered_reset = False
        
        # Ocena każdego agenta w bieżącej populacji
        for i, agent in enumerate(population):
            game.reset()
            total_reward = 0
            done = False
            
            while not done:
                action = agent.get_action(game) 
                
                ui_info = [
                    f"Tryb: AI State-Value",
                    f"Generacja: {current_gen}",
                    f"Agent: {i+1}/{POP_SIZE}",
                    f"Fit: {total_reward:.1f}",
                    f"Top Fit: {best_overall_fitness:.1f}",
                    f"",
                    f"[R] Zresetuj Ewolucję"
                ]
                
                reward, done, score, reset_signal = game.play_step(action, extra_ui_info=ui_info)
                total_reward += reward 
                
                if reset_signal:
                    if os.path.exists(HISTORY_PATH): os.remove(HISTORY_PATH)
                    if os.path.exists(POPULATION_PATH): os.remove(POPULATION_PATH)
                    population = [GeneticAgent() for _ in range(POP_SIZE)]
                    current_gen = 1
                    best_overall_fitness = -999999
                    history_scores, history_mean = [], []
                    plot_genetic(history_scores, history_mean)
                    game.reset()
                    triggered_reset = True
                    break 
                    
            if triggered_reset: break 
            agent.fitness = total_reward
            
        if triggered_reset: continue
            
        # Sortowanie populacji od najlepszego do najgorszego (selekcja)
        population.sort(key=lambda x: x.fitness, reverse=True)
        best_agent = population[0]
        
        if best_agent.fitness > best_overall_fitness:
            best_overall_fitness = best_agent.fitness
        
        history_scores.append(best_agent.fitness)
        history_mean.append(np.mean([a.fitness for a in population]))
        plot_genetic(history_scores, history_mean)
        
        save_checkpoint(population, current_gen + 1, best_overall_fitness, history_scores, history_mean)
        
        # --- PROCES REPRODUKCJI I MUTACJI ---
        new_population = []
        
        # Elitaryzm: przepisanie najlepszych osobników bez zmian
        for i in range(min(3, POP_SIZE)):
            new_population.append(copy.deepcopy(population[i]))
            
        # Zapełnienie reszty populacji zmutowanymi klonami elity
        while len(new_population) < POP_SIZE:
            parent = random.choice(population[:3])
            child = copy.deepcopy(parent)
            child.mutate(MUTATION_RATE)
            new_population.append(child)
            
        population = new_population
        current_gen += 1

if __name__ == '__main__':
    train_genetic()