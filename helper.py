import matplotlib
matplotlib.use('TkAgg') 
import matplotlib.pyplot as plt
import os

# --- KONFIGURACJA MATPLOTLIB I OKNA WYKRESU ---
plt.ion()
fig = plt.figure()

try:
    manager = plt.get_current_fig_manager()
    manager.window.wm_geometry("+700+50")
except Exception:
    pass

# --- OBSŁUGA ZAMKNIĘCIA OKNA ---
def handle_close(evt):
    print("\nZamknięto okno wykresu. Kończenie pracy programu...")
    os._exit(0)

fig.canvas.mpl_connect('close_event', handle_close)

# --- WYKRES TRENINGU DLA DEEP Q-NETWORK (DQN) ---
def plot(scores, mean_scores):
    if not plt.get_fignums():
        os._exit(0)

    plt.clf()
    plt.title('Trening Agenta AI (Deep Q-Network)')
    plt.xlabel('Liczba gier')
    plt.ylabel('Wynik')
    
    plt.plot(scores, label='Wynik w danej grze', color='blue')
    plt.plot(mean_scores, label='Średni wynik', color='orange')
    plt.ylim(ymin=0)

    if len(scores) > 0:
        plt.text(len(scores)-1, scores[-1], str(scores[-1]))
        plt.text(len(mean_scores)-1, mean_scores[-1], str(mean_scores[-1]))
        
    plt.legend(loc='upper left')
    
    try:
        plt.pause(0.1)
    except Exception:
        pass

# --- WYKRES TRENINGU DLA ALGORYTMU GENETYCZNEGO (GA) ---
def plot_genetic(fitness_scores, mean_fitness):
    if not plt.get_fignums():
        os._exit(0)

    plt.clf()
    plt.title('Ewolucja Agenta AI (Algorytm Genetyczny)')
    plt.xlabel('Generacja')
    plt.ylabel('Przystosowanie (Fitness)')
    
    plt.plot(fitness_scores, label='Top Fitness (Najlepszy)', color='green')
    plt.plot(mean_fitness, label='Średni Fitness Populacji', color='orange')
    
    if len(fitness_scores) > 0:
        plt.text(len(fitness_scores)-1, fitness_scores[-1], f"{fitness_scores[-1]:.1f}")
        plt.text(len(mean_fitness)-1, mean_fitness[-1], f"{mean_fitness[-1]:.1f}")
        
    plt.legend(loc='upper left')
    
    try:
        plt.pause(0.1)
    except Exception:
        pass