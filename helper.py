import matplotlib
matplotlib.use('TkAgg') 
import matplotlib.pyplot as plt

# Włączenie dynamicznego odświeżania wykresu
plt.ion()

def plot(scores, mean_scores):
    plt.clf()
    
    plt.title('Trening Agenta AI')
    plt.xlabel('Liczba gier')
    plt.ylabel('Wynik')
    
    plt.plot(scores, label='Wynik w danej grze', color='blue')
    plt.plot(mean_scores, label='Średni wynik', color='orange')
    plt.ylim(ymin=0)

    if len(scores) > 0:
        plt.text(len(scores)-1, scores[-1], str(scores[-1]))
        plt.text(len(mean_scores)-1, mean_scores[-1], str(mean_scores[-1]))
        
    plt.legend(loc='upper left')
    
    plt.pause(0.1)