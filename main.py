import tkinter as tk
from tkinter import messagebox
import threading
import sys

# --- IMPORTY MODUŁÓW AGENTÓW ---
import DQN_agent as dqn_module
import genetic_agent as ga_module

# --- FUNKCJE OBSŁUGI WYBORU MODELU ---
def start_dqn():
    root.destroy()
    print("Wybrano model Deep Q-Network (DQN)")
    dqn_module.train()

def start_ga():
    root.destroy()
    print("Wybrano model Algorytmu Genetycznego (GA)")
    ga_module.train_genetic()

# --- KONFIGURACJA I URUCHOMIENIE INTERFEJSU (GUI) ---
root = tk.Tk()
root.title("Tetris AI - Wybór Modelu")
root.geometry("300x200")

label = tk.Label(root, text="Wybierz model do uruchomienia:", pady=20)
label.pack()

btn_dqn = tk.Button(root, text="Deep Q-Network (DQN)", width=25, command=start_dqn, bg="#add8e6")
btn_dqn.pack(pady=5)

btn_ga = tk.Button(root, text="Algorytm Genetyczny (GA)", width=25, command=start_ga, bg="#90ee90")
btn_ga.pack(pady=5)

root.mainloop()