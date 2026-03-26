import pygame
import random
import numpy as np
import sys
import matplotlib.pyplot as plt

# Inicjalizacja silnika i czcionek
pygame.init()
font = pygame.font.Font(pygame.font.match_font('arial'), 25)

# Konfiguracja kolorów i stałych wymiarów planszy
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
COLORS = [
    (0, 255, 255), (0, 0, 255), (255, 165, 0), (255, 255, 0),
    (0, 255, 0), (128, 0, 128), (255, 0, 0)
]

BLOCK_SIZE = 30
COLS = 10
ROWS = 20
PLAY_WIDTH = COLS * BLOCK_SIZE
PLAY_HEIGHT = ROWS * BLOCK_SIZE
WIDTH = PLAY_WIDTH + 200
HEIGHT = PLAY_HEIGHT

# Definicje kształtów klocków
SHAPES = [
    [[1, 1, 1, 1]], [[1, 0, 0], [1, 1, 1]], [[0, 0, 1], [1, 1, 1]],
    [[1, 1], [1, 1]], [[0, 1, 1], [1, 1, 0]], [[0, 1, 0], [1, 1, 1]],
    [[1, 1, 0], [0, 1, 1]]
]

# Reprezentacja pojedynczego klocka na planszy
class Piece:
    def __init__(self, x, y, shape_idx):
        self.x = x
        self.y = y
        self.shape_idx = shape_idx
        self.shape = SHAPES[shape_idx]
        self.color = COLORS[shape_idx]

    # Obrót macierzy klocka o 90 stopni
    def rotate(self):
        self.shape = [list(row) for row in zip(*self.shape[::-1])]

# Główne środowisko gry przystosowane dla agenta AI
class TetrisGame:
    def __init__(self):
        self.display = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption('Tetris AI (Hard Drop Mode)')
        self.clock = pygame.time.Clock()
        self.reset()

    # Przywrócenie ustawień początkowych
    def reset(self):
        self.grid = [[0 for _ in range(COLS)] for _ in range(ROWS)]
        self.score = 0
        self.current_piece = self._get_new_piece()
        self.game_over = False
        return self._get_state()

    def _get_new_piece(self):
        shape_idx = random.randint(0, len(SHAPES) - 1)
        return Piece(COLS // 2 - len(SHAPES[shape_idx][0]) // 2, 0, shape_idx)

    # Weryfikacja kolizji z krawędziami lub innymi blokami
    def _valid_space(self, piece, grid):
        for y, row in enumerate(piece.shape):
            for x, cell in enumerate(row):
                if cell:
                    px = piece.x + x
                    py = piece.y + y
                    if px < 0 or px >= COLS or py >= ROWS: 
                        return False
                    if py >= 0 and grid[py][px] != 0: 
                        return False
        return True

    # Zamrożenie klocka w siatce po opadnięciu
    def _lock_piece(self):
        for y, row in enumerate(self.current_piece.shape):
            for x, cell in enumerate(row):
                if cell:
                    self.grid[self.current_piece.y + y][self.current_piece.x + x] = self.current_piece.shape_idx + 1
        
        self.current_piece = self._get_new_piece()
        if not self._valid_space(self.current_piece, self.grid):
            self.game_over = True

    # Usuwanie pełnych rzędów i przesuwanie reszty w dół
    def _clear_rows(self):
        cleared = 0
        y = ROWS - 1
        while y >= 0:
            if 0 not in self.grid[y]:
                cleared += 1
                del self.grid[y]
                self.grid.insert(0, [0 for _ in range(COLS)])
            else: 
                y -= 1
        return cleared
    
    # Zliczanie luk pod ułożonymi blokami
    def _count_holes(self):
        holes = 0
        for x in range(COLS):
            block_found = False
            for y in range(ROWS):
                if self.grid[y][x] != 0: 
                    block_found = True
                elif block_found and self.grid[y][x] == 0: 
                    holes += 1
        return holes

    def play_step(self, action=None):
        reward = 0
        reset_signal = False
        holes_before = self._count_holes()

        # Przechwytywanie zdarzeń systemowych i klawiatury
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                plt.close('all')
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r: 
                    reset_signal = True

        # Tłumaczenie decyzji modelu na ruch klocka
        if action is not None:
            action_idx = np.argmax(action)
            rotations = action_idx // COLS
            target_col = action_idx % COLS

            for _ in range(rotations):
                self.current_piece.rotate()
            
            self.current_piece.x = target_col
            self.current_piece.y = 0

            # Korekta pozycji X, aby zapobiec wyjściu poza prawą krawędź
            max_x_offset = 0
            for y_idx, row in enumerate(self.current_piece.shape):
                for x_idx, cell in enumerate(row):
                    if cell:
                        max_x_offset = max(max_x_offset, x_idx)
            
            if self.current_piece.x + max_x_offset >= COLS:
                self.current_piece.x = COLS - 1 - max_x_offset
                reward -= 0.5  

            if not self._valid_space(self.current_piece, self.grid):
                self.game_over = True
                reward -= 5 
                self._update_ui()
                return reward, self.game_over, self.score, reset_signal

            # Symulacja natychmiastowego spadku na sam dół
            while self._valid_space(self.current_piece, self.grid):
                self.current_piece.y += 1
            self.current_piece.y -= 1 
            
            locked_y = self.current_piece.y
            self._lock_piece()

            # System przyznawania nagród dla agenta AI
            reward += 1.0  
            placement_reward = (locked_y / ROWS) * 0.1 
            reward += placement_reward

            lines_cleared = self._clear_rows()
            if lines_cleared > 0:
                ai_points = [0, 10, 30, 50, 100] 
                reward += ai_points[lines_cleared]
                
                real_points = [0, 40, 100, 300, 1200]
                self.score += real_points[lines_cleared] 

            # Kary za tworzenie luk
            holes_after = self._count_holes()
            new_holes = holes_after - holes_before
            if new_holes > 0: 
                reward -= (new_holes * 2.0) 

        self._update_ui()
        
        if self.game_over: 
            reward -= 50

        return reward, self.game_over, self.score, reset_signal

    # Generowanie wektora cech opisującego aktualny stan planszy dla sieci neuronowej
    def _get_state(self):
        heights = [0] * COLS
        for x in range(COLS):
            for y in range(ROWS):
                if self.grid[y][x] != 0: 
                    heights[x] = ROWS - y
                    break
                    
        holes = self._count_holes() 
        bumpiness = sum(abs(heights[i] - heights[i+1]) for i in range(COLS - 1))
        
        piece_grid = [0] * 16
        if self.current_piece:
            for y, row in enumerate(self.current_piece.shape):
                for x, cell in enumerate(row):
                    if cell: 
                        piece_grid[y * 4 + x] = 1
                        
        # Normalizacja danych wejściowych do zakresu [0, 1]
        norm_heights = [h / ROWS for h in heights]
        norm_holes = holes / (ROWS * COLS)
        norm_bumpiness = bumpiness / (ROWS * COLS)

        state = norm_heights + [norm_holes, norm_bumpiness] + piece_grid
        return np.array(state, dtype=float)

    # Renderowanie okna gry
    def _update_ui(self):
        self.display.fill(BLACK)
        for y in range(ROWS):
            for x in range(COLS):
                val = self.grid[y][x]
                if val > 0:
                    color = COLORS[val - 1]
                    pygame.draw.rect(self.display, color, (x * BLOCK_SIZE, y * BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE))
                    pygame.draw.rect(self.display, WHITE, (x * BLOCK_SIZE, y * BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE), 1)

        if self.current_piece and not self.game_over:
            for y, row in enumerate(self.current_piece.shape):
                for x, cell in enumerate(row):
                    if cell:
                        px = (self.current_piece.x + x) * BLOCK_SIZE
                        py = (self.current_piece.y + y) * BLOCK_SIZE
                        pygame.draw.rect(self.display, self.current_piece.color, (px, py, BLOCK_SIZE, BLOCK_SIZE))
                        pygame.draw.rect(self.display, WHITE, (px, py, BLOCK_SIZE, BLOCK_SIZE), 1)

        pygame.draw.line(self.display, WHITE, (PLAY_WIDTH, 0), (PLAY_WIDTH, HEIGHT), 2)
        score_text = font.render(f"Wynik: {self.score}", True, WHITE)
        self.display.blit(score_text, (PLAY_WIDTH + 20, 20))
        pygame.display.flip()