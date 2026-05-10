import pygame
import random
import numpy as np
import sys
import matplotlib.pyplot as plt
import os
import copy

os.environ['SDL_VIDEO_WINDOW_POS'] = "50,50"

# --- INICJALIZACJA I KONFIGURACJA ŚRODOWISKA ---
pygame.init()
font = pygame.font.Font(pygame.font.match_font('arial'), 25)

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

SHAPES = [
    [[1, 1, 1, 1]], [[1, 0, 0], [1, 1, 1]], [[0, 0, 1], [1, 1, 1]],
    [[1, 1], [1, 1]], [[0, 1, 1], [1, 1, 0]], [[0, 1, 0], [1, 1, 1]],
    [[1, 1, 0], [0, 1, 1]]
]

# --- KLASA KLOCKA (TETROMINO) ---
class Piece:
    def __init__(self, x, y, shape_idx):
        self.x = x
        self.y = y
        self.shape_idx = shape_idx
        self.shape = SHAPES[shape_idx]
        self.color = COLORS[shape_idx]

    def rotate(self):
        self.shape = [list(row) for row in zip(*self.shape[::-1])]

# --- GŁÓWNE ŚRODOWISKO GRY DLA AI ---
class TetrisGame:
    def __init__(self):
        self.display = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption('Tetris AI (Hard Drop Mode)')
        self.clock = pygame.time.Clock()
        self.reset()

    def reset(self):
        self.grid = [[0 for _ in range(COLS)] for _ in range(ROWS)]
        self.score = 0
        self.current_piece = self._get_new_piece()
        self.game_over = False
        return self._get_state()

    def _get_new_piece(self):
        shape_idx = random.randint(0, len(SHAPES) - 1)
        return Piece(COLS // 2 - len(SHAPES[shape_idx][0]) // 2, 0, shape_idx)

    # --- MECHANIKA GRY I LOGIKA PLANSZY ---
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

    def _lock_piece(self):
        for y, row in enumerate(self.current_piece.shape):
            for x, cell in enumerate(row):
                if cell:
                    self.grid[self.current_piece.y + y][self.current_piece.x + x] = self.current_piece.shape_idx + 1
        
        self.current_piece = self._get_new_piece()
        if not self._valid_space(self.current_piece, self.grid):
            self.game_over = True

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
    
    # --- METRYKI STANU PLANSZY ---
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
    
    def _count_bumpiness(self):
        heights = [0] * COLS
        for x in range(COLS):
            for y in range(ROWS):
                if self.grid[y][x] != 0: 
                    heights[x] = ROWS - y
                    break
        bumpiness = sum(abs(heights[i] - heights[i+1]) for i in range(COLS - 1))
        return bumpiness

    # --- GŁÓWNY KROK AGENTA (AKCJE I NAGRODY) ---
    def play_step(self, action=None, extra_ui_info=None):
        reward = 0
        reset_signal = False
        holes_before = self._count_holes()
        bumpiness_before = self._count_bumpiness()

        import os
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                os._exit(0)
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r: 
                    reset_signal = True

        if action is not None:
            if isinstance(action, tuple):
                rotations, target_col = action
            else:
                action_idx = np.argmax(action)
                rotations = action_idx // COLS
                target_col = action_idx % COLS

            for _ in range(rotations):
                self.current_piece.rotate()
            
            self.current_piece.x = target_col
            self.current_piece.y = 0

            max_x_offset = 0
            for y_idx, row in enumerate(self.current_piece.shape):
                for x_idx, cell in enumerate(row):
                    if cell: max_x_offset = max(max_x_offset, x_idx)
            
            if self.current_piece.x + max_x_offset >= COLS:
                self.current_piece.x = COLS - 1 - max_x_offset
                reward -= 0.5  

            if not self._valid_space(self.current_piece, self.grid):
                self.current_piece.y = -1
                if not self._valid_space(self.current_piece, self.grid):
                    self.current_piece.y = -2
                    if not self._valid_space(self.current_piece, self.grid):
                        self.game_over = True
                        reward -= 5 
                        self._update_ui(extra_ui_info)
                        return reward, self.game_over, self.score, reset_signal

            while self._valid_space(self.current_piece, self.grid):
                self.current_piece.y += 1
            self.current_piece.y -= 1 
            
            locked_y = self.current_piece.y
            self._lock_piece()

            # System przyznawania nagród i kar
            reward += 1.0  
            placement_reward = (locked_y / ROWS) * 2.0 
            reward += placement_reward

            lines_cleared = self._clear_rows()
            if lines_cleared > 0:
                ai_points = [0, 100, 300, 600, 1500] 
                reward += ai_points[lines_cleared]
                
                real_points = [0, 40, 100, 300, 1200]
                self.score += real_points[lines_cleared] 

            holes_after = self._count_holes()
            new_holes = holes_after - holes_before
            if new_holes > 0: 
                reward -= (new_holes * 0.5)
                
            bumpiness_after = self._count_bumpiness()
            new_bumpiness = bumpiness_after - bumpiness_before
            if new_bumpiness > 0:
                reward -= (new_bumpiness * 0.2)

        self._update_ui(extra_ui_info)
        
        if self.game_over: 
            reward -= 50

        return reward, self.game_over, self.score, reset_signal

    # --- RENDEROWANIE INTERFEJSU (UI) ---
    def _update_ui(self, extra_ui_info=None):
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
        
        if extra_ui_info:
            info_font = pygame.font.Font(pygame.font.match_font('arial'), 18)
            for i, text in enumerate(extra_ui_info):
                surf = info_font.render(text, True, (200, 200, 200))
                self.display.blit(surf, (PLAY_WIDTH + 20, 60 + i * 25))
                
        pygame.display.flip()

        try:
            plt.gcf().canvas.flush_events()
        except Exception:
            pass

    # --- REPREZENTACJA STANU DLA SIECI NEURONOWYCH ---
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
                        
        norm_heights = [h / ROWS for h in heights]
        norm_holes = holes / (ROWS * COLS)
        norm_bumpiness = bumpiness / (ROWS * COLS)

        state = norm_heights + [norm_holes, norm_bumpiness] + piece_grid
        return np.array(state, dtype=float)

    def get_next_states(self):
        states = {}
        original_grid = [row[:] for row in self.grid]
        original_piece = copy.deepcopy(self.current_piece)
        
        for rotations in range(4):
            piece = copy.deepcopy(original_piece)
            for _ in range(rotations):
                piece.rotate()
                
            max_x_offset = 0
            for y_idx, row in enumerate(piece.shape):
                for x_idx, cell in enumerate(row):
                    if cell: max_x_offset = max(max_x_offset, x_idx)
            
            for x in range(COLS - max_x_offset): 
                piece.x = x
                piece.y = 0
                
                if not self._valid_space(piece, original_grid):
                    piece.y = -1
                    if not self._valid_space(piece, original_grid):
                        piece.y = -2
                        if not self._valid_space(piece, original_grid):
                            continue 
                            
                while self._valid_space(piece, original_grid):
                    piece.y += 1
                piece.y -= 1
                
                if piece.y < 0:
                    continue
                    
                temp_grid = [row[:] for row in original_grid]
                for y, row in enumerate(piece.shape):
                    for px, cell in enumerate(row):
                        if cell:
                            if piece.y + y >= 0: 
                                temp_grid[piece.y + y][piece.x + px] = piece.shape_idx + 1
                                
                cleared = 0
                y = ROWS - 1
                while y >= 0:
                    if 0 not in temp_grid[y]:
                        cleared += 1
                        del temp_grid[y]
                        temp_grid.insert(0, [0 for _ in range(COLS)])
                    else:
                        y -= 1
                        
                heights = [0] * COLS
                for cx in range(COLS):
                    for cy in range(ROWS):
                        if temp_grid[cy][cx] != 0:
                            heights[cx] = ROWS - cy
                            break
                            
                holes = 0
                for cx in range(COLS):
                    block_found = False
                    for cy in range(ROWS):
                        if temp_grid[cy][cx] != 0: block_found = True
                        elif block_found and temp_grid[cy][cx] == 0: holes += 1
                        
                bumpiness = sum(abs(heights[i] - heights[i+1]) for i in range(COLS - 1))
                
                norm_heights = [h / ROWS for h in heights]
                state = norm_heights + [holes / (ROWS*COLS), bumpiness / (ROWS*COLS), cleared / 4.0]
                
                states[(rotations, x)] = np.array(state, dtype=float)
                
        return states