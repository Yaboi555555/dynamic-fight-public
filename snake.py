import random, arcade

GRID = 20
CELL_SIZE = 25
SCREEN_SIZE = GRID * CELL_SIZE
MOVE_DELAY = 0.12
SPEED_MULTIPLIER = 20
RESTART_DELAY = 0.05
MAX_SPEED = 1000
SPEED_STEP = 50
MIN_SPEED = 1


class SnakeEnv:
    # Initialisation for each episode
    def reset(self):
        self.snake = [(10, 10), (9, 10), (8, 10)] # Gets appended for each body part, thus [0] is head [n] for n is last is tail
        self.direction = (1, 0) # Based on bottom-left origin
        self.food = self.new_food()
        self.score = 0
        self.done = False
        return self.get_state()

    def new_food(self):
        available = [(x, y) for x in range(GRID) for y in range(GRID) if (x, y) not in self.snake] # Availability check
            # [WHAT_TO_STORE for ITEM in COLLECTION if CONDITION]
        return random.choice(available) if available else None

    def turn(self, action):
        dx, dy = self.direction
        if action == 1: self.direction = (-dy, dx) # 0 -> stay, 1 -> left
        elif action == 2: self.direction = (dy, -dx) # 2 -> right

    def is_danger(self, direction):
        x, y = self.snake[0]
        dx, dy = direction
        next_pos = (x + dx, y + dy) # P_next = P_head + D
        
        if not (0 <= next_pos[0] < GRID and 0 <= next_pos[1] < GRID): return True # Outside board check
        return next_pos in self.snake[:-1] # All but tail, since that one moves as well

    def get_state(self):
        dx, dy = self.direction
        left, right = (-dy, dx), (dy, -dx)
        head_x, head_y = self.snake[0]

        if self.food is None:
            food_x, food_y = head_x, head_y
        else:
            food_x, food_y = self.food

        # Food direction relative to snake head
        food_left = int(food_x < head_x)
        food_right = int(food_x > head_x)
        food_up = int(food_y > head_y)
        food_down = int(food_y < head_y)

        # Divide food distance into categories of 4 cells
        food_distance_x = min(abs(food_x - head_x) // 4, 4)
        food_distance_y = min(abs(food_y - head_y) // 4, 4)

        return (
            int(self.is_danger(self.direction)), int(self.is_danger(left)), int(self.is_danger(right)), # 0 -> clear, 1 -> danger
            int(dx == -1), int(dx == 1), int(dy == 1), int(dy == -1),
            food_left, food_right, food_up, food_down,
            food_distance_x, food_distance_y
        )
        
        """
        Danger: ahead, left, right, 
        moving: left, right, up, down, 
        food: left, right, above, below
        food distance: horizontal and vertical distance categories

        Example: (0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 2)
        """

    def step(self, action):
        if self.done: return self.get_state(), 0, True # next_state, reward, done
        self.turn(action)
        
        head_x, head_y = self.snake[0]
        dx, dy = self.direction
        new_head = (head_x + dx, head_y + dy)
        ate_food = new_head == self.food # Next position & food

        if not (0 <= new_head[0] < GRID and 0 <= new_head[1] < GRID) or new_head in self.snake[:-1]: # Wall & body collision
            self.done = True # Terminate episode
            return self.get_state(), -10, True # Punishment

        self.snake.insert(0, new_head) # Move snake
        if ate_food:
            self.score += 1
            reward = 10 # Incentivise food
            self.food = self.new_food()
            if self.food is None: self.done = True
        else:
            self.snake.pop()
            reward = -0.05 # Discourage wandering and looping when epsilon reaches 0

        return self.get_state(), reward, self.done


class Agent:
    def __init__(self):
        self.q_table = {}
        
        self.alpha = 0.15
        self.gamma = 0.9
        
        self.epsilon = 1.0 # Exploration probability
        self.epsilon_decay = 0.9975 # Balanced decay across ~7,200 states
        self.epsilon_min = 0.0 # Eliminate suicidal random turns once trained

    def choose_action(self, state):
        if state not in self.q_table:
            self.q_table[state] = [0, 0, 0] # State should exist

        if random.random() < self.epsilon: # If epsilon is larger, exploration is activated
            return random.randint(0, 2) # Random dir
        else:
            q_values = self.q_table[state]
            best_actions = [i for i, q in enumerate(q_values) if q == max(q_values)]
            return random.choice(best_actions)

    def learn(self, state, action, reward, next_state, done):
        if state not in self.q_table:
            self.q_table[state] = [0, 0, 0] # State should exist

        if next_state not in self.q_table:
            self.q_table[next_state] = [0, 0, 0] # Next_state should exist

        if done:
            target = reward # No future reward to consider, next_state does not exist
        else:
            target = reward + self.gamma * max(self.q_table[next_state]) # Bellman's: r + ymax(Q(s',a'))

        current = self.q_table[state][action] # Q(s,a), action index in table's state row
        self.q_table[state][action] = current + self.alpha * (target - current) # Bellman's Q_new = Q + alpha(T-Q)
    
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay) # Simple lower bound formula

    def train(self, env):
        state = env.reset()
        done = False

        while not done:
            action = self.choose_action(state)
            next_state, reward, done = env.step(action)
            self.learn(state, action, reward, next_state, done)
            state = next_state
        self.decay_epsilon()


class SnakeGame(arcade.Window):  # GAME
    def __init__(self):
        super().__init__(SCREEN_SIZE, SCREEN_SIZE, "Snake")
        self.env = SnakeEnv()
        self.env.reset()
        self.agent = Agent()
        self.timer = 0
        
        self.speed_multiplier = SPEED_MULTIPLIER
        self.restart_timer = 0

        self.best_score = 0
        self.episodes = 0

    def on_draw(self):
        self.clear((20, 20, 20))

        for x, y in self.env.snake:
            arcade.draw_rect_filled(
                arcade.XYWH(x * CELL_SIZE + CELL_SIZE / 2, y * CELL_SIZE + CELL_SIZE / 2, CELL_SIZE - 2, CELL_SIZE - 2),
                arcade.color.GREEN
            )

        if self.env.food:
            x, y = self.env.food
            arcade.draw_rect_filled(
                arcade.XYWH(x * CELL_SIZE + CELL_SIZE / 2, y * CELL_SIZE + CELL_SIZE / 2, CELL_SIZE - 2, CELL_SIZE - 2),
                arcade.color.RED
            )

        arcade.draw_text(f"Score: {self.env.score}", 10, SCREEN_SIZE - 25, arcade.color.WHITE, 16)
        arcade.draw_text(f"Best: {self.best_score}", 10, SCREEN_SIZE - 50, arcade.color.WHITE, 14)
        arcade.draw_text(f"Epsilon: {self.agent.epsilon:.3f}", 10, SCREEN_SIZE - 75, arcade.color.WHITE, 14)
        arcade.draw_text(f"Speed: {self.speed_multiplier:.1f}x", 10, SCREEN_SIZE - 100, arcade.color.WHITE, 14)
        arcade.draw_text(f"Episodes: {self.episodes}", 10, SCREEN_SIZE - 125, arcade.color.WHITE, 14)
        
        if self.env.done:
            arcade.draw_text("He dead asf lmfaoooooooooooooo", 65, SCREEN_SIZE / 2, arcade.color.WHITE, 18)

    def on_update(self, delta_time):
        if self.env.done:
            self.restart_timer += delta_time
            if self.restart_timer >= RESTART_DELAY:
                self.best_score = max(self.best_score, self.env.score)
                self.episodes += 1
                self.agent.decay_epsilon()

                self.env.reset()
                self.timer = 0
                self.restart_timer = 0
            return

        self.timer += delta_time * self.speed_multiplier

        # Allow multiple moves in one frame when the speed multiplier is high
        while self.timer >= MOVE_DELAY and not self.env.done:
            state = self.env.get_state()
            action = self.agent.choose_action(state)

            next_state, reward, done = self.env.step(action)
            self.agent.learn(state, action, reward, next_state, done)

            self.timer -= MOVE_DELAY

    def on_key_press(self, key, modifiers):
        if key == arcade.key.R:
            self.env.reset()
            self.timer = 0
            self.restart_timer = 0

        if key in (arcade.key.PLUS, arcade.key.NUM_ADD, arcade.key.EQUAL):
            self.speed_multiplier = min(MAX_SPEED, self.speed_multiplier + SPEED_STEP)

        elif key in (arcade.key.MINUS, arcade.key.NUM_SUBTRACT):
            self.speed_multiplier = max(MIN_SPEED, self.speed_multiplier - SPEED_STEP)


if __name__ == "__main__":
    game = SnakeGame()
    arcade.run()