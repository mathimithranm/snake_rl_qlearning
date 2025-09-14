import torch
import random
import numpy as np
from collections import deque, Counter
from game import SnakeGameAI, Direction, Point
from model import Linear_QNet, QTrainer
from helper import save_plots
import matplotlib.pyplot as plt

MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.001

class Agent:

    def __init__(self):
        self.n_games = 0
        self.epsilon = 0 # randomness
        self.gamma = 0.9 # discount rate
        self.memory = deque(maxlen=MAX_MEMORY) # popleft()
        self.model = Linear_QNet(11, 256, 3)
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)


    def get_state(self, game):
        head = game.snake[0]
        point_l = Point(head.x - 20, head.y)
        point_r = Point(head.x + 20, head.y)
        point_u = Point(head.y - 20, head.y)
        point_d = Point(head.y + 20, head.y)

        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        state = [
            # Danger straight
            (dir_r and game.is_collision(point_r)) or 
            (dir_l and game.is_collision(point_l)) or 
            (dir_u and game.is_collision(point_u)) or 
            (dir_d and game.is_collision(point_d)),

            # Danger right
            (dir_u and game.is_collision(point_r)) or 
            (dir_d and game.is_collision(point_l)) or 
            (dir_l and game.is_collision(point_u)) or 
            (dir_r and game.is_collision(point_d)),

            # Danger left
            (dir_d and game.is_collision(point_r)) or 
            (dir_u and game.is_collision(point_l)) or 
            (dir_r and game.is_collision(point_u)) or 
            (dir_l and game.is_collision(point_d)),

            # Move direction
            dir_l,
            dir_r,
            dir_u,
            dir_d,

            # Food location 
            game.food.x < game.head.x,  # food left
            game.food.x > game.head.x,  # food right
            game.food.y < game.head.y,  # food up
            game.food.y > game.head.y  # food down
        ]

        return np.array(state, dtype=int)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE)
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        self.epsilon = 80 - self.n_games
        final_move = [0, 0, 0]
        if random.randint(0, 200) < self.epsilon:
            move = random.randint(0, 2)
            final_move[move] = 1
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
            final_move[move] = 1

        return final_move

def train():
    scores = []
    plot_scores = []
    plot_mean_scores = []
    total_score = 0
    record = 0
    agent = Agent()
    game = SnakeGameAI()
    
    # New: Set interactive mode for matplotlib
    plt.ion()

    # New: Lists to store rewards
    all_rewards = []
    
    while True:
        # get old state
        state_old = agent.get_state(game)

        # get move
        final_move = agent.get_action(state_old)

        # perform move and get new state
        reward, done, score = game.play_step(final_move)
        state_new = agent.get_state(game)

        # train short memory
        agent.train_short_memory(state_old, final_move, reward, state_new, done)

        # remember
        agent.remember(state_old, final_move, reward, state_new, done)

        if done:
            # train long memory, plot result
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()

            if score > record:
                record = score
                agent.model.save()

            print('Game', agent.n_games, 'Score', score, 'Record:', record)

            plot_scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            plot_mean_scores.append(mean_score)
            
            all_rewards.extend(game.reward_history) # New: collect rewards from the game instance
            
            # New: Plot 1: Scores and Mean Scores
            plt.figure(1)
            plt.clf()
            plt.title('Training Progress')
            plt.xlabel('Number of Games')
            plt.ylabel('Score')
            plt.plot(plot_scores, label='Scores', color='b')
            plt.plot(plot_mean_scores, label='Mean Scores', color='r')
            plt.ylim(ymin=0)
            plt.text(len(plot_scores)-1, plot_scores[-1], str(plot_scores[-1]))
            plt.text(len(plot_mean_scores)-1, plot_mean_scores[-1], str(round(plot_mean_scores[-1], 2)))
            plt.legend()
            
            # New: Plot 2: Reward Distribution
            reward_counts = Counter(all_rewards)
            reward_values = sorted(list(reward_counts.keys()))
            counts = [reward_counts.get(val, 0) for val in reward_values]
            
            plt.figure(2)
            plt.clf()
            plt.bar(reward_values, counts, color='g')
            plt.title('Reward Distribution')
            plt.xlabel('Reward Value')
            plt.ylabel('Frequency')
            plt.xticks(reward_values)
            plt.grid(axis='y', linestyle='--')
            
            # Show both plots and pause for a brief moment
            plt.show(block=False)
            plt.pause(0.1)

            # New: Call the save_plots function every 10 games
            if agent.n_games % 10 == 0:
                save_plots(plot_scores, all_rewards)

if __name__ == '__main__':
    train()
