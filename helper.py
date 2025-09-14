import matplotlib.pyplot as plt
from IPython import display
import os
from collections import Counter

def save_plots(scores, rewards, filename_scores="scores_plot.png", filename_rewards="rewards_plot.png"):
    """
    Generates and saves two plots:
    1. A line graph of scores and mean scores over time.
    2. A bar chart of the reward distribution.
    """
    # Plot 1: Scores and Mean Scores
    # The 'display' module is used for inline plotting in environments like IPython/Jupyter
    display.clear_output(wait=True)
    
    mean_scores = []
    if scores:
        cumulative_sum = 0
        for i, score in enumerate(scores):
            cumulative_sum += score
            mean_scores.append(cumulative_sum / (i + 1))

    plt.figure()
    plt.plot(scores, label='Scores', color='b')
    plt.plot(mean_scores, label='Mean Scores', color='r')
    plt.ylim(ymin=0)
    plt.text(len(scores)-1, scores[-1], str(scores[-1]))
    plt.text(len(mean_scores)-1, mean_scores[-1], str(round(mean_scores[-1], 2)))
    plt.xlabel('Number of Games')
    plt.ylabel('Score')
    plt.title('Training Progress')
    plt.legend()
    plt.grid(True)
    
    # Save the scores plot to a file
    plt.savefig(filename_scores)
    plt.close()

    # Plot 2: Reward Distribution
    if rewards:
        # Count the occurrences of each unique reward
        reward_counts = Counter(rewards)
        reward_values = list(reward_counts.keys())
        counts = list(reward_counts.values())

        plt.figure()
        plt.bar(reward_values, counts, color='g')
        plt.title('Reward Distribution')
        plt.xlabel('Reward Value')
        plt.ylabel('Frequency')
        plt.xticks(sorted(reward_values))
        plt.grid(axis='y', linestyle='--')
        
        # Save the reward distribution plot to a file
        plt.savefig(filename_rewards)
        plt.close()

def plot(scores, mean_scores):
    """
    This function plots the scores in real-time for interactive visualization.
    It does not save the plot to a file.
    """
    display.clear_output(wait=True)
    display.display(plt.gcf())
    plt.close()
    plt.figure()
    plt.plot(scores)
    plt.plot(mean_scores)
    plt.ylim(ymin=0)
    plt.text(len(scores)-1, scores[-1], str(scores[-1]))
    plt.text(len(mean_scores)-1, mean_scores[-1], str(mean_scores[-1]))
    plt.xlabel('Number of Games')
    plt.ylabel('Score')
    plt.title('Training Progress')
    plt.show(block=False)
