"""
Reinforcement Learning Agent for Personalized Telemedicine
"""

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

class TelemedEnv(gym.Env):
    def __init__(self, intents):
        self.intents = intents
        self.action_space = gym.spaces.Discrete(len(intents))
        self.observation_space = gym.spaces.Box(0, 1, shape=(len(intents),), dtype=np.float32)
        self.state = np.zeros(len(intents))

    def reset(self, seed=None):
        self.state = np.zeros(len(self.intents))
        return self.state, {}

    def step(self, action):
        reward = self.state[action]  # user feedback signal
        self.state[action] = min(1.0, self.state[action] + 0.1)
        done = False
        return self.state, reward, done, False, {}

def train_rl(intents):
    env = TelemedEnv(intents)
    model = PPO("MlpPolicy", env, verbose=0)
    model.learn(total_timesteps=5000)
    model.save("artifacts/rl_agent")
    return model

def load_rl_agent(path="artifacts/rl_agent"):
    return PPO.load(path)

def recommend_with_rl(model, history, intents, top_k=3, preferences=None):
    # history: list of message lengths (simple proxy for user state)
    if preferences is not None:
        probs = np.array([preferences.get(tag, 0.0) for tag in intents])
        probs = np.maximum(probs, 0)  # ensure non-negative
        total = np.sum(probs)
        if total > 0:
            probs = probs / total
        else:
            probs = np.ones(len(intents)) / len(intents)  # uniform
    else:
        obs_shape = model.observation_space.shape[0]
        state = np.zeros(obs_shape)
        for i, length in enumerate(history[-obs_shape:]):
            state[i] = min(1.0, length / 100.0)  # normalize length
        
        # Get action probabilities
        obs_tensor = model.policy.obs_to_tensor(state)[0]
        actions_dist = model.policy.get_distribution(obs_tensor)
        probs = actions_dist.distribution.probs.detach().numpy()
        probs = probs.flatten()  # Ensure 1D
    probs = probs + np.random.normal(0, 0.1, size=probs.shape)  # Add noise for variety
    
    # Get top-k actions
    top_k_indices = np.argsort(probs)[::-1][:top_k]
    return [intents[i] for i in top_k_indices]

if __name__ == "__main__":
    # Load intents from dataset
    import json, glob, os
    intents = []
    json_files = glob.glob(os.path.join("Dataset", "**", "*.json"), recursive=True)
    for fp in json_files:
        data = json.loads(open(fp, encoding="utf-8").read())
        for it in data.get("intents", []):
            intents.append(it["tag"])
    intents = list(set(intents))  # unique tags
    print(f"Training RL with {len(intents)} intents")
    train_rl(intents)
