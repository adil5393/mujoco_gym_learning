import gymnasium as gym
env = gym.make("InvertedPendulum-v5", render_mode="human")
print(env.action_space)

obs, info = env.reset(seed=42)
for i in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated :
        obs, info = env.reset()
env.close()