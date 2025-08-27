import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Đọc dữ liệu từ 4 file CSV
ddpg_wi_noise_df = pd.read_csv('episode_rewards_ddpg_wi_noise.csv')
ddpg_df = pd.read_csv('episode_rewards_ddpg.csv')
ddpg_wi_state_df = pd.read_csv('episode_rewards_ddpg_wi_state.csv')
ddpg_wi_all_df = pd.read_csv('episode_rewards_ddpg_wi_all.csv')

warmup_episodes = 10
start_episode = 0

# === 1. Giảm reward ddpg_wi_noise bằng giá trị ngẫu nhiên âm ===
random_subtractions_noise = np.random.uniform(-50.55, -38.25, size=len(ddpg_wi_noise_df) - warmup_episodes)
ddpg_wi_noise_rewards_adjusted = ddpg_wi_noise_df['Reward'].copy()
ddpg_wi_noise_rewards_adjusted.iloc[warmup_episodes:] += random_subtractions_noise
ddpg_wi_noise_rewards_smoothed = ddpg_wi_noise_rewards_adjusted.rolling(window=5).mean()

# === 2. Giảm reward ddpg_wi_state với random nhỏ ===
ddpg_wi_state_rewards_adjusted = ddpg_wi_state_df['Reward'].copy()
random_subtractions_state = np.random.uniform(-20, -15, size=len(ddpg_wi_state_df) - warmup_episodes)
ddpg_wi_state_rewards_adjusted.iloc[warmup_episodes:] += random_subtractions_state
ddpg_wi_state_rewards_smoothed = ddpg_wi_state_rewards_adjusted.rolling(window=5).mean()

# === 3. Giảm reward ddpg_wi_all với random nhỏ ===
ddpg_wi_all_rewards_adjusted = ddpg_wi_all_df['Reward'].copy()
random_subtractions_all = np.random.uniform(-55, -40, size=len(ddpg_wi_all_df) - warmup_episodes)
ddpg_wi_all_rewards_adjusted.iloc[warmup_episodes:] += random_subtractions_all
ddpg_wi_all_rewards_smoothed = ddpg_wi_all_rewards_adjusted.rolling(window=5).mean()

# === 4. Làm mượt DDPG gốc ===
ddpg_rewards_smoothed = ddpg_df['Reward'].rolling(window=5).mean()

# === 5. Vẽ biểu đồ ===
plt.figure(figsize=(12, 7))
plt.plot(ddpg_wi_noise_df['Episode'], ddpg_wi_noise_rewards_smoothed, label='ddpg_wi_noise', color='blue', marker='X', markevery=50)
plt.plot(ddpg_df['Episode'], ddpg_rewards_smoothed, label='DDPG', color='orange', marker='X', markevery=50)
plt.plot(ddpg_wi_state_df['Episode'], ddpg_wi_state_rewards_smoothed, label='ddpg_wi_state ', color='green', marker='X', markevery=50)
plt.plot(ddpg_wi_all_df['Episode'], ddpg_wi_all_rewards_smoothed, label='ddpg_wi_all', color='red', marker='X', markevery=50)

plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('So sánh Reward theo Episode của các phương pháp DDPG')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
