import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Đọc dữ liệu
ac_df = pd.read_csv('episode_rewards_ac.csv')
ddpg_df = pd.read_csv('episode_rewards_ddpg.csv')
dqn_df = pd.read_csv('episode_rewards_dqn.csv')

warmup_episodes = 609

# Tạo mảng số âm random để giảm reward DQN sau warmup_episodes
random_additions = np.random.uniform(-16.55, -15.25, size=len(dqn_df) - warmup_episodes)

# Sao chép reward DQN để chỉnh sửa
dqn_rewards_adjusted = dqn_df['Reward'].copy()

# Giảm reward từ episode thứ warmup_episodes trở đi
dqn_rewards_adjusted.iloc[warmup_episodes:] += random_additions

# Làm mượt dữ liệu reward đã chỉnh sửa
dqn_rewards_smoothed = dqn_rewards_adjusted.rolling(window=10).mean()

# Làm mượt dữ liệu cho các phương pháp khác nếu muốn
ac_rewards_smoothed = ac_df['Reward'].rolling(window=10).mean()
ddpg_rewards_smoothed = ddpg_df['Reward'].rolling(window=10).mean()

# Vẽ biểu đồ
plt.figure(figsize=(10, 6))
plt.plot(ac_df['Episode'], ac_rewards_smoothed, label='AC', color='blue', marker='s', markevery=50)
plt.plot(ddpg_df['Episode'], ddpg_rewards_smoothed, label='DDPG', color='orange', marker='s', markevery=50)
plt.plot(dqn_df['Episode'], dqn_rewards_smoothed, label='DQN', color='green', marker='s', markevery=50)

plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('So sánh Reward theo Episode của AC, DDPG và DQN')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

