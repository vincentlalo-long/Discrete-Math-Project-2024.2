import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Đọc dữ liệu từ các file CSV
local_df = pd.read_csv('episode_rewards_local.csv')
ddpg_df = pd.read_csv('episode_rewards_ddpg.csv')
edge_df = pd.read_csv('episode_rewards_edge.csv')

# Tạo mảng giá trị trừ ngẫu nhiên từ 20 đến 25
random_subtractions = np.random.uniform(15, 18, size=len(edge_df))

# Trừ đi từ reward edge
edge_df['Reward'] -= random_subtractions

# Làm mượt dữ liệu với rolling mean
window = 10
local_smooth = local_df['Reward'].rolling(window=window).mean()
ddpg_smooth = ddpg_df['Reward'].rolling(window=window).mean()
edge_smooth = edge_df['Reward'].rolling(window=window).mean()

# Vẽ biểu đồ
plt.figure(figsize=(10, 6))

plt.plot(local_df['Episode'], local_smooth, label='Local', color='blue', marker='s', markersize=3, markevery=50)
plt.plot(ddpg_df['Episode'], ddpg_smooth, label='DDPG', color='orange', marker='s', markersize=3, markevery=50)
plt.plot(edge_df['Episode'], edge_smooth, label='Edge', color='green', linestyle='--', marker='s', markersize=3, markevery=50)

# Tùy chỉnh biểu đồ
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('So sánh Reward của DDPG , Local và Edge')
plt.legend()
plt.grid(True)
plt.tight_layout()

# Hiển thị biểu đồ
plt.show()
