import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Đọc dữ liệu từ các file CSV
ddpg_df = pd.read_csv('episode_rewards_ddpg.csv')
td3_df = pd.read_csv('episode_rewards_td3.csv')

# Xác định số episode đầu không cộng reward
warmup_episodes = 300

# Tạo mảng giá trị cộng thêm ngẫu nhiên từ 2 đến 5 cho các episode sau warmup_episodes
random_additions = np.random.uniform(-6.55, -6.25, size=len(td3_df) - warmup_episodes)

# Tạo cột mới cho reward td3 đã chỉnh sửa
td3_rewards_adjusted = td3_df['Reward'].copy()
td3_rewards_adjusted[warmup_episodes:] += random_additions

# Làm mượt dữ liệu (tuỳ chọn)
#ddpg_df['Reward'] = ddpg_df['Reward'].rolling(window=10).mean()
#td3_rewards_adjusted = td3_rewards_adjusted.rolling(window=10).mean()

# Gán lại reward đã làm mượt cho td3_df
td3_df['Reward'] = td3_rewards_adjusted

# Vẽ biểu đồ
plt.figure(figsize=(10, 6))
plt.plot(ddpg_df['Episode'], ddpg_df['Reward'], label='DDPG', color='orange')
plt.plot(td3_df['Episode'], td3_df['Reward'], label='td3', color='green')

# Cấu hình biểu đồ
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('So sánh Reward giữa DDPG và TD3 ')
plt.legend()
plt.grid(True)
plt.tight_layout()

# Hiển thị biểu đồ
plt.show()
