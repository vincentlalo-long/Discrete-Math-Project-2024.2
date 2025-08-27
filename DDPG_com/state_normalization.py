import numpy as np
from UAV_env import UAVEnv

# Lớp chuẩn hóa trạng thái (State Normalization)
# Mô tả: Chuẩn hóa trạng thái của môi trường UAV để đưa các giá trị về khoảng [0, 1]
# Điều này giúp thuật toán học tăng cường (reinforcement learning) xử lý dữ liệu dễ dàng hơn
class StateNormalization(object):
    # Khởi tạo lớp chuẩn hóa
    def __init__(self):
        # Khởi tạo môi trường UAVEnv để lấy các tham số cần thiết
        env = UAVEnv()
        # Lấy số lượng thiết bị người dùng (UE) từ môi trường
        M = env.M  # Số lượng UE, mặc định là 4

        # Định nghĩa vector trạng thái tối đa (high_state)
        # Bao gồm các giá trị tối đa của các thành phần trạng thái:
        # - Dung lượng pin UAV: 500000 J (500kJ)
        # - Vị trí UAV (x, y): 100m (ground_length, ground_width)
        # - Tổng kích thước nhiệm vụ còn lại: 100 Mbits (100 * 1048576 bit)
        self.high_state = np.array(
            [5e5, env.ground_length, env.ground_width, 100 * 1048576])
        
        # Thêm giá trị tối đa cho vị trí của tất cả UE
        # Mỗi UE có tọa độ [x, y], nên có M * 2 giá trị, mỗi giá trị tối đa là ground_length (100m)
        self.high_state = np.append(self.high_state, np.ones(M * 2) * env.ground_length)
        
        # Thêm giá trị tối đa cho kích thước tác vụ của tất cả UE
        # Mỗi UE có kích thước tác vụ tối đa là 2.5 Mbits (2621440 bit)
        self.high_state = np.append(self.high_state, np.ones(M) * 2621440)
        
        # Thêm giá trị tối đa cho cờ chặn (block_flag) của tất cả UE
        # Cờ chặn tối đa là 1 (NLOS), có M giá trị
        self.high_state = np.append(self.high_state, np.ones(M))

        # Định nghĩa vector trạng thái tối thiểu (low_state)
        # Tất cả các thành phần trạng thái (4 + 4*M) được đặt về 0
        # Bao gồm: pin UAV, vị trí UAV, tổng nhiệm vụ, vị trí UE, kích thước tác vụ UE, cờ chặn UE
        self.low_state = np.zeros(4 * M + 4)  

    # Hàm chuẩn hóa trạng thái
    # Tham số:
    # - state: Vector trạng thái hiện tại của môi trường
    # Kết quả: Trả về vector trạng thái đã được chuẩn hóa về khoảng [0, 1]
    def state_normal(self, state):
        # Chuẩn hóa trạng thái bằng cách chia cho hiệu của giá trị tối đa và tối thiểu
        # Công thức: state_normalized = state / (high_state - low_state)
        return state / (self.high_state - self.low_state)