import math
import random
import numpy as np

# Lớp mô phỏng môi trường UAV (Unmanned Aerial Vehicle - phương tiện bay không người lái)
# Mô tả: Mô phỏng một môi trường với UAV phục vụ các thiết bị người dùng (UE) trong việc xử lý tác vụ tính toán
# UAV di chuyển, tính toán năng lượng tiêu thụ và độ trễ khi xử lý tác vụ
class UAVEnv(object):
    # Kích thước sân (môi trường): dài và rộng đều là 100m, độ cao bay của UAV cũng là 100m
    height = ground_length = ground_width = 100  
    # Tổng kích thước nhiệm vụ tính toán: 100 Mbits (104857600 bit)
    sum_task_size = 100 * 1048576  
    # Vị trí ban đầu của UAV: tại tọa độ trung tâm [50, 50]
    loc_uav = [50, 50]
    # Số lượng kênh băng thông: 1 kênh
    bandwidth_nums = 1
    # Băng thông: 1MHz (10^6 Hz)
    B = bandwidth_nums * 10 ** 6  
    # Công suất nhiễu cho kênh LOS (Line of Sight): -100dBm = 10^-13 W
    p_noisy_los = 10 ** (-13)  
    # Công suất nhiễu cho kênh NLOS (Non-Line of Sight): -80dBm = 10^-11 W
    p_noisy_nlos = 10 ** (-11)  
    # Tốc độ bay của UAV: 50m/s
    flight_speed = 50.  
    # Tần số tính toán của UE: 0.2GHz (2x10^8 Hz)
    f_ue = 2e8  
    # Tần số tính toán của UAV: 1.2GHz (1.2x10^9 Hz)
    f_uav = 1.2e9  
    # Hệ số ảnh hưởng của cấu trúc chip đến hiệu suất CPU
    r = 10 ** (-27)  
    # Số vòng CPU cần thiết để xử lý 1 bit: 1000 vòng
    s = 1000  
    # Công suất truyền uplink từ UE đến UAV: 0.1W
    p_uplink = 0.1  
    # Độ tăng ích kênh tham chiếu tại khoảng cách 1m: -50dB = 10^-5
    alpha0 = 1e-5  
    # Tổng thời gian chu kỳ mô phỏng: 320 giây
    T = 320  
    # Thời gian bay trong mỗi bước: 1 giây
    t_fly = 1
    # Thời gian tính toán (hovering): 7 giây
    t_com = 7
    # Tổng thời gian của một bước (bay + tính toán): 1 + 7 = 8 giây
    delta_t = t_fly + t_com  
    # Tốc độ di chuyển của UE: 1m/s
    v_ue = 1    
    # Số lượng bước thời gian trong một chu kỳ: 320 / 8 = 40 bước
    slot_num = int(T / delta_t)  
    # Khối lượng của UAV: 9.65kg
    m_uav = 9.65  
    # Dung lượng pin của UAV: 500kJ (500000 Joules)
    e_battery_uav = 500000  

    #################### Thiết bị người dùng (UEs) ####################
    # Số lượng UE: 4 thiết bị
    M = 10  
    # Danh sách cờ chặn (block_flag_list): 0 (LOS) hoặc 1 (NLOS) cho mỗi UE, được sinh ngẫu nhiên
    block_flag_list = np.random.randint(0, 2, M)  
    # Danh sách vị trí của các UE: mỗi UE có tọa độ [x, y] ngẫu nhiên trong khoảng [0, 100]
    loc_ue_list = np.random.randint(0, 101, size=[M, 2])  
    # Danh sách kích thước tác vụ của mỗi UE: ngẫu nhiên từ 2 đến 2.5 Mbits
    task_list = np.random.randint(2097153, 2621440, M)  

    # Giới hạn hành động: sử dụng hàm tanh, giá trị hành động nằm trong [-1, 1]
    action_bound = [-1, 1]  
    # Số chiều của hành động: 4 chiều
    # - Chiều 1: ID của UE được phục vụ
    # - Chiều 2, 3: Góc bay (theta) và khoảng cách bay (distance)
    # - Chiều 4: Tỷ lệ phân tải (offloading ratio)
    action_dim = 4  
    # Số chiều của trạng thái: 4 + 4*M
    # - 4: Dung lượng pin còn lại của UAV, vị trí UAV [x, y], tổng kích thước tác vụ còn lại
    # - 4*M: Vị trí [x, y], kích thước tác vụ, và cờ chặn của mỗi UE
    state_dim = 4 + M * 4  

    # Khởi tạo môi trường
    def __init__(self):
        # Khởi tạo trạng thái ban đầu:
        # - Dung lượng pin của UAV
        # - Vị trí UAV [x, y]
        # - Tổng kích thước tác vụ còn lại
        # - Vị trí tất cả UE (dạng phẳng)
        # - Kích thước tác vụ của tất cả UE
        # - Cờ chặn của tất cả UE
        self.start_state = np.append(self.e_battery_uav, self.loc_uav)
        self.start_state = np.append(self.start_state, self.sum_task_size)
        self.start_state = np.append(self.start_state, np.ravel(self.loc_ue_list))
        self.start_state = np.append(self.start_state, self.task_list)
        self.start_state = np.append(self.start_state, self.block_flag_list)
        self.state = self.start_state

    # Đặt lại toàn bộ môi trường về trạng thái ban đầu
    def reset_env(self):
        # Đặt lại tổng kích thước nhiệm vụ: 100 Mbits
        self.sum_task_size = 100 * 1048576  
        # Đặt lại dung lượng pin của UAV: 500kJ
        self.e_battery_uav = 500000  
        # Đặt lại vị trí UAV về [50, 50]
        self.loc_uav = [50, 50]
        # Sinh ngẫu nhiên vị trí mới cho các UE trong khoảng [0, 100]
        self.loc_ue_list = np.random.randint(0, 101, size=[self.M, 2])  
        # Đặt lại thông tin bước (task_list và block_flag_list)
        self.reset_step()

    # Đặt lại thông tin bước: sinh ngẫu nhiên kích thước tác vụ và cờ chặn cho UE
    def reset_step(self):
        # Sinh ngẫu nhiên kích thước tác vụ cho mỗi UE: từ 2.5 đến 3 Mbits
        self.task_list = np.random.randint(2621440, 3145729, self.M)  
        # Sinh ngẫu nhiên cờ chặn cho mỗi UE: 0 (LOS) hoặc 1 (NLOS)
        self.block_flag_list = np.random.randint(0, 2, self.M)  

    # Đặt lại trạng thái môi trường và trả về trạng thái quan sát
    def reset(self):
        # Gọi hàm reset môi trường
        self.reset_env()
        # Tạo trạng thái mới bao gồm:
        # - Dung lượng pin UAV
        # - Vị trí UAV
        # - Tổng kích thước nhiệm vụ còn lại
        # - Vị trí tất cả UE
        # - Kích thước tác vụ của tất cả UE
        # - Cờ chặn của tất cả UE
        self.state = np.append(self.e_battery_uav, self.loc_uav)
        self.state = np.append(self.state, self.sum_task_size)
        self.state = np.append(self.state, np.ravel(self.loc_ue_list))
        self.state = np.append(self.state, self.task_list)
        self.state = np.append(self.state, self.block_flag_list)
        return self._get_obs()

    # Lấy trạng thái hiện tại của môi trường
    def _get_obs(self):
        # Cập nhật trạng thái bao gồm:
        # - Dung lượng pin UAV
        # - Vị trí UAV
        # - Tổng kích thước nhiệm vụ còn lại
        # - Vị trí tất cả UE
        # - Kích thước tác vụ của tất cả UE
        # - Cờ chặn của tất cả UE
        self.state = np.append(self.e_battery_uav, self.loc_uav)
        self.state = np.append(self.state, self.sum_task_size)
        self.state = np.append(self.state, np.ravel(self.loc_ue_list))
        self.state = np.append(self.state, self.task_list)
        self.state = np.append(self.state, self.block_flag_list)
        return self.state

    # Thực hiện một bước trong môi trường
    # Tham số action: Hành động bao gồm [UE_id, theta, distance, offloading_ratio]
    def step(self, action):  
        # Khởi tạo các biến trạng thái
        step_redo = False  # Cờ để kiểm tra xem bước có cần thực hiện lại không
        is_terminal = False  # Cờ kiểm tra xem môi trường đã kết thúc chưa
        offloading_ratio_change = False  # Cờ kiểm tra xem tỷ lệ phân tải có thay đổi không
        reset_dist = False  # Cờ kiểm tra xem khoảng cách bay có cần đặt lại không

        # Chuẩn hóa hành động từ [-1, 1] sang [0, 1] để tránh giá trị biên khi dùng hàm tanh
        action = (action + 1) / 2  

        ################# Xác định UE được phục vụ ######################
        # Lựa chọn UE dựa trên action[0]
        # Nếu action[0] = 1, chọn UE cuối cùng; ngược lại, ánh xạ tuyến tính sang [0, M-1]
        if action[0] == 1:
            ue_id = self.M - 1
        else:
            ue_id = int(self.M * action[0])

        # Góc bay (theta): từ 0 đến 2π
        theta = action[1] * np.pi * 2  
        # Tỷ lệ phân tải: từ 0 đến 1
        offloading_ratio = action[3]  
        # Kích thước tác vụ của UE được chọn
        task_size = self.task_list[ue_id]
        # Cờ chặn của UE được chọn (LOS hoặc NLOS)
        block_flag = self.block_flag_list[ue_id]

        # Tính khoảng cách bay: dựa trên tốc độ bay (50m/s) và thời gian bay (1s)
        dis_fly = action[2] * self.flight_speed * self.t_fly  
        # Tính năng lượng tiêu thụ khi bay: E = 0.5 * m * v^2 * t
        e_fly = (dis_fly / self.t_fly) ** 2 * self.m_uav * self.t_fly * 0.5  

        # Tính vị trí mới của UAV sau khi bay
        dx_uav = dis_fly * math.cos(theta)  # Chênh lệch tọa độ x
        dy_uav = dis_fly * math.sin(theta)  # Chênh lệch tọa độ y
        loc_uav_after_fly_x = self.loc_uav[0] + dx_uav  # Tọa độ x mới
        loc_uav_after_fly_y = self.loc_uav[1] + dy_uav  # Tọa độ y mới

        # Tính thời gian xử lý trên UAV: (tỷ lệ phân tải * kích thước tác vụ) / (tần số UAV / số vòng CPU)
        t_server = offloading_ratio * task_size / (self.f_uav / self.s)  
        # Tính năng lượng tiêu thụ trên UAV: E = r * f_uav^3 * t_server
        e_server = self.r * self.f_uav ** 3 * t_server  

        # Kiểm tra các điều kiện kết thúc hoặc xử lý đặc biệt
        if self.sum_task_size == 0:  # Nếu tất cả nhiệm vụ đã hoàn thành
            is_terminal = True
            reward = 0
        elif self.sum_task_size - self.task_list[ue_id] < 0:  # Nếu nhiệm vụ còn lại không đủ để xử lý
            self.task_list = np.ones(self.M) * self.sum_task_size  # Đặt lại kích thước tác vụ
            reward = 0
            step_redo = True
        elif loc_uav_after_fly_x < 0 or loc_uav_after_fly_x > self.ground_width or loc_uav_after_fly_y < 0 or loc_uav_after_fly_y > self.ground_length:  # Nếu UAV bay ra ngoài ranh giới
            reset_dist = True  # Đặt lại khoảng cách bay
            # Tính độ trễ tại vị trí hiện tại của UAV
            delay = self.com_delay(self.loc_ue_list[ue_id], self.loc_uav, offloading_ratio, task_size, block_flag)  
            reward = -delay  # Phần thưởng âm dựa trên độ trễ
            # Cập nhật trạng thái: chỉ trừ năng lượng tính toán
            self.e_battery_uav = self.e_battery_uav - e_server  
            self.reset2(delay, self.loc_uav[0], self.loc_uav[1], offloading_ratio, task_size, ue_id)
        elif self.e_battery_uav < e_fly or self.e_battery_uav - e_fly < e_server:  # Nếu pin không đủ để bay hoặc tính toán
            # Tính độ trễ với tỷ lệ phân tải bằng 0 (tính toán cục bộ)
            delay = self.com_delay(self.loc_ue_list[ue_id], np.array([loc_uav_after_fly_x, loc_uav_after_fly_y]), 0, task_size, block_flag)  
            reward = -delay
            self.reset2(delay, loc_uav_after_fly_x, loc_uav_after_fly_y, 0, task_size, ue_id)
            offloading_ratio_change = True
        else:  # Trường hợp bình thường: pin đủ, nhiệm vụ hợp lệ
            # Tính độ trễ tại vị trí mới của UAV
            delay = self.com_delay(self.loc_ue_list[ue_id], np.array([loc_uav_after_fly_x, loc_uav_after_fly_y]), offloading_ratio, task_size, block_flag)  
            reward = -delay
            # Cập nhật trạng thái
            self.e_battery_uav = self.e_battery_uav - e_fly - e_server  # Trừ năng lượng bay và tính toán
            self.loc_uav[0] = loc_uav_after_fly_x  # Cập nhật tọa độ x
            self.loc_uav[1] = loc_uav_after_fly_y  # Cập nhật tọa độ y
            self.reset2(delay, loc_uav_after_fly_x, loc_uav_after_fly_y, offloading_ratio, task_size, ue_id)

        return self._get_obs(), reward, is_terminal, step_redo, offloading_ratio_change, reset_dist

    # Cập nhật trạng thái sau mỗi bước
    # Tham số:
    # - delay: Độ trễ tính toán
    # - x, y: Tọa độ của UAV
    # - offloading_ratio: Tỷ lệ phân tải
    # - task_size: Kích thước tác vụ
    # - ue_id: ID của UE được phục vụ
    def reset2(self, delay, x, y, offloading_ratio, task_size, ue_id):
        # Cập nhật tổng kích thước nhiệm vụ còn lại
        self.sum_task_size -= self.task_list[ue_id]  
        # Di chuyển ngẫu nhiên các UE
        for i in range(self.M):
            tmp = np.random.rand(2)  # Sinh số ngẫu nhiên cho góc và khoảng cách
            theta_ue = tmp[0] * np.pi * 2  # Góc di chuyển ngẫu nhiên của UE
            dis_ue = tmp[1] * self.delta_t * self.v_ue  # Khoảng cách di chuyển của UE
            self.loc_ue_list[i][0] = self.loc_ue_list[i][0] + math.cos(theta_ue) * dis_ue  # Cập nhật tọa độ x
            self.loc_ue_list[i][1] = self.loc_ue_list[i][1] + math.sin(theta_ue) * dis_ue  # Cập nhật tọa độ y
            self.loc_ue_list[i] = np.clip(self.loc_ue_list[i], 0, self.ground_width)  # Giới hạn vị trí trong [0, 100]
        self.reset_step()  # Đặt lại kích thước tác vụ và cờ chặn cho UE
        # Ghi thông tin vào file output.txt
        file_name = 'output.txt'
        with open(file_name, 'a') as file_obj:
            file_obj.write("\nUE-" + '{:d}'.format(ue_id) + ", task size: " + '{:d}'.format(int(task_size)) + ", offloading ratio:" + '{:.2f}'.format(offloading_ratio))
            file_obj.write("\ndelay:" + '{:.2f}'.format(delay))
            file_obj.write("\nUAV hover loc:" + "[" + '{:.2f}'.format(x) + ', ' + '{:.2f}'.format(y) + ']')

    # Tính độ trễ tổng cộng khi xử lý một tác vụ
    # Tham số:
    # - loc_ue: Tọa độ của UE [x_ue, y_ue]
    # - loc_uav: Tọa độ của UAV [x_uav, y_uav]
    # - offloading_ratio: Tỷ lệ phân tải
    # - task_size: Kích thước tác vụ (bit)
    # - block_flag: Cờ chặn (0: LOS, 1: NLOS)
    def com_delay(self, loc_ue, loc_uav, offloading_ratio, task_size, block_flag):
        # Tính khoảng cách Euclidean 3D giữa UAV và UE
        dx = loc_uav[0] - loc_ue[0]  # Chênh lệch tọa độ x
        dy = loc_uav[1] - loc_ue[1]  # Chênh lệch tọa độ y
        dh = self.height  # Độ cao cố định của UAV (100m)
        dist_uav_ue = np.sqrt(dx * dx + dy * dy + dh * dh)  # Khoảng cách 3D
        # Chọn công suất nhiễu dựa trên cờ chặn
        p_noise = self.p_noisy_los if block_flag == 0 else self.p_noisy_nlos
        # Tính độ tăng ích kênh: g = alpha0 / d^2
        g_uav_ue = abs(self.alpha0 / dist_uav_ue ** 2)  
        # Tính tốc độ truyền uplink: R = B * log2(1 + SNR)
        trans_rate = self.B * math.log2(1 + self.p_uplink * g_uav_ue / p_noise)  
        # Tính thời gian truyền uplink: t_tr = (tỷ lệ phân tải * kích thước tác vụ) / tốc độ truyền
        t_tr = offloading_ratio * task_size / trans_rate  
        # Tính thời gian xử lý trên UAV: t_edge = (tỷ lệ phân tải * kích thước tác vụ) / (tần số UAV / số vòng CPU)
        t_edge_com = offloading_ratio * task_size / (self.f_uav / self.s)  
        # Tính thời gian xử lý cục bộ trên UE: t_local = (1 - tỷ lệ phân tải) * kích thước tác vụ / (tần số UE / số vòng CPU)
        t_local_com = (1 - offloading_ratio) * task_size / (self.f_ue / self.s)  
        # Kiểm tra lỗi: nếu bất kỳ thời gian nào âm thì báo lỗi
        if t_tr < 0 or t_edge_com < 0 or t_local_com < 0:
            raise Exception(print("+++++++++++++++++!! error !!+++++++++++++++++++++++"))
        # Trả về độ trễ lớn nhất giữa (truyền + xử lý trên UAV) và xử lý cục bộ
        return max([t_tr + t_edge_com, t_local_com])  