# Hướng dẫn cài đặt Algorithm 1 trong rl-mac.pdf

Nên triển khai theo thứ tự: **môi trường → mạng LSTM → replay buffer → vòng train**.

Các công thức bên dưới được viết bằng văn bản trong khối code để đọc được ngay cả khi trình xem Markdown không hỗ trợ LaTeX.

## 1. Thuật toán giải quyết việc gì?

Algorithm 1 học cách chọn UE truy cập đường lên. Thuật toán này **chưa dự đoán pin**. BS biết đầy đủ:

- `H_t`: độ lợi kênh hiện tại của mọi UE.
- `B_t`: mức pin hiện tại của mọi UE.

Luồng xử lý:

```text
State [H_t, B_t]
      ↓
   LSTM + FC
      ↓
Q-value của từng cách chọn K UE
      ↓
Chọn một action bằng epsilon-greedy
      ↓
Môi trường tính reward, cập nhật pin và kênh
      ↓
Lưu replay buffer → lấy minibatch → cập nhật mạng
```

## 2. Định nghĩa state, action và reward

### State

Theo phần III của bài:

```text
S_t = [H_t, B_t]

H_t = [H_1t, ..., H_Nt]
B_t = [B_1t, ..., B_Nt]

Số phần tử của S_t = 2 × N
```

Với `N = 30`, mỗi state có **60 phần tử**.

Nên chuẩn hóa pin bằng `B / battery_capacity`. Kênh cũng cần được scale phù hợp để tránh lệch độ lớn giữa các nhóm đầu vào.

### Action

Một action là **một tổ hợp K UE**, không phải một UE riêng lẻ.

```text
Số action = C(N, K) = N! / (K! × (N-K)!)

Với N = 30, K = 2:
Số action = 30 × 29 / 2 = 435
```

Tạo bảng ánh xạ:

```python
from itertools import combinations

actions = list(combinations(range(N), K))

# actions[0] = (0, 1)
# actions[1] = (0, 2)
# ...
```

Mạng xuất **435 Q-value**. Nếu `argmax` trả về `17`, ta chọn `actions[17]`.

**Không lấy top-2 đầu ra của mạng:** mỗi đầu ra đã đại diện cho một tổ hợp 2 UE.

### Reward

Theo công thức (7):

```text
R_t = tổng trên các UE i được chọn của:
      z_it × F × log2(1 + P × H_it / noise_power)
```

Trong đó:

| Ký hiệu | Ý nghĩa |
|---|---|
| `R_t` | Tổng tốc độ truyền nhận được tại BS trong khe t |
| `z_it` | Bằng 1 nếu UE i đủ pin truyền, ngược lại bằng 0 |
| `F` | Băng thông |
| `P` | Công suất phát, dùng đơn vị tuyến tính như watt trong SNR |
| `H_it` | Độ lợi công suất kênh của UE i tại khe t |
| `noise_power` | Công suất nhiễu, cùng đơn vị với công suất tín hiệu |
| `log2` | Logarit cơ số 2 |

Trong code, xét khả năng truyền bằng:

```python
can_transmit = battery >= tx_energy_units
```

UE được chọn nhưng thiếu pin:

- Không truyền.
- Không đóng góp reward.
- Không bị trừ năng lượng truyền.

**Không thêm penalty dự đoán pin**, vì penalty đó không thuộc Algorithm 1.

## 3. Hoàn thiện env.py trước

File `code/algorithm1/env.py` hiện có các hằng số cấu hình. Bước đầu là bổ sung môi trường với giao diện tối thiểu:

```python
class WirelessEnv:
    def reset(self):
        """Khởi tạo pin, kênh; trả về state đầu tiên."""
        ...

    def step(self, action_index):
        """Thực hiện action; trả về next_state, reward."""
        ...
```

Đây là giao diện gợi ý, chưa phải code hoàn chỉnh. Nếu mô phỏng có trạng thái kết thúc thực sự, cần trả thêm cờ kết thúc.

### Thứ tự xử lý một khe

```python
selected = actions[action_index]

# 1. Xét khả năng truyền bằng pin ĐẦU khe.
can_transmit = battery >= tx_energy_units

# 2. Tính reward bằng kênh HIỆN TẠI.
reward = sum(
    bandwidth_hz
    * np.log2(
        1 + tx_power_watt * channel[i] / noise_power_watt
    )
    for i in selected
    if can_transmit[i]
)

# 3. Tính năng lượng đã dùng bởi những UE thực sự truyền.
spent = np.zeros(N)
for i in selected:
    if can_transmit[i]:
        spent[i] = tx_energy_units

# 4. Thu hoạch năng lượng, có hiệu lực cho khe tiếp theo.
harvested = rng.poisson(harvest_rates, size=N)
battery = np.minimum(
    battery_capacity,
    battery - spent + harvested,
)

# 5. Sinh kênh của khe tiếp theo rồi tạo next_state.
```

Đoạn trên minh họa logic bên trong `step()`, cần tích hợp các biến vào lớp và import NumPy khi triển khai.

Công thức cập nhật pin:

```text
B_i(t+1) = min(C, B_it + E_it - z_it × I_it × E_tx)
```

Trong đó:

- `C`: dung lượng pin tối đa.
- `E_it`: năng lượng UE i thu hoạch tại khe t.
- `I_it`: bằng 1 nếu UE i được chọn, ngược lại bằng 0.
- `z_it`: bằng 1 nếu UE i đủ pin truyền.
- `E_tx`: năng lượng tiêu thụ cho một lần truyền.

Bài dùng `P` trong công thức pin với độ dài khe chuẩn hóa bằng 1. Trong code nên tách rõ năng lượng truyền và công suất phát. Với đại lượng vật lý:

```text
E_tx = P_tx × slot_duration
```

Nếu pin đo bằng đơn vị năng lượng quy ước, cần thêm quy đổi tương ứng.

**Điểm dễ sai:** không cộng năng lượng thu hoạch trước khi xét UE có đủ pin truyền hay không. Năng lượng thu tại khe t chỉ được dùng từ khe t+1.

### Mô hình kênh và năng lượng

Mô hình sinh kênh cần cài riêng. Nếu ban đầu dùng kênh ngẫu nhiên đơn giản, đó là **bản kiểm thử thuật toán**, chưa phải tái lập đầy đủ mô phỏng của bài.

Bài mô phỏng UE di chuyển và kênh phụ thuộc khoảng cách. Bài cũng sử dụng quá trình năng lượng đến Poisson với tốc độ khác nhau giữa các UE. `harvest_rates = 10` cho mọi UE là cấu hình thử đơn giản hơn.

## 4. Xây mạng LSTM-DQN

Cấu trúc file gợi ý:

```text
code/algorithm1/
├── env.py
├── model.py
├── replay_buffer.py
└── train.py
```

Một lựa chọn triển khai là cho LSTM đọc **cửa sổ các state liên tiếp**:

```text
Input:        [batch_size, sequence_length, 60]
Hidden cuối:  [batch_size, 128]
Q output:     [batch_size, 435]
```

Ví dụ `sequence_length = 8` là **lựa chọn triển khai**, không phải thông số Algorithm 1 đã quy định.

Nếu dùng cửa sổ lịch sử, replay phải lưu hoặc dựng được các chuỗi liên tiếp đúng thứ tự. **Không lấy ngẫu nhiên 8 state không liên quan rồi ghép thành một chuỗi.**

Khi bắt đầu episode, có thể đệm lịch sử bằng state đầu tiên; cần dùng nhất quán khi train và đánh giá, không nối chuỗi qua các episode độc lập.

Bài chưa mô tả rõ cách xử lý hidden state khi kết hợp LSTM và replay. Hãy ghi rõ lựa chọn của mình trong báo cáo.

## 5. Replay buffer và cập nhật DQN

Nếu dùng cửa sổ lịch sử, mỗi mẫu có thể chứa:

```text
(history_t, action_t, reward_t, history_t_plus_1, terminal_t)
```

Dùng hai mạng:

- `online_net`: chọn action và được cập nhật bằng gradient.
- `target_net`: tính TD target, không nhận gradient.

Khởi tạo `target_net` bằng bản sao trọng số của `online_net`.

### Chọn action bằng epsilon-greedy

```text
Với xác suất epsilon:
    Chọn ngẫu nhiên một action trong 435 action.

Với xác suất 1 - epsilon:
    Chọn action có Q_online(history_t, action) lớn nhất.
```

### TD target

```text
Nếu transition kết thúc episode thực sự:
    y = reward

Nếu chưa kết thúc:
    y = reward + gamma × max_a Q_target(next_history, a)
```

Viết gọn:

```text
y = reward
    + gamma × (1 - terminal) × max_a Q_target(next_history, a)
```

### Loss

```text
q_selected = Q_online(history, action_đã_thực_hiện)

loss = trung bình trên minibatch của (y - q_selected)^2
```

Chỉ lấy gradient qua `q_selected`, không lấy gradient qua `y`.

Bài dùng trọng số target `theta_minus`, nhưng Algorithm 1 không chỉ rõ chu kỳ đồng bộ. Có thể chọn chu kỳ đồng bộ rồi ghi rõ đó là cấu hình triển khai.

Nếu chỉ dừng mô phỏng vì hết ngân sách số bước, không nhất thiết đó là trạng thái terminal của bài toán liên tục. Cần phân biệt giới hạn chạy với kết thúc thực sự khi tính target.

## 6. Vòng train tổng quát

Đây là giả mã để thấy thứ tự, chưa phải chương trình chạy được:

```python
state = env.reset()
state_history = initialize_history(state)

for step in range(total_steps):
    # 1. Chọn action.
    if rng.random() < epsilon:
        action = random_action()
    else:
        action = argmax_q(state_history)

    # 2. Tương tác môi trường.
    next_state, reward = env.step(action)
    next_state_history = append_state(state_history, next_state)

    # terminal phải phản ánh quy ước kết thúc của môi trường.
    terminal = False

    # 3. Lưu kinh nghiệm; tránh lưu tham chiếu bị sửa về sau.
    replay.add(
        state_history.copy(),
        action,
        reward,
        next_state_history.copy(),
        terminal,
    )

    # 4. Chỉ train khi đủ dữ liệu.
    if replay_is_ready:
        batch = replay.sample(batch_size)
        # Tính TD target bằng target_net.
        # Lấy Q của action đã thực hiện bằng online_net.
        # Tính MSE loss.
        # zero_grad → backward → optimizer.step.

    # 5. Đồng bộ target_net theo lịch đã chọn.
    # 6. Giảm epsilon theo lịch đã chọn.
    state_history = next_state_history
```

Nếu dùng episode hữu hạn, bổ sung reset môi trường và lịch sử khi episode kết thúc.

## 7. Thông số bài báo và cấu hình hiện tại

Phần VI nêu:

| Tham số | Giá trị |
|---|---|
| Số UE | 30 |
| LSTM units | 128 |
| Learning rate | 0.0001 |
| Discount gamma | 0.99 |
| Batch size | 16 |
| Replay capacity | 100000 |
| Băng thông | 5 MHz |
| Tốc độ di chuyển UE | 1 m/s |
| Vùng mô phỏng | 500 m × 500 m |

Bài cũng mô tả fully connected layer dùng tanh. Khi triển khai, cần làm rõ vị trí activation và thang reward/Q; không tự giới hạn Q vào `[-1, 1]` nếu target không cùng thang.

Các giá trị `bandwidth_hz = 100`, `tx_energy_units = 10` trong file hiện tại là **cấu hình thử**, không phải toàn bộ cấu hình gốc.

Đặc biệt:

- Phân biệt đơn vị năng lượng pin với công suất watt dùng trong SNR.
- Không đưa trực tiếp dBm vào công thức SNR tuyến tính.
- Mô tả lượng tử hóa pin theo dBm trong bài cần được làm rõ khi quy đổi sang mô hình năng lượng vật lý; không coi một bước dBm là một lượng joule cố định.
- Nếu scale reward để train ổn định, dùng nhất quán và ghi rõ; khi báo cáo tốc độ thực cần quy đổi lại.

## 8. Kiểm tra trước khi train dài

- [ ] State có đúng 60 phần tử với N = 30.
- [ ] Có đúng 435 action với N = 30, K = 2.
- [ ] Mỗi action chọn đúng K UE khác nhau.
- [ ] Pin luôn nằm trong khoảng từ 0 đến battery_capacity.
- [ ] UE thiếu pin không tạo reward và không bị trừ năng lượng truyền.
- [ ] Năng lượng vừa thu không được dùng ngay trong khe hiện tại.
- [ ] Reward dùng kênh trước khi chuyển sang khe tiếp theo.
- [ ] Replay không ghép các state rời rạc thành chuỗi LSTM.
- [ ] TD target không nhận gradient.
- [ ] Có baseline random và round-robin.
- [ ] Đánh giá với epsilon = 0 trên các lượt mô phỏng độc lập.

**Bước tiếp theo: hoàn thiện và kiểm thử env.py trước. Môi trường sai thì loss vẫn có thể giảm nhưng mạng học sai bài toán.**
