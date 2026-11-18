# Hướng dẫn triển khai Thuật toán 1 trong bài RL-MAC

Tài liệu giải thích cách chuyển **Algorithm 1: LSTM-DQN based Access Control Algorithm** thành chương trình: định nghĩa UE và môi trường, tạo state, tính H theo path loss, cập nhật pin, ánh xạ hành động, tổ chức replay memory D, xác định Ep, xây mạng LSTM và thiết kế các hàm huấn luyện.

Nguồn chính là [bài gốc](../../rl-mac.pdf), đặc biệt Mục II-A, III, VI và Algorithm 1 ở trang 6; đối chiếu với [môi trường hiện có](env-astra.py). Công thức được viết dưới dạng văn bản để đọc được cả khi trình xem Markdown không hỗ trợ LaTeX.

**Quy ước nguồn:** “Theo bài” là nội dung bài báo; “Đang có trong code” là mô tả file hiện tại; “Đề xuất triển khai” là lựa chọn bổ sung khi bài chưa quy định đủ. Các cấu hình thử không đồng nghĩa với tái lập kết quả của bài.

## 1. Thuật toán 1 giải quyết việc gì?

Hệ thống có một trạm gốc **BS** và N thiết bị người dùng **UE**. Mỗi UE có pin, thu hoạch năng lượng và luôn có dữ liệu cần gửi. Mỗi khe thời gian, BS chọn đúng K UE sử dụng K kênh trực giao để truyền đường lên.

BS là **một agent tập trung**. UE là các đối tượng của môi trường; không phải mỗi UE tự chạy một mạng DQN.

Trong Algorithm 1, BS biết kênh và **pin thật hiện tại của toàn bộ UE**. Nó học cách chọn nhóm UE để tối đa hóa tổng tốc độ có chiết khấu dài hạn. Chọn UE có kênh tốt giúp tăng tốc độ ngay lập tức nhưng cũng làm giảm pin dành cho các khe sau.

```text
Môi trường đầu khe t: kênh H_t và pin thật B_t
    ↓
S_t = [H_t, B_t] → chuẩn hóa → cửa sổ history_t
    ↓
LSTM → fully connected → Q của từng nhóm K UE
    ↓
epsilon-greedy → action_id → tra bảng nhóm UE
    ↓
env.step(action_id)
    ├── xét pin đầu khe, tính reward bằng H_t
    ├── trừ năng lượng truyền, cộng năng lượng thu hoạch
    └── di chuyển UE, tính H_(t+1), trả state mới
    ↓
lưu D → lấy minibatch → tính TD target → cập nhật mạng
```

Không cần mạng dự đoán pin, các ma trận X/M/G, pin dự đoán b_it hoặc hệ số phạt beta của Algorithm 3. LSTM trong Algorithm 1 phục vụ xấp xỉ Q cho việc lập lịch.

## 2. Tình trạng mã nguồn và cấu trúc triển khai

| File                        | Tình trạng thực tế                                                             |
| --------------------------- | ---------------------------------------------------------------------------------- |
| [env.py](env.py)             | Chỉ có các hằng số cấu hình, chưa có lớp môi trường                   |
| [env-astra.py](env-astra.py) | Đã có lớp `RLMACEnv`, mô hình UE/kênh/pin, action và `reset/step`      |
| [HUONG_DAN.md](HUONG_DAN.md) | Hướng dẫn ngắn trước đây; một số ví dụ chưa phản ánh API hiện tại |
| `model.py`                | Đề xuất bổ sung lớp `LSTMDQN`                                               |
| `replay_buffer.py`        | Đề xuất bổ sung bộ nhớ kinh nghiệm                                          |
| `agent.py`                | Đề xuất bổ sung chọn action, cập nhật DQN và target                        |
| `train.py`                | Đề xuất bổ sung vòng tương tác và huấn luyện                            |
| `evaluate.py`             | Đề xuất bổ sung đánh giá và baseline                                       |

`env-astra.py` **không import cấu hình từ `env.py`**. Sửa hằng số ở `env.py` hiện chưa làm thay đổi `RLMACEnv`.

Từ thư mục gốc dự án, có thể chạy ví dụ môi trường:

```bash
python3 code/algorithm1/env-astra.py
```

Lệnh cần NumPy, chạy 5 khe với action ngẫu nhiên, chưa huấn luyện DQN. Tên file có dấu `-` không dùng được trong câu lệnh `from env-astra import ...`. Để giữ tên hiện tại, có thể nạp theo đường dẫn:

```python
import importlib.util
from pathlib import Path

# Đặt trong train.py cùng thư mục env-astra.py.
env_path = Path(__file__).with_name("env-astra.py")
spec = importlib.util.spec_from_file_location("rlmac_env", env_path)
if spec is None or spec.loader is None:
    raise ImportError(f"Cannot load {env_path}")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
RLMACEnv = module.RLMACEnv
```

Khi tổ chức lại dự án, có thể thống nhất `env.py` chứa lớp môi trường và `config.py` chứa cấu hình. Đây là đề xuất cấu trúc, chưa phải thay đổi đã được thực hiện.

## 3. Các biến môi trường

“Biến môi trường” ở đây là biến của **mô phỏng RL**, không phải biến hệ điều hành hoặc tệp `.env`.

### 3.1. Tham số cố định trong một lần chạy

| Ký hiệu/tên code            | Ý nghĩa                                              | Đơn vị hoặc dạng             |
| ------------------------------ | ------------------------------------------------------ | --------------------------------- |
| `N`                          | Tổng số UE                                           | Số nguyên dương               |
| `K`                          | Số UE được chọn mỗi khe; số kênh trực giao    | `1 <= K <= N`                   |
| `battery_capacity = C`       | Dung lượng pin của mỗi UE                          | Đơn vị năng lượng quy ước |
| `tx_energy_units = E_tx`     | Năng lượng cho một lần truyền thành công       | Cùng đơn vị với pin          |
| `tx_power_watt = P_tx`       | Công suất phát dùng khi tính SNR                  | Watt                              |
| `bandwidth_hz = F`           | Hệ số băng thông trong công thức tốc độ       | Hz; xem mục 8.3                  |
| `noise_power_watt = sigma²` | Công suất nhiễu thu                                 | Watt, phải dương               |
| `area_side_m`                | Cạnh vùng mô phỏng hình vuông                    | Mét, không phải bán kính     |
| `bs_position`                | Tọa độ BS                                           | Mảng `(2,)`, mét              |
| `speed_m_s`                  | Tốc độ UE                                           | m/s                               |
| `slot_duration_s = dt`       | Thời lượng một khe                                 | Giây                             |
| `min_distance_m`             | Chặn dưới khoảng cách trước khi lấy log        | Mét                              |
| `harvest_rates = lambda`     | Số sự kiện thu hoạch kỳ vọng mỗi UE mỗi khe    | Một số hoặc vector `(N,)`    |
| `seed`                       | Hạt giống bộ sinh ngẫu nhiên                      | Số nguyên                       |
| `normalize_obs`              | Có đổi thang đầu vào mạng hay không            | Boolean                           |
| `max_actions`                | Chặn số tổ hợp trước khi cấp phát action table | Mặc định 1.000.000             |

Phải có `E_tx <= C`; nếu không UE không bao giờ tích đủ pin để truyền. K là số UE **được chọn**; số UE thực sự truyền có thể nhỏ hơn K vì thiếu pin.

### 3.2. Đại lượng thay đổi theo thời gian

| Tên                   | Ý nghĩa                                      | Kích thước                         |
| ---------------------- | ---------------------------------------------- | ------------------------------------- |
| `t`                  | Chỉ số khe, code bắt đầu từ 0            | Số nguyên                           |
| `positions`          | Tọa độ của từng UE                        | `(N,2)`                             |
| `path_loss_db`       | Suy hao đường truyền UE–BS                | `(N,)`, dB                          |
| `channel_gain = H_t` | Độ lợi công suất kênh tuyến tính       | `(N,)`, không đơn vị            |
| `battery = B_t`      | Năng lượng còn lại đầu khe              | `(N,)`, số nguyên trong `[0,C]` |
| `scheduled = I_t`    | UE có được chọn không                    | `(N,)`, Boolean                     |
| `transmitting`       | UE được chọn và đủ pin                  | `(N,)`, Boolean nội bộ            |
| `harvested = E_t`    | Năng lượng thu trong khe                    | `(N,)`, số nguyên không âm      |
| `consumed`           | Năng lượng thực sự tiêu thụ             | `(N,)`                              |
| `overflow`           | Năng lượng bỏ do pin đầy                 | `(N,)`                              |
| `reward = R_t`       | Tổng tốc độ của các UE thực sự truyền | Một số thực, bit/s                 |

`harvest_rates` là tham số phân phối; `harvested` là kết quả lấy mẫu. Ví dụ lambda_i=0.2 không có nghĩa UE nhận chính xác 0.2 đơn vị mỗi khe.

### 3.3. Hai cấu hình hiện tại khác nhau

| Tham số                        |                       Trong `env.py` | Mặc định `RLMACEnv` trong `env-astra.py` |
| ------------------------------- | -------------------------------------: | ----------------------------------------------: |
| N                               |                                     30 |                                              30 |
| K                               |                                     15 |                                               2 |
| Dung lượng pin                |                                    100 |                                             100 |
| Năng lượng mỗi lần truyền |                 Chưa khai báo riêng |                                    10 đơn vị |
| Công suất phát               |      `TX_POWER=2` W theo chú thích |                                            10 W |
| Băng thông                    |                          `BW=5e6` Hz |                                          100 Hz |
| Nhiễu                          |                                    1 W |                                             1 W |
| Thu hoạch                      |                         10 cho mọi UE |                                  10 cho mọi UE |
| Vùng                           | `CELL_RANGE=500`, mới là hằng số |                        Vùng vuông cạnh 500 m |
| Seed                            |                                     42 |                                              42 |

Khi báo cáo, ghi rõ tham số thực tế đã truyền vào constructor. Đặc biệt nhiễu 1 W kết hợp với H rất nhỏ làm SNR/reward rất nhỏ; đây chưa phải cấu hình nhiễu đã hiệu chỉnh cho LTE.

## 4. Định nghĩa các UE

### 4.1. Mỗi UE có danh tính cố định

Một UE có thể biểu diễn bằng cùng chỉ số i trong các mảng NumPy, không bắt buộc tạo lớp `UE` riêng:

```text
UE i:
    positions[i]     = [x_i,y_i]
    battery[i]       = B_it
    channel_gain[i]  = H_it
    path_loss_db[i]  = PL_it
    harvest_rates[i] = lambda_i
```

Bài thường đánh số UE từ 1 đến N; code từ 0 đến N−1. UE `id=0` là UE thứ nhất trong cách gọi thông thường.

**Không sắp xếp lại vector UE theo kênh hoặc pin giữa các khe.** Chiều đầu vào và action table phải luôn ứng với cùng danh tính UE. Nếu đổi thứ tự, phải thiết kế lại ánh xạ tương ứng; hướng dẫn này giữ nguyên thứ tự.

### 4.2. Khởi tạo

Code đặt BS ở tâm vùng, vị trí UE phân bố đều trên `[0,area_side_m]²`, pin đầu đầy nếu không truyền `initial_battery`. Với cạnh 500 m, BS=(250,250); khoảng cách lớn nhất tới góc vùng khoảng 353.55 m.

Vị trí BS ở tâm, phân bố đều vị trí đầu và pin đầu đầy là **giả định của code**. Bài nêu BS cố định và UE random walk nhưng chưa quy định đủ các chi tiết này.

### 4.3. Di chuyển

`_advance_channel()` chọn hướng mới độc lập cho từng UE mỗi khe:

```text
theta_i ~ Uniform(0,2*pi)
delta_x = speed_m_s * slot_duration_s * cos(theta_i)
delta_y = speed_m_s * slot_duration_s * sin(theta_i)
```

Vượt biên thì phản xạ vào vùng, rồi tính lại H. Trong một khe, vị trí/kênh được giữ nguyên khi tính reward. Code chưa có queue gói tin vì bài giả định UE luôn có dữ liệu; thêm queue hoặc độ trễ là mở rộng bài toán.

## 5. Tính H_i theo path loss

### 5.1. Từ vị trí tới độ lợi công suất

```text
d_i,m  = sqrt((x_i-x_BS)^2 + (y_i-y_BS)^2)
d_i,km = max(d_i,m,min_distance_m) / 1000

PL_i,dB = 128.1 + 37.6 * log10(d_i,km)
H_i     = 10^(-PL_i,dB / 10)
```

PL càng lớn thì suy hao càng nhiều và H càng nhỏ. H là **độ lợi công suất tuyến tính**, không đơn vị, đúng vai trò của H_it trong công thức (7).

Mục VI của RL-MAC viết `log(d)` nhưng không làm rõ đơn vị d/cơ số tại đó. Quy ước `log10(d_km)` được đối chiếu với công thức macro-cell trong [ETSI TR 136 942, mục 4.5.2](https://www.etsi.org/deliver/etsi_tr/136900_136999/136942/18.00.00_60/tr_136942v180000p.pdf). Không lấy `log2` dùng cho Shannon áp sang path loss.

| Khoảng cách |          PL |                   H |
| ------------: | ----------: | ------------------: |
|          50 m |  79.1813 dB |   1.20746 × 10⁻⁸ |
|         100 m |  90.5000 dB | 8.91251 × 10⁻¹⁰ |
|         250 m | 105.4625 dB | 2.84280 × 10⁻¹¹ |

Ví dụ UE=(350,250), BS=(250,250): d=100 m=0.1 km, PL=90.5 dB, H≈8.91251×10⁻¹⁰.

### 5.2. Phân biệt H_i và h_i

Trong một số tài liệu, h_i là hệ số kênh **biên độ**, có thể là số phức. Khi chỉ xét suy hao:

```text
|h_i| = 10^(-PL_i,dB / 20)
H_i   = |h_i|² = 10^(-PL_i,dB / 10)
```

Dùng tên `channel_gain` hoặc H cho độ lợi công suất. Không dùng `10^(-PL/20)` rồi đưa thẳng vào SNR như H. Mô hình hiện tại không có fading/shadowing. Nếu thêm fading g, có thể đặt `H=H_pathloss*|g|²`, nhưng phải mô tả phân phối và tương quan thời gian đã thêm.

### 5.3. Các điểm cần giữ nhất quán

- Tọa độ dùng mét; công thức trên dùng km. Thiếu phép chia 1000 làm sai PL rất lớn.
- `min_distance_m` tránh log(0). Mặc định 1 m chỉ là lựa chọn số học.
- Mô hình macro-cell không chính xác ở khoảng cách rất ngắn; chặn 1 m không bảo đảm tính chính xác vật lý gần BS. [Phạm vi mô hình, ETSI mục 4.5.2](https://www.etsi.org/deliver/etsi_tr/136900_136999/136942/18.00.00_60/tr_136942v180000p.pdf).
- SNR dùng H tuyến tính; không dùng PL dB hoặc H đã chuẩn hóa.
- Reward dùng H đầu khe; sau đó mới di chuyển để tạo H của khe tiếp theo.

## 6. Mức pin và năng lượng thu hoạch

### 6.1. Pin là năng lượng còn lại

```text
B_it ∈ {0,1,...,C}
z_it = 1 nếu B_it >= E_tx, ngược lại bằng 0
I_it = 1 nếu UE i được chọn, ngược lại bằng 0
consumed_it = I_it * z_it * E_tx

B_i(t+1) = min(C, B_it - consumed_it + E_it)
overflow_it = max(B_it - consumed_it + E_it - C,0)
```

Đây là công thức (2), đặt tên chi phí truyền là E_tx để tách khỏi công suất P. `B/C` là tỷ lệ pin đưa vào mạng; B mới là lượng năng lượng dùng xét đủ pin và cập nhật môi trường. C=5,B=3 nghĩa là còn 3 đơn vị, tương ứng 60% dung lượng.

UE được chọn nhưng thiếu pin vẫn là action hợp lệ: không truyền, reward của UE đó bằng 0, consumed bằng 0. Code không tự thay UE và không thêm penalty.

### 6.2. Năng lượng khe t chỉ dùng từ khe t+1

Thứ tự xử lý:

1. Xét đủ pin bằng B_t.
2. Tính truyền và tiêu hao trong khe.
3. Cộng năng lượng thu, giới hạn bởi C.
4. Trả B_(t+1).

Ví dụ B_t=1,E_tx=2,E_t=3: UE không truyền trong khe hiện tại; sau khe pin là 4. Không cộng thành 4 trước rồi cho truyền ngay.

Tất cả UE đều thu hoạch, kể cả UE không được chọn. Pin lý tưởng không rò rỉ; code không tính tiêu hao mạch ngoài năng lượng truyền, phù hợp giả định đơn giản của bài.

### 6.3. Poisson và lambda_i

Code dùng `rng.poisson(harvest_rates)`, mỗi sự kiện tương ứng một đơn vị năng lượng:

```text
E_it ~ Poisson(lambda_i)
E[E_it] = lambda_i đơn vị/khe
```

Bài nói tốc độ thu hoạch khác nhau giữa các UE nhưng không cho cụ thể toàn bộ lambda_i. Ví dụ tự chọn cho 5 UE là `[0.1,0.2,0.4,0.6,0.8]`; N=30 cần vector 30 phần tử, hoặc một số chung để constructor mở rộng.

Lambda hiện là số sự kiện **mỗi khe**. Nếu nguồn dữ liệu dùng mỗi giây:

```text
lambda_slot = lambda_per_second * slot_duration_s
```

Đổi `slot_duration_s` trong code hiện tại không tự thay lambda hoặc E_tx; người triển khai phải quy đổi đồng bộ.

### 6.4. Liên hệ pin với công suất vật lý

Định nghĩa `energy_quantum_j` là số joule trong một đơn vị pin:

```text
energy_tx_j = tx_power_watt * slot_duration_s
tx_energy_units = energy_tx_j / energy_quantum_j
```

Ví dụ tự chọn: P=0.1 W,dt=1 s,mỗi đơn vị pin=0.05 J thì E_tx=2. Môi trường hiện yêu cầu pin/chi phí là số nguyên, nên chọn đơn vị để tỷ số nguyên hoặc công bố quy tắc lượng tử hóa nếu mở rộng code. Không ép kiểu int âm thầm làm mất năng lượng.

Bài ghi pin lượng tử hóa “5 dBm per unit” và công suất truyền “2 units”. dBm là công suất logarithm, không phải đơn vị năng lượng cộng trừ. Mô tả đó chưa đủ để suy ra duy nhất mô hình pin theo joule.

Đổi công suất riêng biệt bằng `P_watt=10^((P_dBm-30)/10)`. Không cộng/trừ dBm trong phương trình pin; không tự kết luận 2 đơn vị chính là 2 W hoặc 10 dBm.

## 7. State và không gian trạng thái

### 7.1. State vật lý

Theo Mục III-A:

```text
H_t = [H_0t,...,H_(N-1)t]
B_t = [B_0t,...,B_(N-1)t]
S_t = [H_t,B_t]
shape(S_t) = (2*N,)
```

N=30 cho 60 đặc trưng: 30 H theo sau bởi 30 B. Code không xen kẽ `[H0,B0,H1,B1,...]`.

Ví dụ N=3:

```text
H_t = [1e-9,5e-10,2e-11]
B_t = [5,1,3]
S_t = [1e-9,5e-10,2e-11,5,1,3]
```

**60 là số chiều của một state, không phải số lượng state.** H liên tục, B rời rạc; riêng số cấu hình pin đã là `(C+1)^N`. DQN xấp xỉ Q từ vector, không lập bảng liệt kê toàn bộ state.

Vị trí, lambda và RNG nằm bên trong simulator; state theo bài chỉ đưa H/B vào mạng. Không đưa năng lượng tương lai chưa quan sát vào state đầu khe.

Với mô hình di chuyển có vị trí ẩn và biên vùng, `[H,B]` không tự động là state Markov đầy đủ của simulator. LSTM giúp dùng thêm lịch sử nhưng không chứng minh tính Markov cho mọi mô hình di chuyển.

### 7.2. Observation chuẩn hóa

H có thể cỡ 10⁻⁹, pin cỡ 1–100. `_get_obs()` hiện có hai chế độ:

```text
normalize_obs=False: obs = [H,B]               # float64
normalize_obs=True:  obs = [-PL_dB/200,B/C]    # float32
```

Phép đổi kênh tương đương `log10(H)/20`. PL=90.5 dB cho đặc trưng −0.4525. Đây không phải min-max; không bảo đảm các giá trị kênh nằm trong [0,1].

Đề xuất bật `normalize_obs=True` khi huấn luyện. H vật lý vẫn ở `env.channel_gain` để tính reward. Nếu chuẩn hóa bên ngoài, tránh chuẩn hóa hai lần.

### 7.3. Cửa sổ cho LSTM

Đề xuất `sequence_length=W=8`:

```text
history_t = [obs_(t-W+1),...,obs_t]
shape(history_t) = (W,2*N)
```

Đầu episode chưa đủ lịch sử thì lặp observation đầu:

```python
import numpy as np

def initialize_history(obs, sequence_length):
    return np.repeat(
        np.asarray(obs, dtype=np.float32)[None, :],
        sequence_length,
        axis=0,
    )

def append_state(history, next_obs):
    next_row = np.asarray(next_obs, dtype=np.float32)[None, :]
    return np.concatenate((history[1:], next_row), axis=0)
```

W=3 cho các cửa sổ `[s0,s0,s0]`, `[s0,s0,s1]`, `[s0,s1,s2]`. Các bản sao đầu chuỗi là padding, không phải các quan sát thật trước reset.

W=8 và quy tắc padding là lựa chọn bổ sung, không được Algorithm 1 quy định. Train và đánh giá phải dùng cùng quy tắc; không nối lịch sử qua các episode độc lập. `history_t` ở đây không phải ma trận lịch sử lập lịch X_t của Algorithm 2/3.

## 8. Ánh xạ hành động và reward

### 8.1. Một action là một nhóm K UE

```text
A = {mọi tập con K UE của N UE}
num_actions = C(N,K) = N!/(K!*(N-K)!)
```

Tạo bảng cố định:

```python
from itertools import combinations

actions = tuple(combinations(range(N), K))
```

Đây là tổ hợp: `(1,3)` và `(3,1)` cùng quyết định. Action không chứa công suất và không phân biệt hoán vị gán UE vào các kênh trực giao trong mô hình hiện tại.

Bảng đầy đủ với N=5,K=2:

| action_id | UE được chọn, chỉ số từ 0 | Vector I    |
| --------: | -------------------------------- | ----------- |
|         0 | (0,1)                            | [1,1,0,0,0] |
|         1 | (0,2)                            | [1,0,1,0,0] |
|         2 | (0,3)                            | [1,0,0,1,0] |
|         3 | (0,4)                            | [1,0,0,0,1] |
|         4 | (1,2)                            | [0,1,1,0,0] |
|         5 | (1,3)                            | [0,1,0,1,0] |
|         6 | (1,4)                            | [0,1,0,0,1] |
|         7 | (2,3)                            | [0,0,1,1,0] |
|         8 | (2,4)                            | [0,0,1,0,1] |
|         9 | (3,4)                            | [0,0,0,1,1] |

Mạng trả 10 Q-value. Argmax trả 5 thì chọn `actions[5]=(1,3)`. Q tại chỉ số 5 (phần tử thứ sáu) không phải Q của riêng UE 5.

N=30,K=2 có 435 action: `actions[17]=(0,18)`, `actions[434]=(28,29)`. **Lấy argmax một lần; không lấy top-K đầu ra.**

`env.action_id([3,1])` đổi ngược nhóm UE thành ID; nó tự sắp xếp rồi tra bảng. Khi lưu/nạp model phải giữ cùng N/K và quy tắc thứ tự action.

### 8.2. Giới hạn khi K lớn

|  N |  K |  Số action |
| -: | -: | ----------: |
|  5 |  2 |          10 |
| 30 |  2 |         435 |
| 30 | 10 |  30.045.015 |
| 30 | 15 | 155.117.520 |

Đưa K=15 của `env.py` vào môi trường hiện tại sẽ bị chặn bởi `max_actions`. Riêng Linear từ 128 hidden units tới 155.117.520 action đã cần hơn 20 tỷ tham số tính cả bias, khoảng 80 GB ở float32, chưa tính gradient/optimizer/action table.

Nên kiểm chứng trước bằng N nhỏ hoặc N=30,K=2. Tăng `max_actions` không giải quyết chi phí. Giảm tập action hoặc phân rã action là thay đổi phương pháp cần mô tả riêng.

Không tự loại action chứa UE thiếu pin nếu mục tiêu là giữ không gian hành động của bài: bài cho phép chọn UE thiếu pin rồi nhận tốc độ 0 cho UE đó.

### 8.3. Reward

Theo công thức (7):

```text
SNR_it = P_tx_watt * H_it / noise_power_watt
R_t = sum trên các UE được chọn:
      z_it * F_hz * log2(1 + SNR_it)
```

Reward là **bit/s**. Muốn tính lượng bit trong khe thì nhân thêm dt. Code dùng dạng ổn định số:

```python
available_rates = bandwidth_hz * np.log1p(snr) / np.log(2.0)
actual_rates = np.where(transmitting, available_rates, 0.0)
reward = float(actual_rates.sum())
```

`log1p(snr)` giảm mất độ chính xác khi SNR rất nhỏ. Không thay `log(1+snr)` bằng `log(snr)`.

**Phải công bố cách hiểu F:** công thức (7) nhân F cho từng UE, nhưng Mục VI gọi F=5 MHz là tổng băng thông. Code hiện dùng mỗi UE một hệ số `bandwidth_hz`, đúng biểu thức đang viết. Nếu chia tổng băng thông đều cho K kênh, đặt `bandwidth_hz=total_bandwidth_hz/K`, đồng thời chọn nhiễu ứng với băng thông đó. Hai cách diễn giải khác kết quả; không âm thầm đổi rồi gọi là tái lập nguyên bản.

Có thể học bằng `reward_train=reward_bps/reward_scale`, với scale cố định dương và nhất quán trong replay/target. Giữ reward_bps để báo cáo. Đổi thang không thay việc chọn đơn vị vật lý đúng.

### 8.4. Ví dụ hoàn chỉnh một khe

Ví dụ tự chọn N=5,K=2,C=5,E_tx=2:

```text
B_t             = [5,1,4,3,0]
action_id       = 5 → chọn (1,3)
I_t             = [0,1,0,1,0]
đủ pin          = [1,0,1,1,0]
thực sự truyền  = [0,0,0,1,0]
consumed        = [0,0,0,2,0]
harvested       = [1,2,0,4,1]
trước chặn C    = [6,3,4,5,1]
B_(t+1)         = [5,3,4,5,1]
overflow        = [1,0,0,0,0]
```

Chỉ UE id=3 truyền. Nếu nó cách BS 50 m, H≈1.20746×10⁻⁸, P=0.1 W, nhiễu=10⁻¹³ W,F=10⁶ Hz:

```text
SNR_3 ≈ 12074.6009
R_t = 10^6 * log2(1+SNR_3)
    ≈ 13,559,807.36 bit/s
    ≈ 13.5598 Mbit/s
```

UE id=1 nhận thêm pin sau khe nhưng không đóng góp reward hiện tại. Sau cập nhật pin, môi trường di chuyển UE và tính H_(t+1) để tạo state tiếp theo.

## 9. Định nghĩa D: bộ nhớ kinh nghiệm

### 9.1. D chứa gì?

Theo Mục III-B, một kinh nghiệm là một chuyển tiếp:

```text
e_t = (S_t,A_t,R_t,S_(t+1))
D = {e_1,...,e_t}
```

D không phải khoảng cách d, tập UE hay trọng số mạng. Nó là dữ liệu thu được khi agent tương tác với môi trường.

Với lựa chọn LSTM đọc cửa sổ, đề xuất lưu:

```text
transition = (
    history_t,      # (W,2N), float32
    action_id,      # số nguyên
    reward_train,   # số thực
    next_history,   # (W,2N), float32
    terminated,     # kết thúc thật của bài toán?
)
```

Có thể lưu thêm `truncated`, `episode_id`, `step_in_episode` để theo dõi. Nếu dựng chuỗi từ các transition đơn lẻ thay vì lưu sẵn cửa sổ, cần biết ranh giới episode và đúng thứ tự thời gian.

Thêm các mảng bằng bản sao để việc sửa môi trường/history sau đó không thay đổi kinh nghiệm cũ.

### 9.2. Dung lượng, minibatch và thứ tự chuỗi

Đề xuất FIFO/ring buffer: khi đầy, bỏ mẫu cũ nhất. Theo Mục VI:

```text
replay_capacity = 100_000
batch_size = 16
```

Batch size=16 nghĩa là mỗi lần cập nhật dùng 16 kinh nghiệm. Nó không phải số UE, số episode hay chiều dài chuỗi W.

Lấy ngẫu nhiên các **cửa sổ hoàn chỉnh**, giữ thời gian bên trong từng cửa sổ:

```text
Đúng: 16 mẫu độc lập; mỗi mẫu chứa 8 state liên tiếp.
Sai:  lấy 16 state ngẫu nhiên rồi coi là 16 bước liên tiếp.
```

History và next_history phải lệch đúng một bước. Đầu episode padding theo mục 7.3. Ví dụ bộ nhớ đơn giản:

```python
from collections import deque
import random

class ReplayBuffer:
    def __init__(self, capacity, seed=123):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.data = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def add(self, history, action, reward, next_history, terminated):
        self.data.append((
            history.copy(), int(action), float(reward),
            next_history.copy(), bool(terminated),
        ))

    def sample(self, batch_size):
        if batch_size <= 0 or batch_size > len(self.data):
            raise ValueError("invalid batch_size")
        return self.rng.sample(list(self.data), batch_size)

    def __len__(self):
        return len(self.data)
```

Chuyển deque thành list mỗi lần sample có chi phí O(|D|). Khi train dài, dùng ring buffer/mảng đánh chỉ số để tránh chi phí này. Đoạn trên nhằm giải thích cấu trúc dữ liệu.

Với W=8,N=30,float32 và 100.000 mẫu, riêng hai mảng history/next_history chiếm khoảng 384 MB, tức 366 MiB, chưa tính overhead Python. Lưu trajectory một lần rồi dựng cửa sổ tiết kiệm hơn nhưng phải xử lý ranh giới episode/padding.

Bài dùng L cho cả số action và dung lượng replay. Trong code tách `num_actions` và `replay_capacity`; 435 và 100.000 là hai đại lượng khác nhau.

## 10. Định nghĩa Ep, T và điều kiện kết thúc

### 10.1. Ep là số episode

Ep hoặc E_p được Algorithm 1 giới thiệu là **tổng số episode**:

```text
Ep = num_episodes
T = episode_horizon = số bước tối đa trong một episode
t = chỉ số khe bên trong episode
global_step = tổng số tương tác môi trường từ đầu lần train
update_count = tổng số lần optimizer cập nhật mạng
```

Ví dụ tự chọn Ep=50,T=1000 tạo tối đa 50.000 tương tác. Số cập nhật mạng có thể ít hơn vì warm-up/tần suất train.

Thông thường không reset D, online network hoặc optimizer mỗi episode; chỉ reset môi trường và lịch sử.

### 10.2. Chỗ không nhất quán trong bài

Dòng 3 Algorithm 1 gọi Ep là số episode, nhưng dòng 5 lặp `t=1,...,infinity`, dòng 15 lại so `t+1=Ep` để xác định bước cuối. Không chép nguyên điều kiện này vào chương trình.

Triển khai rõ ràng bằng vòng ngoài `episode in range(Ep)`, vòng trong `t in range(T)`, hoặc dùng một vòng tổng số bước cho bài toán liên tục. Ep và T là cấu hình huấn luyện bổ sung vì bài chưa nêu quy tắc nhất quán.

### 10.3. terminated và truncated

| Cờ                 | Ý nghĩa                                                                    | Bỏ phần giá trị tương lai trong target? |
| ------------------- | ---------------------------------------------------------------------------- | --------------------------------------------- |
| `terminated=True` | Bài toán thực sự kết thúc, không còn reward tương lai              | Có                                           |
| `truncated=True`  | Dừng do giới hạn thời gian/ngân sách, quá trình gốc còn tiếp tục | Không, nếu học bài toán liên tục       |

`step()` hiện luôn trả `terminated=False`. Tất cả UE hết pin cũng không phải terminal vì có thể thu hoạch tiếp.

Đến T có thể reset để bắt đầu đoạn mới, nhưng transition cuối vẫn bootstrap từ **observation cuối trước reset**, không từ observation đầu episode mới. Sau đó khởi tạo lại history.

Nếu chủ ý đổi sang bài toán hữu hạn đúng T khe, có thể đặt terminal ở cuối T; đây là mục tiêu khác và nên thêm thời gian còn lại vào state để mô tả chính sách phụ thuộc thời hạn.

Khi lấy mẫu replay, dùng cờ terminated **của từng mẫu**, không dùng t của vòng train hiện tại.

## 11. Mạng LSTM-DQN

### 11.1. LSTM và Q-value có vai trò gì?

LSTM đọc chuỗi observation để tạo biểu diễn lịch sử. Phần DQN dự đoán Q của từng action từ biểu diễn đó.

Q không phải xác suất chọn UE hoặc tốc độ tức thời. Nó xấp xỉ tổng reward có chiết khấu khi chọn action hiện tại rồi tiếp tục theo chính sách:

```text
Q ≈ E[R_t + gamma*R_(t+1) + gamma²*R_(t+2) + ...]
```

Ở đây R_t là reward của action tại khe t; mọi transition cần dùng cùng quy ước chỉ số.

LSTM có hai bộ nhớ: `hidden` là biểu diễn đưa ra cho các lớp tiếp theo, `cell` lưu thông tin qua các bước chuỗi. Chúng khác H_t là kênh, B_t là pin và C là dung lượng pin.

Các cổng thực hiện:

```text
f = sigmoid(W_f*[x,h_prev] + b_f)    # giữ/quên bộ nhớ cũ
i = sigmoid(W_i*[x,h_prev] + b_i)    # lượng thông tin mới cần ghi
g = tanh(W_g*[x,h_prev] + b_g)       # nội dung ứng viên
c = f*c_prev + i*g
o = sigmoid(W_o*[x,h_prev] + b_o)    # lượng thông tin đưa ra
h = o*tanh(c)
```

Phép nhân giữa các vector là theo phần tử. Thư viện LSTM thực hiện các phép này; không cần tự viết bốn cổng.

### 11.2. Kích thước tensor

Chọn hidden size=128 theo Mục VI, W=8 theo đề xuất, N=30,K=2:

| Bước                               | Kích thước  |
| ------------------------------------ | -------------- |
| Một observation                     | `(60,)`      |
| Một cửa sổ                        | `(8,60)`     |
| Batch huấn luyện                   | `(16,8,60)`  |
| Đầu ra LSTM mọi bước            | `(16,8,128)` |
| Lấy đầu ra bước cuối           | `(16,128)`   |
| Linear sang Q                        | `(16,435)`   |
| Q khi chọn action cho một cửa sổ | `(1,435)`    |

128 là chiều hidden state, không phải 128 lớp, 128 UE hoặc 128 bước thời gian. Fully connected giữ chiều batch, không gom 16 mẫu thành một mẫu.

PyTorch với `batch_first=True` dùng thứ tự `(batch,sequence,feature)`. Với một lớp một chiều, hidden/cell cuối có shape `(1,batch,128)`. [Tài liệu API LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html).

### 11.3. Lớp mạng đề xuất

Đây là phần cần bổ sung vào `model.py`, chưa có trong source:

```python
import torch
from torch import nn

class LSTMDQN(nn.Module):
    def __init__(self, num_users, num_actions, hidden_size=128):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=2 * num_users,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.q_head = nn.Linear(hidden_size, num_actions)

    def forward(self, histories):
        # histories: [batch, sequence_length, 2*num_users]
        output, _ = self.lstm(histories)
        return self.q_head(output[:, -1, :])
```

Với cách này, hidden/cell bắt đầu bằng 0 và được tính lại cho mỗi cửa sổ, cả khi suy luận và replay. Không truyền hidden của một mẫu replay ngẫu nhiên sang mẫu khác. Bộ nhớ hiệu dụng giới hạn W.

Cách khác là giữ hidden xuyên trajectory và dùng replay chuỗi có burn-in, nhưng phức tạp hơn. Bài không mô tả rõ cách kết hợp hidden với replay; phải ghi lựa chọn trong báo cáo.

### 11.4. Tanh trong bài và Q head tuyến tính

Mục VI nói fully connected dùng tanh. Ví dụ trên chủ động dùng **Q head tuyến tính**, để Q không bị chặn trong [−1,1]; đây là lựa chọn khác mô tả activation của bài.

Nếu đặt tanh ở Q cuối trong khi reward vẫn là bit/s, target có thể lớn hơn 1 rất nhiều, khiến mạng không khớp được. Chỉ giữ tanh cuối khi có cách chuẩn hóa/biến đổi target với miền tương thích và giải thích rõ.

Tanh bên trong cell LSTM vẫn tồn tại trong cả hai lựa chọn. Không nhầm activation của cell với activation Q head. DQN không cần softmax ở Q head.

## 12. Chọn action và cập nhật DQN

### 12.1. Online và target network

- `online_net`, trọng số theta: chọn action và nhận cập nhật từ optimizer.
- `target_net`, trọng số theta_minus: tính giá trị đích, không nhận gradient từ TD loss.

Khởi tạo target là bản sao online:

```python
from copy import deepcopy

target_net = deepcopy(online_net)
target_net.eval()
for parameter in target_net.parameters():
    parameter.requires_grad_(False)
```

Theo chu kỳ tự chọn, ví dụ 500 lần cập nhật gradient, chạy `target_net.load_state_dict(online_net.state_dict())`.

Bài dùng theta_minus từ lần lặp trước nhưng không quy định đầy đủ lịch đồng bộ. Chu kỳ 500 là đề xuất, không phải tham số đã công bố.

### 12.2. Epsilon-greedy

```text
Với xác suất epsilon: chọn action_id ngẫu nhiên đều trong [0,num_actions).
Ngược lại: action_id = argmax Q_online(history).
```

`select_action(history,epsilon,online_net,policy_rng)` trả một số nguyên. Khi gọi mạng để chọn action, thêm batch dimension và tắt autograd.

Dùng RNG riêng cho policy và replay. `env.sample_action()` tiện thử nhưng dùng chung RNG của môi trường; số lần gọi nó có thể làm thay đổi chuỗi thu hoạch/di chuyển, gây khó so sánh trên cùng ngoại cảnh.

Ví dụ lịch epsilon tự chọn:

```text
epsilon_start = 1.0
epsilon_end = 0.05
epsilon_decay_steps = 20_000
fraction = min(global_step/epsilon_decay_steps,1)
epsilon = epsilon_start + fraction*(epsilon_end-epsilon_start)
```

Đánh giá dùng epsilon=0. Epsilon là xác suất khám phá, khác learning rate alpha và discount gamma.

### 12.3. Target và loss

```text
q_selected = Q_online(history)[action_id]
q_next_max = max_a Q_target(next_history)[a]
y = reward_train + gamma*(1-terminated)*q_next_max
loss = mean((q_selected-y)²) trên minibatch
```

Chỉ Q của action đã thực hiện được dùng trong loss của mẫu đó. Mã lõi, giả sử batch đã chuyển thành tensor cùng device:

```python
def optimize_model(online_net, target_net, optimizer,
                   histories, actions, rewards,
                   next_histories, terminated, gamma):
    # actions: int64 [batch]; rewards, terminated: [batch]
    q_all = online_net(histories)
    q_selected = q_all.gather(1, actions[:, None]).squeeze(1)

    with torch.no_grad():
        next_q = target_net(next_histories).max(dim=1).values
        targets = rewards + gamma * (1.0 - terminated.float()) * next_q

    loss = (q_selected - targets).square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.item())
```

Đây là target DQN thông thường, không phải Double DQN. Replay reward và target phải cùng thang đo.

Với loss=(y−Q)² và y detach, đạo hàm là `2*(Q-y)*grad(Q)`. Công thức (13) trong bài không khớp đủ dấu/hệ số với (12). Dùng autodiff MSE như trên, tránh chép gradient đó thành cập nhật thủ công.

## 13. Các hàm đã có trong môi trường

Bảng sau mô tả đúng API [env-astra.py](env-astra.py). Hàm bắt đầu bằng `_` là nội bộ; vòng train thường chỉ cần constructor, reset, step và bảng action.

| Hàm                                                       | Đầu vào                             | Kết quả/trách nhiệm                                    |
| ---------------------------------------------------------- | -------------------------------------- | ---------------------------------------------------------- |
| `RLMACEnv.__init__(...)`                                 | Cấu hình N/K/pin/kênh/thu hoạch... | Kiểm tra tham số, tạo action table/RNG/BS, gọi reset   |
| `reset(seed=None, initial_battery=None, positions=None)` | Seed, pin và vị trí tùy chọn      | Trả obs `(2N,)`, đặt t=0 và tính kênh đầu        |
| `_get_obs()`                                             | Dữ liệu hiện tại                   | Trả [H,B] hoặc [-PL/200,B/C] trong mảng mới            |
| `_update_channel()`                                      | Vị trí UE và BS                     | Cập nhật PL/H, không di chuyển                         |
| `_advance_channel()`                                     | Tốc độ/dt/RNG                       | Di chuyển, phản xạ biên, gọi `_update_channel()`    |
| `_sample_harvest()`                                      | Vector lambda                          | Trả vector Poisson `(N,)`                               |
| `action_id(users)`                                       | K chỉ số UE khác nhau               | Kiểm tra và trả ID tổ hợp                             |
| `sample_action()`                                        | RNG môi trường                      | Trả ID ngẫu nhiên đều                                 |
| `step(action_id)`                                        | Một ID nguyên hợp lệ               | Xử lý một khe, trả `next_obs,reward,terminated,info` |

Trong reset, `initial_battery` và `positions` là keyword-only. Pin có thể là số nguyên chung hoặc vector N số nguyên trong [0,C]; positions phải có shape `(N,2)` và nằm trong vùng. Gọi `reset(seed=42)` lặp lại từ seed đó; gọi `reset()` tiếp tục RNG hiện tại.

### 13.1. Giá trị trả về

```python
obs = env.reset(seed=42)
next_obs, reward_bps, terminated, info = env.step(action_id)
```

Đây là API tự thiết kế, không phải Gymnasium: reset không trả `(obs,info)`, step không trả 5 giá trị. Vòng train quản lý truncated riêng.

### 13.2. Các trường trong info

| Trường                              | Ý nghĩa                                                |
| ------------------------------------- | -------------------------------------------------------- |
| `slot`                              | Khe vừa xử lý, trước khi tăng t                    |
| `selected`                          | Tuple UE được chọn, đủ K phần tử                 |
| `transmitting`                      | Mảng ID UE thực sự truyền, không phải Boolean mask |
| `failed_selected`                   | Mảng ID UE được chọn nhưng thiếu pin              |
| `battery_before`, `battery_after` | Pin đầu và cuối khe                                  |
| `channel_gain_before`               | H đã dùng để tính reward                           |
| `rates_bps`                         | Vector N tốc độ; UE không truyền có giá trị 0    |
| `sum_rate_bps`                      | Tổng tốc độ, bằng reward                            |
| `harvested`                         | Năng lượng thu trong khe                              |
| `consumed`                          | Năng lượng thực sự tiêu thụ                       |
| `overflow`                          | Năng lượng bỏ do pin đầy                           |

Info phục vụ kiểm tra/log. Không dùng các giá trị tương lai khi chọn action. Kênh mới ở `env.channel_gain`; hiện không có `info["channel_gain_after"]`.

### 13.3. Thứ tự bên trong step

```text
kiểm tra action_id → tra nhóm UE → tạo scheduled
→ sao chép B_t,H_t
→ transmitting = scheduled AND (B_t >= E_tx)
→ tính SNR/tốc độ/reward từ H_t
→ lấy mẫu harvested
→ tính consumed,overflow,B_(t+1)
→ di chuyển UE và tính H_(t+1)
→ tăng t
→ trả observation mới,reward,False,info
```

Di chuyển trước rồi tính reward sẽ khiến reward ứng với kênh mà agent chưa quan sát khi chọn action.

## 14. Các hàm cần thiết kế cho huấn luyện

Các hàm dưới đây là **đề xuất bổ sung**, chưa phải các hàm đã tồn tại trong source:

| Hàm                                   | Input chính                      | Output/trách nhiệm                                                       |
| -------------------------------------- | --------------------------------- | -------------------------------------------------------------------------- |
| `initialize_history(obs,W)`          | Observation đầu, W              | Cửa sổ `(W,2N)` có padding                                            |
| `append_state(history,next_obs)`     | Cửa sổ và observation mới     | Cửa sổ dịch một bước                                                 |
| `LSTMDQN.forward(histories)`         | Tensor `(B,W,2N)`               | Q `(B,num_actions)`                                                      |
| `ReplayBuffer.add(...)`              | Transition                        | Lưu bản sao, bỏ mẫu cũ khi đầy                                      |
| `ReplayBuffer.sample(batch_size)`    | Số mẫu                          | Danh sách transition ngẫu nhiên                                         |
| `collate_batch(samples,device)`      | Danh sách mẫu                   | Tensor cùng device; history/reward float32, action int64, terminated bool |
| `epsilon_by_step(global_step)`       | Tổng bước tương tác         | Epsilon theo lịch                                                         |
| `select_action(history,epsilon,...)` | History, mạng và policy RNG     | Một action ID                                                             |
| `optimize_model(...)`                | Batch, hai mạng, optimizer,gamma | Tính TD/MSE, cập nhật online, trả loss                                 |
| `sync_target(online,target)`         | Hai mạng                         | Copy trọng số                                                            |
| `train(config)`                      | Cấu hình môi trường/học     | Chạy Ep/T, log và lưu checkpoint                                        |
| `evaluate(policy,seeds,horizon)`     | Chính sách cố định, seed     | Tốc độ trung bình, tỷ lệ thiếu pin, overflow...                     |

Collate cần giữ shape bằng stack; không flatten `(W,2N)` thành `(W*2N,)` trước LSTM.

Checkpoint nên có cả online/target network, optimizer, N/K/W, cách chuẩn hóa observation, reward scale, action mapping và bộ đếm. Muốn tiếp tục từ giữa episode thì lưu thêm trạng thái các RNG, replay, trạng thái môi trường hiện tại (pin/vị trí/t), history và vị trí episode/bước đang chạy. Nếu chỉ checkpoint tại ranh giới episode, cần ghi rõ quy ước reset khi tiếp tục.

### 14.1. Vòng train tổng thể

Đây là **giả mã Python**, không phải tệp chạy độc lập. `cfg` chứa cấu hình; online/target/optimizer/replay/policy RNG được khởi tạo một lần trước vòng lặp. Các hàm trợ giúp cần triển khai theo bảng trên.

```python
global_step = 0
update_count = 0

for episode in range(cfg.num_episodes):
    obs = env.reset(seed=cfg.seed if episode == 0 else None)
    history = initialize_history(obs, cfg.sequence_length)

    for t in range(cfg.episode_horizon):
        epsilon = epsilon_by_step(global_step)
        action = select_action(history, epsilon, online_net, policy_rng)

        next_obs, reward_bps, terminated, info = env.step(action)
        next_history = append_state(history, next_obs)
        truncated = (t + 1 == cfg.episode_horizon)

        reward_train = reward_bps / cfg.reward_scale
        replay.add(history, action, reward_train,
                   next_history, terminated)

        if len(replay) >= max(cfg.learning_starts, cfg.batch_size):
            samples = replay.sample(cfg.batch_size)
            batch = collate_batch(samples, cfg.device)
            loss = optimize_model(
                online_net, target_net, optimizer,
                *batch, gamma=cfg.gamma,
            )
            update_count += 1
            if update_count % cfg.target_update_interval == 0:
                sync_target(online_net, target_net)

        log_transition(reward_bps, epsilon, info)
        history = next_history
        global_step += 1

        if terminated or truncated:
            break
```

Batch theo thứ tự `histories,actions,rewards,next_histories,terminated`. `log_transition` là hàm bổ sung để theo dõi kết quả. Replay capacity cần ít nhất bằng `max(learning_starts,batch_size)` để điều kiện bắt đầu train đạt được.

Lưu transition cuối trước reset; chỉ truyền terminated vào TD target. Không xóa replay đầu episode. Đồng bộ target theo update_count; giảm epsilon theo global_step.

### 14.2. Cấu hình học khởi đầu

| Tham số                   |                         Giá trị minh họa | Căn cứ                                                 |
| -------------------------- | ------------------------------------------: | -------------------------------------------------------- |
| `hidden_size`            |                                         128 | Mục VI                                                  |
| `learning_rate`          |                                        1e-4 | Mục VI                                                  |
| `gamma`                  |                                        0.99 | Mục VI                                                  |
| `batch_size`             |                                          16 | Mục VI                                                  |
| `replay_capacity`        |                                     100.000 | Mục VI                                                  |
| `sequence_length`        |                                           8 | Đề xuất                                               |
| `num_episodes = Ep`      |                                          50 | Đề xuất                                               |
| `episode_horizon = T`    |                                       1.000 | Đề xuất                                               |
| `learning_starts`        |                                  1.000 mẫu | Đề xuất warm-up                                       |
| `target_update_interval` |                              500 cập nhật | Đề xuất                                               |
| `epsilon_start/end`      |                                  1.0 / 0.05 | Đề xuất                                               |
| `epsilon_decay_steps`    |                         20.000 tương tác | Đề xuất                                               |
| Optimizer                  |               Adam với learning rate trên | Lựa chọn triển khai; bài mô tả cập nhật gradient |
| `reward_scale`           | Hằng số dương theo cấu hình tốc độ | Phải ghi giá trị thực tế                            |

Trước khi chọn scale, chạy baseline ngắn để kiểm tra độ lớn reward. Không chọn scale thay đổi theo từng minibatch, vì Q của các mẫu cũ/mới sẽ không cùng nghĩa.

## 15. Kiểm chứng trước khi train dài

Thứ tự nên là **môi trường → shape/action → cập nhật DQN → đánh giá chính sách**.

### 15.1. Môi trường

- N=30,K=2: state `(60,)`, đúng 435 action.
- Mỗi action có đúng K UE khác nhau, ánh xạ đi/về nhất quán.
- Khoảng cách 100 m cho PL=90.5 dB,H≈8.91251×10⁻¹⁰.
- Pin nguyên và trong [0,C]; pin đầu bằng E_tx vẫn truyền được.
- UE thiếu pin có rate=0,consumed=0 dù thu được nhiều năng lượng trong khe.
- Nếu harvested=0, UE không được chọn không mất pin.
- Vector pin/overflow khớp ví dụ mục 8.4.
- Tổng rates_bps bằng reward; reward dùng channel_gain_before.
- Hai môi trường cùng seed và cùng chuỗi action cho cùng kết quả.

### 15.2. Replay và mạng

- History chỉ chứa hiện tại/quá khứ, đúng thứ tự UE và thời gian.
- Không nối chuỗi qua reset; sửa history hiện tại không sửa replay cũ.
- N=30,K=2,W=8: input `(16,8,60)`, Q `(16,435)`.
- Target mẫu terminal bằng reward; mẫu chỉ truncated vẫn bootstrap.
- Target không nhận gradient; online thay đổi sau cập nhật.
- Sau hard update, hai mạng có cùng trọng số.
- Không có NaN/Inf trong observation/reward/Q/target/loss.

### 15.3. Đánh giá chính sách

| Chính sách | Cách chọn                                                    |
| ------------ | -------------------------------------------------------------- |
| Random       | Ngẫu nhiên một tổ hợp K UE                                |
| Round-robin  | Xoay vòng chọn K UE khác nhau mỗi khe                      |
| LSTM-DQN     | Epsilon=0, chế độ đánh giá, không cập nhật trọng số |

So sánh trên cùng cấu hình/horizon và các seed kiểm thử. Dùng RNG riêng cho policy để action không làm đổi chuỗi ngoại cảnh của env. Dùng nhiều seed và báo cáo mean/std, không chỉ nhìn reward của chính lần train.

Ghi tốc độ thực bằng bit/s hoặc Mbit/s, số UE thực truyền, tỷ lệ chọn UE thiếu pin, pin trung bình và overflow. Mục VI làm trơn reward bằng moving average 200 bước; nên giữ dữ liệu gốc để không che dao động.

Loss giảm chưa đủ chứng minh tốt hơn baseline. Mặc định lambda=10 cho mọi UE,N=30,K=2,E_tx=10 có thể làm pin thường đầy; khi đó đánh đổi năng lượng không rõ. Muốn khảo sát vai trò pin, thử lambda thấp hơn/khác nhau và ghi đó là cấu hình thí nghiệm tự chọn.

## 16. Những giả định cần công bố

Bài và code chưa đủ để suy ra duy nhất một bản tái lập. Khi báo cáo, ghi rõ:

| Vấn đề     | Cách dùng trong hướng dẫn                                                                      |
| ------------- | --------------------------------------------------------------------------------------------------- |
| Path loss     | log10(d_km), H là power gain; chưa có fading/shadowing                                           |
| Di chuyển    | BS ở tâm, UE đều ban đầu; hướng độc lập mỗi khe, phản xạ biên                        |
| Pin           | Đơn vị năng lượng rời rạc, tách E_tx khỏi P watt                                          |
| Pin đầu     | Mặc định đầy; đổi bằng initial_battery                                                      |
| Lambda/nhiễu | Phải chọn/công bố, bài chưa cho đủ giá trị                                                |
| F             | Code dùng F trên mỗi UE như (7); chia tổng băng thông là lựa chọn khác                   |
| State         | [H,B] theo bài, chuẩn hóa thành [-PL/200,B/C]                                                   |
| LSTM/replay   | Cửa sổ W, padding đầu episode, reset hidden theo cửa sổ                                       |
| Activation    | Q head tuyến tính, khác mô tả FC tanh                                                          |
| Ep/terminal   | Ep là số episode, T là horizon; không dùng t+1=Ep                                              |
| Target        | Copy online ban đầu, hard update theo chu kỳ công bố                                           |
| Gradient      | Autodiff MSE, tránh sai dấu/hệ số trong (13)                                                    |
| K lớn        | Liệt kê toàn bộ tổ hợp có giới hạn; N=30,K=15 không thực tế với thiết kế đơn giản |

## 17. Tài liệu đối chiếu

- [Bài RL-MAC gốc](../../rl-mac.pdf): II-A trang 3 cho UE/pin và (1)–(2); (7) trang 4 cho reward; III/Hình 3 trang 5 cho state/action/LSTM/replay; Algorithm 1 và (12)–(13) trang 6; VI trang 9 cho mô phỏng.
- [Bản dịch tiếng Việt](../../rl-mac-vi.pdf), [mã LaTeX](../../rl-mac-vi.tex): hỗ trợ đọc; đối chiếu bản gốc ở chỗ ký hiệu chưa nhất quán.
- [Môi trường hiện có](env-astra.py), [hằng số file riêng](env.py): hai nguồn cấu hình khác nhau tại thời điểm viết.
- [ETSI TR 136 942, mục 4.5.2](https://www.etsi.org/deliver/etsi_tr/136900_136999/136942/18.00.00_60/tr_136942v180000p.pdf): cơ số log, đơn vị khoảng cách và giới hạn mô hình path loss.
- [PyTorch LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html): API/kích thước tensor cho ví dụ mạng.

Các đoạn mã phục vụ hướng dẫn thiết kế. Tài liệu không tự bổ sung model.py/train.py hoặc kết quả huấn luyện vào dự án.
