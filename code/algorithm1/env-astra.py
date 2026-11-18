"""Môi trường NumPy cho Thuật toán 1 RL-MAC (không phụ thuộc Gym).

API:
    obs = env.reset(seed=42)
    next_obs, reward, terminated, info = env.step(action_id)

obs = [H_1, ..., H_N, B_1, ..., B_N], shape (2*N,).
Reward là tổng tốc độ, đơn vị bit/s; không tự chuẩn hóa reward.
Năng lượng thu hoạch trong khe t chỉ dùng từ khe t+1.

Các mặc định N, K, pin, công suất, băng thông, nhiễu và harvest_rates
giữ theo file cấu hình ban đầu của người dùng, không phải bộ tham số
tái lập kết quả bài báo. Đặc biệt noise_power_watt=1 làm SNR rất nhỏ.

Giả định bổ sung: BS ở giữa vùng vuông; mỗi khe UE chọn hướng độc lập,
di chuyển với tốc độ cố định và phản xạ tại biên. Kênh chỉ có path loss,
không có fading/shadowing. Dùng PL=128.1+37.6*log10(d_km), với khoảng
cách tối thiểu cấu hình được. Pin ban đầu đầy. Mỗi sự kiện Poisson cho
một đơn vị năng lượng. tx_energy_units và tx_power_watt là hai cấu hình
riêng; nếu mô phỏng vật lý, phải chọn đơn vị năng lượng phù hợp P*dt.

Đây là bài toán liên tục: terminated luôn False. Giới hạn số bước do
train.py quản lý; không bỏ bootstrap chỉ vì đạt giới hạn thời gian.
"""

from itertools import combinations
from math import comb
from numbers import Integral

import numpy as np


# Giữ cấu hình sẵn có của người dùng.
N = 30
K = 2
battery_capacity = 100
tx_energy_units = 10
tx_power_watt = 10
bandwidth_hz = 100
noise_power_watt = 1
harvest_rates = 10
seed = 42


class RLMACEnv:
    """Lập lịch đúng K UE trong N UE, với pin và kênh quan sát đầy đủ.

    normalize_obs=False trả về state vật lý. Khi True, độ lợi kênh được
    biểu diễn bằng -PL/200 và pin bằng B/C. Đây là phép đổi thang cố định,
    không dùng dữ liệu tương lai. Lịch sử LSTM được ghép bên ngoài env.
    """

    def __init__(
        self,
        N=N,
        K=K,
        battery_capacity=battery_capacity,
        tx_energy_units=tx_energy_units,
        tx_power_watt=tx_power_watt,
        bandwidth_hz=bandwidth_hz,
        noise_power_watt=noise_power_watt,
        harvest_rates=harvest_rates,
        seed=seed,
        *,
        area_side_m=500.0,
        speed_m_s=1.0,
        slot_duration_s=1.0,
        min_distance_m=1.0,
        normalize_obs=False,
        max_actions=1_000_000,
    ):
        for name, value in (("N", N), ("K", K),
                            ("battery_capacity", battery_capacity),
                            ("tx_energy_units", tx_energy_units),
                            ("max_actions", max_actions)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} phải là số nguyên dương")
        if K > N:
            raise ValueError("K không được lớn hơn N")
        if tx_energy_units > battery_capacity:
            raise ValueError("Pin phải chứa đủ năng lượng cho ít nhất một lần truyền")

        self.N, self.K = int(N), int(K)
        self.battery_capacity = int(battery_capacity)
        self.tx_energy_units = int(tx_energy_units)
        for name, value in (
            ("tx_power_watt", tx_power_watt), ("bandwidth_hz", bandwidth_hz),
            ("noise_power_watt", noise_power_watt), ("area_side_m", area_side_m),
            ("slot_duration_s", slot_duration_s), ("min_distance_m", min_distance_m),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} phải hữu hạn và dương")
            setattr(self, name, float(value))
        if not np.isfinite(speed_m_s) or speed_m_s < 0:
            raise ValueError("speed_m_s phải hữu hạn và không âm")
        self.speed_m_s = float(speed_m_s)
        self.normalize_obs = bool(normalize_obs)

        rates = np.asarray(harvest_rates, dtype=np.float64)
        if rates.ndim == 0:
            rates = np.full(self.N, rates.item())
        if rates.shape != (self.N,) or not np.all(np.isfinite(rates)) or np.any(rates < 0):
            raise ValueError("harvest_rates phải là số hoặc vector N phần tử không âm, hữu hạn")
        self.harvest_rates = rates.copy()  # Số sự kiện trung bình mỗi khe.

        self.num_actions = comb(self.N, self.K)
        if self.num_actions > max_actions:
            raise ValueError(f"Có {self.num_actions} actions, vượt max_actions={max_actions}")
        self.actions = tuple(combinations(range(self.N), self.K))
        self._action_ids = {action: i for i, action in enumerate(self.actions)}
        self.observation_shape = (2 * self.N,)
        self.bs_position = np.full(2, self.area_side_m / 2)
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, seed=None, *, initial_battery=None, positions=None):
        """Khởi tạo episode. seed=None tiếp tục RNG, không lặp lại cùng quỹ đạo.

        initial_battery: một số nguyên hoặc vector N số nguyên trong [0,C].
        positions: tùy chọn mảng (N,2), đơn vị mét, nằm trong vùng mô phỏng.
        """
        battery = np.asarray(
            self.battery_capacity if initial_battery is None else initial_battery,
            dtype=np.float64,
        )
        if battery.ndim == 0:
            battery = np.full(self.N, battery.item())
        if (battery.shape != (self.N,) or not np.all(np.isfinite(battery))
                or np.any(battery < 0) or np.any(battery > self.battery_capacity)
                or np.any(battery != np.floor(battery))):
            raise ValueError("initial_battery phải là số nguyên hoặc vector N số nguyên trong [0,C]")
        if positions is not None:
            positions = np.asarray(positions, dtype=np.float64)
            if (positions.shape != (self.N, 2) or not np.all(np.isfinite(positions))
                    or np.any(positions < 0) or np.any(positions > self.area_side_m)):
                raise ValueError("positions phải có shape (N,2) và nằm trong vùng mô phỏng")
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.battery = battery.astype(np.int64)
        self.positions = (
            self.rng.uniform(0, self.area_side_m, size=(self.N, 2))
            if positions is None else positions.copy()
        )
        self.t = 0
        self._update_channel()
        return self._get_obs()

    def _get_obs(self):
        if self.normalize_obs:
            return np.concatenate((-self.path_loss_db / 200.0,
                                   self.battery / self.battery_capacity)).astype(np.float32)
        return np.concatenate((self.channel_gain, self.battery)).copy()

    def _update_channel(self):
        distance_m = np.linalg.norm(self.positions - self.bs_position, axis=1)
        distance_km = np.maximum(distance_m, self.min_distance_m) / 1000.0
        self.path_loss_db = 128.1 + 37.6 * np.log10(distance_km)
        self.channel_gain = 10.0 ** (-self.path_loss_db / 10.0)

    def _advance_channel(self):
        angles = self.rng.uniform(0, 2 * np.pi, size=self.N)
        displacement = self.speed_m_s * self.slot_duration_s * np.column_stack(
            (np.cos(angles), np.sin(angles))
        )
        # Phản xạ hoạt động cả khi bước di chuyển dài hơn cạnh vùng.
        wrapped = np.mod(self.positions + displacement, 2 * self.area_side_m)
        self.positions = np.where(
            wrapped <= self.area_side_m, wrapped, 2 * self.area_side_m - wrapped
        )
        self._update_channel()

    def _sample_harvest(self):
        return self.rng.poisson(self.harvest_rates)

    def action_id(self, users):
        """Đổi tập chỉ số UE (đánh số từ 0) thành action_id."""
        users = tuple(users)
        if any(isinstance(i, bool) or not isinstance(i, Integral) for i in users):
            raise ValueError("Chỉ số UE phải là số nguyên")
        key = tuple(sorted(users))
        if key not in self._action_ids:
            raise ValueError("Phải chọn đúng K UE khác nhau, có chỉ số trong [0,N)")
        return self._action_ids[key]

    def sample_action(self):
        return int(self.rng.integers(self.num_actions))

    def step(self, action_id):
        """Thực thi một khe; info tách rõ dữ liệu đầu khe và cuối khe."""
        if (isinstance(action_id, bool) or not isinstance(action_id, Integral)
                or not 0 <= action_id < self.num_actions):
            raise ValueError(f"action_id phải là số nguyên trong [0,{self.num_actions})")
        selected = self.actions[action_id]
        scheduled = np.zeros(self.N, dtype=bool)
        scheduled[list(selected)] = True
        battery_before = self.battery.copy()
        channel_before = self.channel_gain.copy()
        transmitting = scheduled & (battery_before >= self.tx_energy_units)

        snr = self.tx_power_watt * channel_before / self.noise_power_watt
        # log1p chính xác hơn log2(1+snr) khi SNR rất nhỏ.
        available_rates = self.bandwidth_hz * np.log1p(snr) / np.log(2.0)
        actual_rates = np.where(transmitting, available_rates, 0.0)
        reward = float(actual_rates.sum())

        harvested = self._sample_harvest()
        consumed = transmitting.astype(np.int64) * self.tx_energy_units
        uncapped = battery_before - consumed + harvested
        overflow = np.maximum(uncapped - self.battery_capacity, 0)
        self.battery = np.minimum(self.battery_capacity, uncapped)
        slot = self.t
        self._advance_channel()
        self.t += 1

        info = {
            "slot": slot,
            "selected": selected,
            "transmitting": np.flatnonzero(transmitting),
            "failed_selected": np.flatnonzero(scheduled & ~transmitting),
            "battery_before": battery_before,
            "battery_after": self.battery.copy(),
            "channel_gain_before": channel_before,
            "rates_bps": actual_rates,
            "sum_rate_bps": reward,
            "harvested": harvested.copy(),
            "consumed": consumed,
            "overflow": overflow,
        }
        return self._get_obs(), reward, False, info


if __name__ == "__main__":
    env = RLMACEnv()
    obs = env.reset(seed=42)
    # RNG riêng cho policy để việc chọn action không đổi chuỗi ngẫu nhiên môi trường.
    policy_rng = np.random.default_rng(123)
    print(f"State shape: {obs.shape}; actions: {env.num_actions}")
    for _ in range(5):
        action = int(policy_rng.integers(env.num_actions))
        obs, reward, terminated, info = env.step(action)
        print(f"t={info['slot']} UE={info['selected']} "
              f"rate={reward:.6g} bit/s pin={info['battery_after'][:5]}...")

