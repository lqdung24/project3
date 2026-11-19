import numpy as np
from numpy.typing import NDArray

from . import config


class WirelessEnv:
    def __init__(
        self,
        num_ues: int = config.N,
        battery_capacity: int = config.BATTERY_CAPACITY,
        seed: int = config.seed,
    ):
        # bộ sinh số ngẫu nhiên
        self.rng = np.random.default_rng(seed)

        self.t = 0
        self.num_ues = num_ues
        self.num_channels = config.K
        self.battery_capacity = battery_capacity
        self.tx_energy_units = config.TX_ENERGY_UNITS
        self.tx_power_w = config.TX_POWER_W
        self.bw = config.BW
        self.noise_power_w = config.noise_power_watt
        self.harvesting_lam = self.rng.uniform(
            0.3, 1.0,
            size=self.num_ues
        )
        self.reset()

    @property
    def z(self) -> NDArray[np.bool_]:
        """Trạng thái đủ năng lượng truyền của từng UE tại thời điểm hiện tại."""
        return self.battery >= self.tx_energy_units

    def reset(
        self, *, seed: int | None = None
    ) -> dict[str, NDArray[np.float64] | NDArray[np.float32]]:
        """Start a new episode and return independent channel/battery arrays."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.t = 0
        self.battery = np.full(
            self.num_ues,
            self.battery_capacity,
            dtype=np.float32,
        )

        self.init_ues_position()
        self.cpg = self.pathloss_to_cpg(self.distance_m)

        return {
            "cpg": self.cpg.copy(),
            "battery": self.battery.copy(),
        }

        # pathloss

    def pathloss_db(self, distance_m: NDArray[np.float64]) -> NDArray[np.float64]:
        if np.any(~np.isfinite(distance_m)) or np.any(distance_m <= 0):
            raise ValueError("Khoảng cách phải hữu hạn và lớn hơn 0.")
        return 128.1 + 37.6 * np.log10(distance_m / 1000)

    def pathloss_to_cpg(self, distance_m: NDArray[np.float64]) -> NDArray[np.float64]:
        return 10 ** (-self.pathloss_db(distance_m) / 10)

    def init_ues_position(self):
        # Phân phối đều trong vùng vuông, loại vị trí quá gần BS ở gốc.
        min_distance_m = config.min_distance_m
        half_side = config.AREA_SIZE_M / 2

        positions = self.rng.uniform(-half_side, half_side, size=(self.num_ues, 2))

        distances = np.linalg.norm(positions, axis=1)
        mask = distances < min_distance_m

        while np.any(mask):
            positions[mask] = self.rng.uniform(
                -half_side, half_side, size=(np.sum(mask), 2)
            )
            distances = np.linalg.norm(positions, axis=1)
            mask = distances < min_distance_m

        self.ue_positions = positions
        self.distance_m = distances

    
    
    def move_ues(self):
        # Random direction for each UE
        angles = self.rng.uniform(
            0, 2 * np.pi, size=self.num_ues
        )
    
        step = config.UE_SPEED_M_S
    
        displacement = step * np.column_stack((
            np.cos(angles),
            np.sin(angles)
        ))
    
        # Check minimum distance to BS (at origin)
        new_positions = self.ue_positions + displacement
    
        too_close = (
            np.linalg.norm(new_positions, axis=1)
            < config.min_distance_m
        )
    
        # Reverse direction if too close to BS
        displacement[too_close] *= -1
    
        # Update UE positions
        self.ue_positions += displacement
    
        # Reflecting outer boundary
        half_size = config.AREA_SIZE_M / 2
    
        self.ue_positions = np.where(
            self.ue_positions > half_size,
            2 * half_size - self.ue_positions,
            self.ue_positions,
        )
    
        self.ue_positions = np.where(
            self.ue_positions < -half_size,
            -2 * half_size - self.ue_positions,
            self.ue_positions,
        )
    
        # Update distances to BS
        self.distance_m = np.linalg.norm(
            self.ue_positions, axis=1
        )

    def get_observation(self):
        return {
            "cpg": self.cpg.copy(),
            "battery": self.battery.copy(),
        }

    def energy_harvesting(self):
        harvested = self.rng.poisson(
            lam=self.harvesting_lam
        )
    
        return harvested

    def compute_reward(self, selected_ues):
        # mảng idx các ue được chọn
        selected = np.asarray(selected_ues, dtype=np.intp)
    
        snr = (
            config.TX_POWER_W * self.cpg[selected]
            / config.noise_power_watt
        )
    
        rates = self.bw / config.K * np.log1p(snr) / np.log(2.0)
    
        return float(np.sum(self.z[selected] * rates))

    def check_selected_ues(self, selected_ues):
        selected = np.asarray(selected_ues, dtype=object)
        if selected.ndim != 1:
            raise ValueError("selected_ues phải là mảng một chiều.")
        if selected.size != self.num_channels:
            raise ValueError(f"Phải chọn đúng {self.num_channels} UE.")
        if any(
            isinstance(index, (bool, np.bool_))selected
            or not isinstance(index, (int, np.integer))
            for index in selected
        ):
            raise ValueError("Chỉ số UE phải là số nguyên, không phải boolean.")
        if any(index < 0 or index >= self.num_ues for index in selected):
            raise ValueError(f"Chỉ số UE phải nằm trong [0, {self.num_ues}).")
        selected = selected.astype(np.intp)
        if np.unique(selected).size != selected.size:
            raise ValueError("Không được chọn trùng UE.")

        return selected
        
    def step(self, selected_ues):
        selected = self.check_selected_ues(selected_ues)
        
        reward = self.compute_reward(selected)
    
        # Chỉ UE đủ năng lượng mới truyền và bị trừ pin.
        transmitting = selected[self.z[selected]]
        self.battery[transmitting] -= self.tx_energy_units
    
        harvested = self.energy_harvesting()
        
        self.battery = np.minimum(
            self.battery + harvested,
            self.battery_capacity,
        ).astype(np.float32)
    
        # Trạng thái kênh cho slot tiếp theo.
        self.move_ues()
        self.cpg = self.pathloss_to_cpg(self.distance_m)
    
        self.t += 1
    
        return self.get_observation(), reward
