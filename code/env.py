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
        self.num_ues = num_ues
        self.num_channels = config.K
        self.battery_capacity = battery_capacity
        self.tx_energy_units = config.TX_ENERGY_UNITS
        self.tx_power_w = config.TX_POWER_W
        self.bw = config.BW
        self.noise_power_w = config.noise_power_watt

        # bộ sinh số ngẫu nhiên
        self.rng = np.random.default_rng(seed)

        self.reset()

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
        return 128.1 + 37.6 * np.log10(distance_m / 1000)

    def pathloss_to_cpg(self, distance_m: NDArray[np.float64]) -> NDArray[np.float64]:
        return 10 ** (-self.pathloss_db(distance_m) / 10)

    def init_ues_position(self):
        # Phân phối đều trong vùng vuông, loại vị trí quá gần BS ở gốc.
        min_distance_m = config.min_distance_m
        half_side = config.AREA_SIDE_M / 2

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
        # Random movement
        self.ue_positions += self.rng.uniform(
            -config.UE_SPEED_M_S, config.UE_SPEED_M_S, size=(self.num_ues, 2)
        )

        # Reflecting boundary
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
        self.distance_m = np.linalg.norm(self.ue_positions, axis=1)

    def get_observation(self):
        return {
            "cpg": self.cpg.copy(),
            "battery": self.battery.copy(),
        }

    
