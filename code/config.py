N = 30 # số UE
K = 3 # số kênh truyền
BATTERY_CAPACITY = 100 # dung lượng pin, tính bằng đơn vị năng lượng
AREA_SIZE_M = 500  # cạnh vùng mô phỏng hình vuông - mét
TX_ENERGY_UNITS = 2 # năng lượng tiêu hao mỗi lần truyền, cùng đơn vị với pin
TX_POWER_W = 0.01 # công suất phát - Watt (10 dBm)
BW = 5*10**6 # băng thông - Hz
noise_power_watt = 10**(-13) # công suất nhiễu
harvest_rates = 10 # tốc độ Poisson thu hoạch của từng UE
seed = 42 # seed để tái lập mô phỏng

min_distance_m = 35 # khoảng cách tối thiểu ue - bs 
UE_SPEED_M_S = 1 # tốc độ di chuyển trong 1 timeslot của ue m/s
