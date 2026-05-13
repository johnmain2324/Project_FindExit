# Changelog - Smart Evacuation System

## ✅ Các tính năng đã thêm:

### 1. **Nút SAVE MAP**
- Lưu bản đồ với timestamp tự động: `map_YYYYMMDD_HHMMSS.json`
- Lưu vào thư mục: `smart_evacuation/data/maps/`
- Hiệu ứng hover (đổi màu khi di chuột)
- Feedback khi nhấn (viền xanh lá trong 1 giây)
- Thông báo "Map Saved!" ở góc màn hình

### 2. **Nút LOAD MAP**
- Mở dialog hiển thị danh sách tất cả map đã lưu
- Hiển thị thông tin: tên file, thời gian lưu, kích thước, số tường, số lửa
- Sắp xếp theo thời gian (mới nhất trước)
- Double-click hoặc nút "Load Selected" để load
- Thông báo "Map Loaded!" khi load thành công

### 3. **Auto-load khi khởi động**
- Tự động tải map mới nhất khi mở chương trình
- Khôi phục đầy đủ: vị trí start, exit, thuật toán, lửa, tường
- Thuật toán tìm đường hoạt động ngay lập tức

## 🔧 Code đã được tối ưu:

### Trước khi tối ưu:
```python
# Code trùng lặp 3 lần (auto-load, load_map, reset)
loaded_data = engine.load_map(path)
if loaded_data:
    start_pos = loaded_data.get("start", start_pos)
    exit_pos = loaded_data.get("exit", exit_pos)
    algorithm = loaded_data.get("algorithm", algorithm)
    fire_count = loaded_data.get("fire_count", 0)
    
    engine.reset()
    for r in range(ROWS):
        for c in range(COLS):
            state = engine.matrix[r][c]
            if state == 1:
                engine.add_obstacle(r, c)
            elif state == 3:
                engine.set_fire(r, c)
    
    current_path = recalc(engine, start_pos, exit_pos, algorithm)
```

### Sau khi tối ưu:
```python
# Tạo helper function - gọi 1 dòng
start_pos, exit_pos, algorithm, fire_count, current_path = load_map_into_engine(
    engine, loaded_data, start_pos, exit_pos, algorithm, fire_count
)
```

### Các cải tiến khác:
- Rút gọn các dòng code dài thành 1 dòng
- Loại bỏ comment thừa
- Gộp các biến assignment
- Giảm từ ~450 dòng xuống ~380 dòng (giảm 15%)

## 📁 Cấu trúc file:

```
smart_evacuation/
├── data/
│   ├── maps/                    # ← Thư mục chứa các map đã lưu
│   │   ├── map_20260418_192807.json
│   │   ├── map_20260418_193015.json
│   │   └── ...
│   ├── ban-ve-nha-27.jpg       # Blueprint mặc định
│   └── building.json
├── engine/
│   └── graph_manager.py         # ✅ Đã thêm save_to_file(), load_from_file()
├── ui/
│   └── dashboard.py             # ✅ Đã thêm nút SAVE MAP, LOAD MAP
└── main.py                      # ✅ Đã tối ưu, thêm dialog, auto-load
```

## 🎯 Cách sử dụng:

1. **Vẽ bản đồ** → Đặt tường, lửa, vị trí, exit
2. **Nhấn "SAVE MAP"** → Map được lưu với timestamp
3. **Nhấn "LOAD MAP"** → Chọn map từ danh sách
4. **Khởi động lại** → Map mới nhất tự động load

## 🐛 Lưu ý:

- Tất cả map được lưu trong `data/maps/`
- Mỗi map có tên duy nhất với timestamp
- Dialog hiển thị thông tin chi tiết của từng map
- Thuật toán A*/Dijkstra hoạt động bình thường sau khi load
