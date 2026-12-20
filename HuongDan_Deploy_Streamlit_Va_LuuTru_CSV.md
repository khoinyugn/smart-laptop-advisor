# HƯỚNG DẪN QUY TRÌNH DEPLOY WEB APP STREAMLIT & LƯU TRỮ DỮ LIỆU CSV
*(Tài liệu hướng dẫn cho học viên lớp [TL-CSA07] — Chặng 6: Đóng gói sản phẩm cuối khóa)*

---

## 1. Tổng quan quy trình 5 bước

```mermaid
flowchart LR
    A["1. Chuẩn bị file\n(app.py, CSV, requirements.txt)"] --> B["2. Chạy thử trên máy\n(streamlit run app.py)"]
    B --> C["3. Đưa dự án lên GitHub\n(Repository Public)"]
    C --> D["4. Kết nối Streamlit Cloud\n(share.streamlit.io)"]
    D --> E["5. Nhận link Web App\n& kiểm tra trước khi thuyết trình"]
```

---

## 2. Cách lưu trữ file dữ liệu CSV (Rất quan trọng!)

Trước khi đẩy dự án lên mạng, học viên cần kiểm tra **dung lượng file `.csv`** của mình để chọn cách lưu phù hợp:

### Cách 1: Lưu trực tiếp trên GitHub *(Khuyên dùng cho file < 25 MB)*
> Phù hợp với hầu hết các bài trong lớp (`Walmart_Sales.csv`, `energy_consumption.csv`, `global_unemployment_data.csv`, `Air_Quality_Data_2012_2024.csv`, `games.csv`).

- Đặt file `.csv` vào thư mục `data/` trong dự án.
- Khi đọc file trong `app.py`, dùng **đường dẫn tương đối** (tuyệt đối **không** dùng đường dẫn kiểu `C:\Users\...` hay `/content/drive/...` vì lên web sẽ báo lỗi không tìm thấy file):

```python
import os
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "ten_file_cua_ban.csv")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()
```

### Cách 2: Làm gọn & nén file trước khi đẩy lên GitHub *(Bắt buộc nếu file > 50 MB)*
> Áp dụng cho bộ dữ liệu rất lớn (ví dụ file tiểu hành tinh ~456 MB — GitHub **chặn file > 100 MB** và Streamlit Cloud miễn phí chỉ có **1 GB RAM**).

Trong file Notebook (`.ipynb`), sau khi làm sạch xong, học viên xuất ra 1 file gọn nhẹ bằng 1 trong 2 cách:
- **Xuất file CSV đã lọc gọn** (chỉ giữ 10–15 cột cần dùng và các dòng hợp lệ):
  ```python
  df_clean.to_csv("data_clean.csv", index=False)
  ```
- **Xuất dạng nén `.csv.gz` hoặc `.parquet`** (giảm 70%–85% dung lượng, `pandas` đọc trực tiếp không cần giải nén):
  ```python
  # Cách A: Nén GZIP (cực đơn giản)
  df_clean.to_csv("data_clean.csv.gz", index=False, compression="gzip")
  # Trong app.py đọc bình thường:
  df = pd.read_csv("data/data_clean.csv.gz")

  # Cách B: Lưu Parquet (siêu nhẹ và đọc nhanh gấp 5–10 lần, cần thêm pyarrow vào requirements.txt)
  df_clean.to_parquet("data_clean.parquet", index=False)
  # Trong app.py:
  df = pd.read_parquet("data/data_clean.parquet")
  ```

### Cách 3: Lưu file CSV trên Google Drive / GitHub Releases *(Nếu vẫn cần giữ file lớn bên ngoài)*
1. Upload file `.csv` lên Google Drive → chuột phải chọn **Chia sẻ (Share)** → đổi thành **Bất kỳ ai có đường liên kết (Anyone with the link) – Người xem (Viewer)**.
2. Copy **FILE_ID** trong link Drive (`https://drive.google.com/file/d/<FILE_ID>/view`).
3. Thêm `gdown` vào `requirements.txt` và tải tự động 1 lần trong `app.py`:
   ```python
   import os
   import gdown
   import pandas as pd
   import streamlit as st

   @st.cache_data
   def load_data_from_drive():
       output = "data_downloaded.csv"
       if not os.path.exists(output):
           file_id = "DIEN_FILE_ID_CUA_BAN_VAO_DAY"
           url = f"https://drive.google.com/uc?id={file_id}"
           gdown.download(url, output, quiet=False)
       return pd.read_csv(output)

   df = load_data_from_drive()
   ```

> [!TIP]
> Luôn gắn `@st.cache_data` ngay phía trên hàm `load_data()` để Streamlit chỉ đọc file CSV **1 lần duy nhất** thay vì đọc lại mỗi khi người dùng bấm nút hoặc kéo thanh trượt.

---

## 3. Chuẩn bị cấu trúc thư mục dự án

Tạo một thư mục riêng trên máy (ví dụ `spck-ten-cua-ban/`) gồm đúng 3 thành phần sau:

```text
spck-ten-cua-ban/
├── app.py                  # File code giao diện Web Streamlit chính
├── requirements.txt        # Danh sách thư viện Python cần cài trên server
└── data/
    └── ten_file_data.csv   # File dữ liệu đã làm sạch (hoặc .csv.gz)
```

### Nội dung file `requirements.txt` chuẩn
Tạo file văn bản tên đúng chính xác là **`requirements.txt`** và dán các thư viện bài của bạn có sử dụng:

```text
streamlit
pandas
numpy
matplotlib
scikit-learn
```
*(Nếu dùng thêm `seaborn`, `plotly`, `pyarrow`, hoặc `gdown` thì viết thêm mỗi thư viện 1 dòng).*

---

## 4. Khung code mẫu `app.py` (đi đúng Flow thuyết trình)

Học viên chuyển các phần phân tích hay nhất từ file `.ipynb` sang `app.py` theo bố cục 3 tab gọn gàng:

```python
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

st.set_page_config(page_title="Sản phẩm cuối khóa", layout="wide")

# 1. Đọc dữ liệu có cache
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "ten_file_data.csv")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

# Tiêu đề & Story
st.title("TÊN ĐỀ TÀI SẢN PHẨM CUỐI KHÓA")
st.write("Giới thiệu ngắn gọn câu chuyện thực tiễn và mục tiêu nghiên cứu của dự án.")

# Chia 3 tab theo đúng mạch thuyết trình
tab1, tab2, tab3 = st.tabs([
    "1. Tổng quan & Dữ liệu",
    "2. Biểu đồ & Nhận xét",
    "3. Mô hình dự đoán"
])

with tab1:
    col1, col2 = st.columns(2)
    col1.metric("Tổng số dòng dữ liệu", f"{len(df):,}")
    col2.metric("Số cột thông tin", df.shape[1])
    st.dataframe(df.head(10), use_container_width=True)

with tab2:
    st.subheader("Biểu đồ phân tích chính")
    fig, ax = plt.subplots(figsize=(8, 4))
    # Ví dụ vẽ biểu đồ bằng matplotlib (LUÔN truyền fig vào st.pyplot(fig))
    ax.hist(df.select_dtypes(include="number").iloc[:, 0].dropna(), bins=25, edgecolor="black")
    ax.set_title("Tiêu đề biểu đồ")
    st.pyplot(fig)
    st.info("Nhận xét: Viết 2–3 câu rút ra insight quan trọng từ biểu đồ trên.")

with tab3:
    st.subheader("Dự đoán bằng Hồi quy tuyến tính")
    # Huấn luyện mô hình & cho người dùng nhập số liệu thử nghiệm (st.number_input / st.slider)
    st.write("Hiển thị chỉ số đánh giá R2, RMSE và form nhập thông số để dự đoán trực tiếp.")
```

> [!IMPORTANT]
> Khi vẽ biểu đồ bằng `matplotlib` trên Streamlit, **không dùng `plt.show()`** mà hãy tạo `fig, ax = plt.subplots()` rồi hiển thị bằng **`st.pyplot(fig)`**.

---

## 5. Chạy thử trên máy cá nhân trước khi Deploy

Mở Terminal (VS Code / Command Prompt) tại thư mục dự án và chạy:

```bash
pip install -r requirements.txt
streamlit run app.py
```

- Trình duyệt sẽ tự mở tại địa chỉ `http://localhost:8501`.
- Kiểm tra kỹ: dữ liệu hiện đủ, biểu đồ không bị vỡ chữ, bấm thử các nút/thanh trượt dự đoán không báo lỗi đỏ.

---

## 6. Đưa dự án lên GitHub

1. Đăng nhập vào [github.com](https://github.com) → bấm nút **New** (góc trên bên phải) để tạo Repository mới.
2. Đặt tên kho (ví dụ `spck-walmart-sales`), chọn chế độ **Public**, rồi bấm **Create repository**.
3. **Cách đơn giản nhất (không cần gõ lệnh Git):**
   - Bấm vào dòng chữ **uploading an existing file**.
   - Kéo thả toàn bộ file `app.py`, `requirements.txt` và thư mục `data/` vào khung tải lên.
   - Bấm **Commit changes** để lưu lại.
4. *(Cách dùng lệnh Git nếu đã cài Git trên máy):*
   ```bash
   git init
   git add .
   git commit -m "First commit - Streamlit app"
   git branch -M main
   git remote add origin https://github.com/<ten-github>/<ten-repo>.git
   git push -u origin main
   ```

---

## 7. Deploy miễn phí lên Streamlit Community Cloud

1. Truy cập [share.streamlit.io](https://share.streamlit.io) → bấm **Sign in** và đăng nhập bằng chính tài khoản **GitHub** vừa tạo.
2. Bấm nút **Create app** (hoặc **New app**).
3. Chọn **Yup, I have an app** (Deploy a public app from GitHub) và điền 3 thông tin:
   - **Repository:** chọn `<ten-github>/<ten-repo>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. *(Tùy chọn)* Đổi tên link web dễ nhớ ở mục **App URL** (ví dụ `spck-giabao-chess.streamlit.app`).
5. Bấm **Deploy!** và chờ khoảng 1–3 phút để hệ thống tự cài thư viện trong `requirements.txt` và khởi chạy web.
6. Khi web chạy thành công, copy đường link `https://....streamlit.app` nộp vào bảng `Project management` của lớp!

> [!TIP]
> Sau khi đã deploy, mỗi khi bạn muốn sửa code hay cập nhật biểu đồ, chỉ cần **cập nhật lại file `app.py` trên GitHub** — Streamlit Cloud sẽ **tự động cập nhật web sau 30 giây**, không cần deploy lại từ đầu!

---

## 8. Bảng xử lý 6 lỗi thường gặp khi học sinh Deploy

| Lỗi gặp phải | Nguyên nhân | Cách sửa nhanh |
| :--- | :--- | :--- |
| `ModuleNotFoundError: No module named '...'` | Quên khai báo thư viện trong `requirements.txt` | Thêm tên thư viện thiếu vào `requirements.txt` trên GitHub |
| `FileNotFoundError: ...csv` | Dùng đường dẫn ổ đĩa máy tính (`C:\...`) hoặc viết sai hoa/thường tên file | Dùng `os.path.join(BASE_DIR, "data", "ten_file.csv")` và kiểm tra đúng chính tả hoa/thường |
| Không upload được CSV lên GitHub | File CSV nặng hơn 100 MB (hoặc > 25 MB khi upload qua web) | Lọc gọn dữ liệu & nén `.csv.gz` / `.parquet` (Cách 2) hoặc để trên Google Drive dùng `gdown` (Cách 3) |
| Biểu đồ không hiện trên web | Dùng `plt.show()` thay vì `st.pyplot(fig)` | Đổi sang `fig, ax = plt.subplots()` và gọi `st.pyplot(fig)` |
| Web bị treo / báo hết RAM (`Oh no...`) | Đọc file quá lớn hoặc thiếu `@st.cache_data` | Giảm dung lượng file CSV xuống < 20 MB và thêm `@st.cache_data` cho hàm đọc dữ liệu |
| Lỗi phiên bản Python / thư viện | Cài đặt xung đột phiên bản cũ | Không ghi cứng số phiên bản trong `requirements.txt` (chỉ ghi tên thư viện như mục 3) |
