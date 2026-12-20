import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ==============================================================================
# CẤU HÌNH TRANG & CSS TÙY CHỈNH CHO GIAO DIỆN HIỆN ĐẠI
# ==============================================================================
st.set_page_config(
    page_title="Smart Laptop Advisor — Phân tích & Dự đoán Giá Laptop",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #1E3A5F 0%, #2563EB 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero-box h1 {
        margin: 0 0 0.3rem 0;
        font-size: 1.85rem;
        color: white;
    }
    .hero-box p {
        margin: 0;
        font-size: 0.98rem;
        opacity: 0.92;
    }
    .insight-card {
        background-color: #F0F7FF;
        border-left: 5px solid #2563EB;
        padding: 0.9rem 1.1rem;
        border-radius: 8px;
        margin: 0.5rem 0 1rem 0;
        color: #1E293B;
        font-size: 0.95rem;
    }
    .insight-card strong {
        color: #1E3A5F;
    }
    .question-box {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #0EA5E9;
        padding: 1rem 1.2rem;
        border-radius: 10px;
        margin-bottom: 0.8rem;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 0.85rem 1rem;
        border-radius: 12px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Hệ số quy đổi sang VNĐ
PRICE_TO_VND_RATE = 300


def fmt_vnd(val: float) -> str:
    """Định dạng tiền VNĐ đầy đủ (VD: 18.000.000 VNĐ)."""
    return f"{val:,.0f}".replace(",", ".") + " VNĐ"


def fmt_trieu(val: float) -> str:
    """Định dạng ngắn theo triệu VNĐ (VD: 18,0 triệu VNĐ)."""
    return f"{val / 1_000_000:,.1f}".replace(",", ".") + " triệu VNĐ"


# ==============================================================================
# ĐỌC & LÀM SẠCH DỮ LIỆU (CÓ CACHE)
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "laptopData.csv")


def extract_cpu_brand(cpu_text: str) -> str:
    text = str(cpu_text)
    if "Intel Core i7" in text:
        return "Intel Core i7"
    if "Intel Core i5" in text:
        return "Intel Core i5"
    if "Intel Core i3" in text:
        return "Intel Core i3"
    if text.startswith("Intel"):
        return "Intel Khác"
    if text.startswith("AMD"):
        return "AMD"
    return "Khác"


def parse_memory(mem_text: str):
    """Tách dung lượng SSD và HDD (GB) từ chuỗi Memory (hỗ trợ TB, GB, '+')."""
    text = str(mem_text).replace(".0", "")
    ssd_gb = 0
    hdd_gb = 0
    parts = text.split("+")
    for part in parts:
        part = part.strip()
        match = re.search(r"(\d+(?:\.\d+)?)\s*(TB|GB)", part, re.IGNORECASE)
        if not match:
            continue
        size = float(match.group(1))
        unit = match.group(2).upper()
        gb = int(round(size * 1024)) if unit == "TB" else int(round(size))
        if "SSD" in part.upper() or "FLASH" in part.upper():
            ssd_gb += gb
        elif "HDD" in part.upper() or "HYBRID" in part.upper():
            hdd_gb += gb
    return ssd_gb, hdd_gb


@st.cache_data
def load_and_clean_data():
    raw = pd.read_csv(DATA_PATH)
    raw_rows, raw_cols = raw.shape
    null_rows = int(raw.isnull().all(axis=1).sum())
    total_null_cells = int(raw.isnull().sum().sum())
    question_marks = int((raw.astype(str) == "?").sum().sum())

    df = raw.copy()
    has_unnamed = "Unnamed: 0" in df.columns
    if has_unnamed:
        df = df.drop(columns=["Unnamed: 0"])

    # Thay '?' thành NaN rồi lọc bỏ dòng thiếu
    df = df.replace("?", np.nan)
    rows_after_dropna = len(df.dropna())
    df = df.dropna().copy()

    dup_rows = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # Biến đổi kiểu dữ liệu & chuẩn hóa giá sang VNĐ
    df["Ram_GB"] = df["Ram"].astype(str).str.replace("GB", "", regex=False).astype(int)
    df["Weight_kg"] = df["Weight"].astype(str).str.replace("kg", "", regex=False).astype(float)
    df["Inches"] = df["Inches"].astype(float)
    df["Price"] = (df["Price"].astype(float) * PRICE_TO_VND_RATE).round(0)
    df["Price_Trieu"] = (df["Price"] / 1_000_000).round(2)

    # Feature Engineering
    df["Cpu_Brand"] = df["Cpu"].apply(extract_cpu_brand)
    mem_parsed = df["Memory"].apply(parse_memory)
    df["SSD_GB"] = [m[0] for m in mem_parsed]
    df["HDD_GB"] = [m[1] for m in mem_parsed]
    df["Has_SSD"] = (df["SSD_GB"] > 0).astype(int)
    df["IPS"] = df["ScreenResolution"].astype(str).str.contains("IPS", case=False).astype(int)
    df["Touchscreen"] = (
        df["ScreenResolution"].astype(str).str.contains("Touchscreen", case=False).astype(int)
    )

    stats = {
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "null_rows": null_rows,
        "total_null_cells": total_null_cells,
        "question_marks": question_marks,
        "rows_after_dropna": rows_after_dropna,
        "dup_rows": dup_rows,
        "clean_rows": len(df),
        "clean_cols": df.shape[1],
        "has_unnamed": has_unnamed,
    }
    return raw, df, stats


@st.cache_resource
def train_models(df: pd.DataFrame):
    # Huấn luyện dự đoán giá theo đơn vị VNĐ
    X_uni = df[["Ram_GB"]]
    y = df["Price"]
    X_tr_u, X_te_u, y_tr_u, y_te_u = train_test_split(
        X_uni, y, test_size=0.2, random_state=42
    )
    model_uni = LinearRegression()
    model_uni.fit(X_tr_u, y_tr_u)
    y_pred_u = model_uni.predict(X_te_u)

    metrics_uni = {
        "r2": r2_score(y_te_u, y_pred_u),
        "rmse": float(np.sqrt(mean_squared_error(y_te_u, y_pred_u))),
        "mae": float(mean_absolute_error(y_te_u, y_pred_u)),
        "mse": float(mean_squared_error(y_te_u, y_pred_u)),
        "coef": float(model_uni.coef_[0]),
        "intercept": float(model_uni.intercept_),
        "X_test": X_te_u,
        "y_test": y_te_u,
        "y_pred": y_pred_u,
    }

    # Mô hình Đa biến: kết hợp phần cứng + thương hiệu + dòng máy + CPU
    num_cols = ["Ram_GB", "SSD_GB", "HDD_GB", "Weight_kg", "Inches", "IPS", "Touchscreen"]
    cat_cols = ["Company", "TypeName", "Cpu_Brand"]
    X_multi = pd.get_dummies(df[num_cols + cat_cols], columns=cat_cols, drop_first=True, dtype=int)

    X_tr_m, X_te_m, y_tr_m, y_te_m = train_test_split(
        X_multi, y, test_size=0.2, random_state=42
    )
    model_multi = LinearRegression()
    model_multi.fit(X_tr_m, y_tr_m)
    y_pred_m = model_multi.predict(X_te_m)

    metrics_multi = {
        "r2": r2_score(y_te_m, y_pred_m),
        "rmse": float(np.sqrt(mean_squared_error(y_te_m, y_pred_m))),
        "mae": float(mean_absolute_error(y_te_m, y_pred_m)),
        "mse": float(mean_squared_error(y_te_m, y_pred_m)),
        "y_test": y_te_m,
        "y_pred": y_pred_m,
        "feature_cols": list(X_multi.columns),
        "coefs": pd.Series(model_multi.coef_, index=X_multi.columns),
    }
    return model_uni, metrics_uni, model_multi, metrics_multi


raw_df, df, clean_stats = load_and_clean_data()
model_uni, metrics_uni, model_multi, metrics_multi = train_models(df)


# ==============================================================================
# THANH ĐIỀU HƯỚNG SIDEBAR (5 TRANG THEO ĐÚNG FLOW THUYẾT TRÌNH)
# ==============================================================================
st.sidebar.title("💻 Smart Laptop Advisor")
st.sidebar.caption("Dự án Phân tích & Dự đoán Giá Laptop")

page = st.sidebar.radio(
    "Chọn trang trình bày:",
    [
        "1. Tổng quan & Làm sạch dữ liệu",
        "2. Phân tích trọng tâm (EDA)",
        "3. Bản đồ Tương quan (Correlation)",
        "4. Câu hỏi Thống kê & Dẫn chứng",
        "5. Mô hình Hồi quy & Dự đoán Giá",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"""
    **Thông tin nhanh bộ dữ liệu:**
    - Dữ liệu gốc: **{clean_stats['raw_rows']:,}** dòng
    - Dữ liệu sạch: **{clean_stats['clean_rows']:,}** dòng
    - Số thương hiệu: **{df['Company'].nunique()}** hãng
    - Độ chính xác ML ($R^2$): **{metrics_multi['r2']*100:.1f}%**
    """
)
st.sidebar.caption("Đơn vị tiền tệ: VNĐ")


# ==============================================================================
# TRANG 1: TỔNG QUAN & LÀM SẠCH DỮ LIỆU
# ==============================================================================
if page == "1. Tổng quan & Làm sạch dữ liệu":
    st.markdown(
        """
        <div class="hero-box">
            <h1>🏠 Tổng quan Dự án & Làm sạch Dữ liệu Laptop</h1>
            <p>Bức tranh toàn cảnh thị trường Laptop từ bộ dữ liệu <b>laptopData.csv</b> — quy trình làm sạch, giải thích cấu trúc dữ liệu và các chỉ số cốt lõi (đơn vị: VNĐ).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # KPI Cards Tổng quan
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tổng mẫu laptop sạch", f"{clean_stats['clean_rows']:,}", f"Từ {clean_stats['raw_rows']:,} dòng gốc")
    c2.metric("Giá trung bình", fmt_trieu(df["Price"].mean()), fmt_vnd(df["Price"].mean()))
    c3.metric("Giá trung vị (50%)", fmt_trieu(df["Price"].median()), fmt_vnd(df["Price"].median()))
    c4.metric("Số hãng & dòng máy", f"{df['Company'].nunique()} hãng", f"{df['TypeName'].nunique()} loại máy")

    st.markdown(
        f"""
        <div class="insight-card">
            <strong>💡 Insight nhanh nhìn vào chỉ số:</strong>
            Giá trung bình (<b>{fmt_vnd(df['Price'].mean())}</b>) cao hơn rõ rệt so với giá trung vị (<b>{fmt_vnd(df['Price'].median())}</b>),
            cho thấy phân bố giá bị <b>lệch phải</b> — đa số laptop thuộc phân khúc phổ thông/tầm trung, nhưng có một nhóm máy cao cấp (lên tới <b>{fmt_vnd(df['Price'].max())}</b>) kéo mức trung bình lên.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Số liệu làm sạch dữ liệu
    st.subheader("🧹 Số liệu & Quy trình Làm sạch Dữ liệu")
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("1. Dòng gốc ban đầu", f"{clean_stats['raw_rows']:,}")
    s2.metric("2. Dòng rỗng (NaN)", f"-{clean_stats['null_rows']}", f"{clean_stats['total_null_cells']} ô trống")
    s3.metric("3. Ký tự lỗi ('?')", f"{clean_stats['question_marks']} ô", "Inches, Memory, Weight")
    s4.metric("4. Dòng trùng lặp", f"-{clean_stats['dup_rows']}", "Sau khi xóa cột thừa")
    s5.metric("5. Dòng sạch cuối cùng", f"{clean_stats['clean_rows']:,}", f"Giữ {clean_stats['clean_rows']/clean_stats['raw_rows']*100:.1f}%")

    clean_steps = pd.DataFrame(
        [
            ("Xóa cột thừa", "Bỏ cột `Unnamed: 0` (chỉ là số thứ tự không mang thông tin phân tích)."),
            ("Xử lý giá trị thiếu & lỗi `'?'`", f"Loại bỏ {clean_stats['null_rows']} dòng rỗng hoàn toàn và thay {clean_stats['question_marks']} ký tự `'?'` ở cột Inches, Memory, Weight rồi lọc bỏ."),
            ("Loại bỏ dữ liệu trùng lặp", f"Xóa {clean_stats['dup_rows']} dòng cấu hình trùng nhau hoàn toàn để tránh sai lệch thống kê."),
            ("Chuẩn hóa chữ → số & tiền tệ", "Tách `'GB'` ở `Ram` → `Ram_GB`; tách `'kg'` ở `Weight` → `Weight_kg`; ép `Inches` sang số thực; chuẩn hóa toàn bộ giá bán sang đơn vị **VNĐ**."),
            ("Tạo biến mới (Feature Engineering)", "Tách `Cpu_Brand` (i3/i5/i7/AMD), tách dung lượng `SSD_GB` & `HDD_GB` từ `Memory`, và tách cờ `IPS`, `Touchscreen` từ `ScreenResolution`."),
        ],
        columns=["Bước xử lý", "Chi tiết thực hiện"],
    )
    st.table(clean_steps)

    # Từ điển dữ liệu (Giải thích cột & dòng)
    st.subheader("📖 Giải thích các cột & phân loại biến (Data Dictionary)")
    st.caption("Mỗi **dòng** trong bảng đại diện cho **1 mẫu sản phẩm laptop** đang bán trên thị trường với đầy đủ thông số cấu hình và giá niêm yết (VNĐ).")
    col_dict = pd.DataFrame(
        [
            ("Company", "Định tính", "Thương hiệu sản xuất laptop (Apple, Dell, HP, Lenovo, Asus, MSI, Razer...)"),
            ("TypeName", "Định tính", "Phân khúc / loại máy (Notebook, Ultrabook, Gaming, 2 in 1 Convertible, Workstation, Netbook)"),
            ("Inches", "Định lượng", "Kích thước đường chéo màn hình (đơn vị: inch, phổ biến từ 11.6 đến 17.3 inch)"),
            ("ScreenResolution", "Định tính", "Độ phân giải & công nghệ màn hình — đã tách thêm cờ `IPS` (0/1) và `Touchscreen` (0/1)"),
            ("Cpu / Cpu_Brand", "Định tính", "Bộ vi xử lý — đã chuẩn hóa thành nhóm chip (`Intel Core i7`, `i5`, `i3`, `AMD`, `Intel Khác`)"),
            ("Ram / Ram_GB", "Định lượng", "Dung lượng bộ nhớ RAM (đơn vị: GB — từ 2 GB đến 64 GB)"),
            ("Memory / SSD_GB / HDD_GB", "Định lượng", "Ổ cứng lưu trữ — đã tách riêng dung lượng SSD (GB) và HDD (GB)"),
            ("Gpu", "Định tính", "Card đồ họa tích hợp hoặc rời (Intel HD, Nvidia GeForce, AMD Radeon...)"),
            ("OpSys", "Định tính", "Hệ điều hành cài sẵn (Windows 10, macOS, Linux, No OS...)"),
            ("Weight / Weight_kg", "Định lượng", "Trọng lượng máy (đơn vị: kg)"),
            ("Price / Price_Trieu", "Định lượng (Mục tiêu)", "Giá bán laptop tính bằng VNĐ (và cột `Price_Trieu` tính theo triệu VNĐ)"),
        ],
        columns=["Tên cột", "Loại biến", "Ý nghĩa & cách xử lý"],
    )
    st.dataframe(col_dict, use_container_width=True, hide_index=True)

    # Xem nhanh bảng dữ liệu sạch
    with st.expander("🔍 Xem trước dữ liệu sạch & thống kê mô tả (describe)"):
        st.dataframe(
            df[["Company", "TypeName", "Inches", "Cpu_Brand", "Ram_GB", "SSD_GB", "HDD_GB", "Weight_kg", "IPS", "Touchscreen", "Price_Trieu"]].head(15),
            use_container_width=True,
        )
        st.write("**Thống kê mô tả các cột số chính:**")
        st.dataframe(
            df[["Inches", "Ram_GB", "SSD_GB", "HDD_GB", "Weight_kg", "Price_Trieu"]].describe().round(2),
            use_container_width=True,
        )


# ==============================================================================
# TRANG 2: PHÂN TÍCH TRỌNG TÂM (EDA)
# ==============================================================================
elif page == "2. Phân tích trọng tâm (EDA)":
    st.markdown(
        """
        <div class="hero-box">
            <h1>📊 Phân tích Trọng tâm Thị trường Laptop (EDA)</h1>
            <p>Khám phá phân bố giá bán (VNĐ), định vị thương hiệu, phân khúc dòng máy và tác động của cấu hình phần cứng qua các biểu đồ trực quan.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Bộ lọc tương tác
    f1, f2, f3 = st.columns([2, 2, 1.5])
    selected_types = f1.multiselect(
        "Lọc theo Loại máy (TypeName):",
        options=sorted(df["TypeName"].unique()),
        default=sorted(df["TypeName"].unique()),
    )
    selected_companies = f2.multiselect(
        "Lọc theo Hãng (mặc định tất cả):",
        options=sorted(df["Company"].unique()),
        default=[],
        placeholder="Để trống = Chọn tất cả hãng",
    )
    max_ram = int(df["Ram_GB"].max())
    ram_range = f3.slider(
        "Khoảng RAM (GB):",
        min_value=int(df["Ram_GB"].min()),
        max_value=max_ram,
        value=(int(df["Ram_GB"].min()), max_ram),
    )

    dff = df[
        (df["TypeName"].isin(selected_types))
        & (df["Ram_GB"].between(ram_range[0], ram_range[1]))
    ]
    if selected_companies:
        dff = dff[dff["Company"].isin(selected_companies)]

    if dff.empty:
        st.warning("Không có mẫu laptop nào khớp bộ lọc hiện tại. Vui lòng mở rộng điều kiện lọc!")
        st.stop()

    # KPI Cards theo bộ lọc
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Số mẫu đang xem", f"{len(dff):,}")
    k2.metric("Giá trung bình", fmt_trieu(dff["Price"].mean()), fmt_vnd(dff["Price"].mean()))
    k3.metric("Giá thấp nhất", fmt_trieu(dff["Price"].min()), fmt_vnd(dff["Price"].min()))
    k4.metric("Giá cao nhất", fmt_trieu(dff["Price"].max()), fmt_vnd(dff["Price"].max()))

    # Hàng biểu đồ 1: Histogram + Boxplot Giá (Triệu VNĐ)
    st.subheader("1. Phân bố Giá bán Laptop (Histogram & Boxplot)")
    fig1, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    axes[0].hist(dff["Price_Trieu"], bins=30, color="#2563EB", edgecolor="white", alpha=0.88)
    axes[0].axvline(dff["Price_Trieu"].mean(), color="#DC2626", linestyle="--", linewidth=2, label=f"TB: {dff['Price_Trieu'].mean():.1f} tr")
    axes[0].axvline(dff["Price_Trieu"].median(), color="#16A34A", linestyle="-", linewidth=2, label=f"Trung vị: {dff['Price_Trieu'].median():.1f} tr")
    axes[0].set_title("Phân phối giá bán (Triệu VNĐ)")
    axes[0].set_xlabel("Giá bán (Triệu VNĐ)")
    axes[0].set_ylabel("Số lượng mẫu")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].boxplot(dff["Price_Trieu"], vert=False, patch_artist=True, boxprops=dict(facecolor="#93C5FD", color="#1E3A5F"))
    axes[1].set_title("Boxplot phát hiện phân khúc cao cấp (Outliers)")
    axes[1].set_xlabel("Giá bán (Triệu VNĐ)")
    axes[1].grid(axis="x", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig1)
    plt.close(fig1)

    q25, q75 = dff["Price"].quantile(0.25), dff["Price"].quantile(0.75)
    st.markdown(
        f"""
        <div class="insight-card">
            <strong>💡 Insight phân bố giá:</strong>
            50% số laptop có mức giá nằm trong khoảng <b>{fmt_trieu(q25)} – {fmt_trieu(q75)}</b> ({fmt_vnd(q25)} – {fmt_vnd(q75)}).
            Biểu đồ Boxplot cho thấy nhóm máy cao cấp (trên 45 triệu VNĐ) là các điểm ngoại lai đặc thù của dòng Gaming/Workstation cao cấp.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Hàng biểu đồ 2: Thương hiệu & Loại máy
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("2. Giá trung bình theo Thương hiệu")
        comp_price = dff.groupby("Company")["Price_Trieu"].mean().sort_values(ascending=True)
        fig2, ax2 = plt.subplots(figsize=(6.5, 5.2))
        colors_c = ["#2563EB" if v >= dff["Price_Trieu"].mean() else "#94A3B8" for v in comp_price.values]
        ax2.barh(comp_price.index, comp_price.values, color=colors_c, edgecolor="white")
        ax2.axvline(dff["Price_Trieu"].mean(), color="#DC2626", linestyle="--", linewidth=1.5, label="TB chung")
        ax2.set_xlabel("Giá trung bình (Triệu VNĐ)")
        ax2.set_title("Xếp hạng giá trung bình theo Hãng")
        ax2.legend()
        ax2.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)
        top_brand = comp_price.index[-1]
        low_brand = comp_price.index[0]
        st.markdown(
            f"""
            <div class="insight-card">
                <strong>💡 Insight thương hiệu:</strong>
                <b>{top_brand}</b> có giá trung bình cao nhất (<b>{comp_price.iloc[-1]:.1f} triệu VNĐ</b>), trong khi <b>{low_brand}</b> ở phân khúc dễ tiếp cận nhất (<b>{comp_price.iloc[0]:.1f} triệu VNĐ</b>).
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.subheader("3. Giá trung bình theo Loại máy (TypeName)")
        type_price = dff.groupby("TypeName")["Price_Trieu"].mean().sort_values(ascending=False)
        fig3, ax3 = plt.subplots(figsize=(6.5, 5.2))
        bars = ax3.bar(type_price.index, type_price.values, color="#0EA5E9", edgecolor="white")
        ax3.set_ylabel("Giá trung bình (Triệu VNĐ)")
        ax3.set_title("So sánh giá bán theo phân khúc dòng máy")
        ax3.tick_params(axis="x", rotation=25)
        ax3.grid(axis="y", alpha=0.3)
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f} tr", ha="center", va="bottom", fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)
        st.markdown(
            f"""
            <div class="insight-card">
                <strong>💡 Insight dòng máy:</strong>
                <b>{type_price.index[0]}</b> dẫn đầu mức giá (<b>{type_price.iloc[0]:.1f} triệu VNĐ</b>), cao gấp <b>{type_price.iloc[0]/max(type_price.iloc[-1], 0.1):.1f} lần</b> so với <b>{type_price.index[-1]}</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Hàng biểu đồ 3: Tác động của RAM và CPU
    st.subheader("4. Tác động của Cấu hình Phần cứng (RAM & Dòng CPU) đến Giá bán")
    hw1, hw2 = st.columns(2)
    with hw1:
        ram_price = dff.groupby("Ram_GB")["Price_Trieu"].mean()
        fig4, ax4 = plt.subplots(figsize=(6.5, 4.2))
        ax4.bar(ram_price.index.astype(str) + " GB", ram_price.values, color="#10B981", edgecolor="white")
        ax4.set_title("Giá bán trung bình theo dung lượng RAM")
        ax4.set_xlabel("Dung lượng RAM")
        ax4.set_ylabel("Giá trung bình (Triệu VNĐ)")
        ax4.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close(fig4)
    with hw2:
        cpu_price = dff.groupby("Cpu_Brand")["Price_Trieu"].mean().sort_values(ascending=False)
        fig5, ax5 = plt.subplots(figsize=(6.5, 4.2))
        ax5.bar(cpu_price.index, cpu_price.values, color="#6366F1", edgecolor="white")
        ax5.set_title("Giá bán trung bình theo dòng CPU")
        ax5.set_xlabel("Dòng vi xử lý")
        ax5.set_ylabel("Giá trung bình (Triệu VNĐ)")
        ax5.tick_params(axis="x", rotation=18)
        ax5.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig5)
        plt.close(fig5)

    st.markdown(
        """
        <div class="insight-card">
            <strong>💡 Insight phần cứng:</strong>
            Giá laptop tăng theo bậc thang rất rõ rệt khi nâng cấp <b>RAM</b> (4GB → 8GB → 16GB → 32GB) và dòng <b>CPU</b> (Core i3 → i5 → i7). Đây là cơ sở trực tiếp để đưa các biến này vào mô hình dự đoán giá ở Trang 5.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# TRANG 3: BẢN ĐỒ TƯƠNG QUAN (CORRELATION)
# ==============================================================================
elif page == "3. Bản đồ Tương quan (Correlation)":
    st.markdown(
        """
        <div class="hero-box">
            <h1>🔥 Bản đồ Tương quan & Yếu tố Ảnh hưởng đến Giá bán</h1>
            <p>Đo lường mức độ liên hệ (hệ số tương quan Pearson r) giữa các thông số kỹ thuật với Giá bán (VNĐ) để chọn biến đầu vào tốt nhất cho mô hình AI.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    corr_cols = ["Price", "Ram_GB", "SSD_GB", "HDD_GB", "Weight_kg", "Inches", "IPS", "Touchscreen"]
    corr_labels = {
        "Price": "Giá bán (VNĐ)",
        "Ram_GB": "RAM (GB)",
        "SSD_GB": "Ổ SSD (GB)",
        "HDD_GB": "Ổ HDD (GB)",
        "Weight_kg": "Cân nặng (kg)",
        "Inches": "Màn hình (Inch)",
        "IPS": "Màn hình IPS",
        "Touchscreen": "Cảm ứng",
    }
    corr_matrix = df[corr_cols].corr()
    price_corr = corr_matrix["Price"].drop("Price").sort_values(ascending=False)

    # KPI Cards Tương quan
    c1, c2, c3 = st.columns(3)
    c1.metric("Tương quan mạnh nhất với Giá", corr_labels[price_corr.index[0]], f"r = {price_corr.iloc[0]:+.3f} (Rất mạnh)")
    c2.metric("Tương quan mạnh thứ 2", corr_labels[price_corr.index[1]], f"r = {price_corr.iloc[1]:+.3f} (Khá mạnh)")
    weakest_idx = price_corr.abs().idxmin()
    c3.metric("Yếu tố ít ảnh hưởng nhất", corr_labels[weakest_idx], f"r = {price_corr[weakest_idx]:+.3f} (Rất yếu)")

    left_col, right_col = st.columns([1.15, 1])
    with left_col:
        st.subheader("1. Heatmap Ma trận Tương quan")
        fig_hm, ax_hm = plt.subplots(figsize=(7.2, 5.8))
        im = ax_hm.imshow(corr_matrix.values, cmap="RdBu_r", vmin=-1, vmax=1)
        plt.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04, label="Hệ số tương quan (r)")
        short_names = [corr_labels[c].split(" (")[0] for c in corr_cols]
        ax_hm.set_xticks(range(len(corr_cols)))
        ax_hm.set_yticks(range(len(corr_cols)))
        ax_hm.set_xticklabels(short_names, rotation=30, ha="right", fontsize=9)
        ax_hm.set_yticklabels(short_names, fontsize=9)
        for i in range(len(corr_cols)):
            for j in range(len(corr_cols)):
                val = corr_matrix.iloc[i, j]
                txt_color = "white" if abs(val) > 0.55 else "black"
                ax_hm.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold")
        ax_hm.set_title("Ma trận tương quan giữa các thông số kỹ thuật")
        plt.tight_layout()
        st.pyplot(fig_hm)
        plt.close(fig_hm)

    with right_col:
        st.subheader("2. Xếp hạng mức độ tác động đến Giá bán")
        p_sorted = price_corr.sort_values(ascending=True)
        fig_bar, ax_bar = plt.subplots(figsize=(6.2, 5.8))
        bar_colors = ["#16A34A" if v >= 0 else "#DC2626" for v in p_sorted.values]
        y_labels = [corr_labels[c] for c in p_sorted.index]
        bars = ax_bar.barh(y_labels, p_sorted.values, color=bar_colors, edgecolor="white")
        ax_bar.axvline(0, color="black", linewidth=0.9)
        ax_bar.set_xlim(-0.3, 0.9)
        ax_bar.set_xlabel("Hệ số tương quan Pearson (r) với Giá bán")
        ax_bar.set_title("Yếu tố nào kéo giá Laptop tăng mạnh nhất?")
        ax_bar.grid(axis="x", alpha=0.3)
        for bar in bars:
            w = bar.get_width()
            offset = 0.02 if w >= 0 else -0.02
            ha = "left" if w >= 0 else "right"
            ax_bar.text(w + offset, bar.get_y() + bar.get_height() / 2, f"{w:+.2f}", va="center", ha=ha, fontsize=9, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

    st.markdown(
        f"""
        <div class="insight-card">
            <strong>💡 Insight Bản đồ Tương quan:</strong>
            <b>RAM (r = {price_corr['Ram_GB']:+.2f})</b> và <b>Ổ cứng SSD (r = {price_corr['SSD_GB']:+.2f})</b> là 2 yếu tố kỹ thuật có tương quan thuận mạnh nhất với giá bán.
            Ngược lại, <b>Ổ HDD (r = {price_corr['HDD_GB']:+.2f})</b> có tương quan âm nhẹ (vì các máy đời cũ/giá rẻ thường chỉ dùng HDD), còn <b>Kích thước màn hình (r = {price_corr['Inches']:+.2f})</b> gần như không quyết định giá bán.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Biểu đồ Scatter tương tác kiểm chứng từng cặp biến
    st.subheader("3. Kiểm chứng trực quan bằng Scatter Plot tương tác")
    x_choice = st.selectbox(
        "Chọn thông số (trục X) để xem mối tương quan với Giá bán (trục Y):",
        options=["Ram_GB", "SSD_GB", "Weight_kg", "Inches", "HDD_GB"],
        format_func=lambda c: corr_labels[c],
    )
    r_val = df[x_choice].corr(df["Price_Trieu"])
    fig_sc, ax_sc = plt.subplots(figsize=(10, 4.2))
    ax_sc.scatter(df[x_choice], df["Price_Trieu"], alpha=0.45, color="#2563EB", edgecolors="white", linewidth=0.3, s=36, label="Mẫu laptop")
    m_slope, b_inter = np.polyfit(df[x_choice], df["Price_Trieu"], 1)
    x_line = np.linspace(df[x_choice].min(), df[x_choice].max(), 100)
    ax_sc.plot(x_line, m_slope * x_line + b_inter, color="#DC2626", linewidth=2, linestyle="--", label=f"Đường xu hướng (r = {r_val:+.2f})")
    ax_sc.set_xlabel(corr_labels[x_choice])
    ax_sc.set_ylabel("Giá bán (Triệu VNĐ)")
    ax_sc.set_title(f"Mối tương quan giữa {corr_labels[x_choice]} và Giá bán Laptop (Triệu VNĐ)")
    ax_sc.legend()
    ax_sc.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig_sc)
    plt.close(fig_sc)


# ==============================================================================
# TRANG 4: CÂU HỎI THỐNG KÊ & BẰNG CHỨNG DỮ LIỆU
# ==============================================================================
elif page == "4. Câu hỏi Thống kê & Dẫn chứng":
    st.markdown(
        """
        <div class="hero-box">
            <h1>❓ Câu hỏi Thống kê Quyết định & Trích dẫn Dữ liệu</h1>
            <p>Hệ thống các câu hỏi thống kê trọng tâm (Lookup → Compute → Relate) được trả lời trực tiếp bằng bằng chứng số liệu trích xuất từ bộ dữ liệu (đơn vị: VNĐ).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- CÂU HỎI 1 ---
    st.markdown(
        """
        <div class="question-box">
            <b>Câu hỏi 1 (Lookup — Bức tranh thị trường):</b>
            Cấu hình "quốc dân" phổ biến nhất trên thị trường laptop là gì, và mức giá chuẩn của phân khúc phổ thông nằm ở đâu?
        </div>
        """,
        unsafe_allow_html=True,
    )
    mode_ram = int(df["Ram_GB"].mode()[0])
    mode_type = df["TypeName"].mode()[0]
    mode_cpu = df["Cpu_Brand"].mode()[0]
    mode_inches = df["Inches"].mode()[0]
    q1_c1, q1_c2, q1_c3, q1_c4 = st.columns(4)
    q1_c1.metric("RAM phổ biến nhất", f"{mode_ram} GB", f"{(df['Ram_GB']==mode_ram).mean()*100:.1f}% thị trường")
    q1_c2.metric("Dòng máy phổ biến nhất", mode_type, f"{(df['TypeName']==mode_type).mean()*100:.1f}% thị trường")
    q1_c3.metric("CPU phổ biến nhất", mode_cpu, f"{(df['Cpu_Brand']==mode_cpu).mean()*100:.1f}% thị trường")
    q1_c4.metric("Màn hình phổ biến nhất", f"{mode_inches} inch", f"{(df['Inches']==mode_inches).mean()*100:.1f}% thị trường")

    popular_df = df[(df["Ram_GB"] == mode_ram) & (df["TypeName"] == mode_type)]
    st.caption(
        f"📌 **Trích dẫn dữ liệu:** Có **{len(popular_df)} mẫu** laptop thuộc cấu hình phổ biến ({mode_type}, RAM {mode_ram}GB), "
        f"với giá trung bình **{fmt_vnd(popular_df['Price'].mean())}** ({fmt_trieu(popular_df['Price'].mean())}). Dưới đây là 5 mẫu tiêu biểu:"
    )
    st.dataframe(
        popular_df[["Company", "TypeName", "Inches", "Cpu_Brand", "Ram_GB", "Memory", "Weight_kg", "Price_Trieu"]].rename(
            columns={"Price_Trieu": "Giá bán (Triệu VNĐ)"}
        ).head(5),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")

    # --- CÂU HỎI 2 ---
    st.markdown(
        """
        <div class="question-box">
            <b>Câu hỏi 2 (Compute — So sánh phân khúc):</b>
            Mức giá trung bình giữa các dòng máy chuyên dụng (Workstation, Gaming, Ultrabook) chênh lệch bao nhiêu so với Notebook phổ thông?
        </div>
        """,
        unsafe_allow_html=True,
    )
    type_summary = (
        df.groupby("TypeName")
        .agg(
            So_mau=("Price_Trieu", "count"),
            Gia_TB_Trieu_VND=("Price_Trieu", "mean"),
            Gia_Trung_Vi_Trieu_VND=("Price_Trieu", "median"),
            Gia_Thap_Nhat_Trieu=("Price_Trieu", "min"),
            Gia_Cao_Nhat_Trieu=("Price_Trieu", "max"),
            RAM_TB_GB=("Ram_GB", "mean"),
        )
        .sort_values("Gia_TB_Trieu_VND", ascending=False)
        .round(1)
    )
    st.dataframe(type_summary, use_container_width=True)

    nb_mean = df[df["TypeName"] == "Notebook"]["Price"].mean()
    ws_mean = df[df["TypeName"] == "Workstation"]["Price"].mean()
    gm_mean = df[df["TypeName"] == "Gaming"]["Price"].mean()
    st.markdown(
        f"""
        <div class="insight-card">
            <strong>📌 Kết luận trích dẫn:</strong>
            Dòng <b>Workstation</b> ({fmt_trieu(ws_mean)}) đắt gấp <b>{ws_mean/nb_mean:.1f} lần</b> và dòng <b>Gaming</b> ({fmt_trieu(gm_mean)}) đắt gấp <b>{gm_mean/nb_mean:.1f} lần</b> so với dòng <b>Notebook</b> phổ thông ({fmt_trieu(nb_mean)}).
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # --- CÂU HỎI 3 ---
    st.markdown(
        """
        <div class="question-box">
            <b>Câu hỏi 3 (Compute — Giá trị nâng cấp phần cứng):</b>
            Việc nâng cấp từ RAM 8GB lên 16GB, trang bị ổ cứng SSD hoặc màn hình IPS làm giá laptop tăng trung bình bao nhiêu VNĐ (và bao nhiêu %)?
        </div>
        """,
        unsafe_allow_html=True,
    )
    p_ram8 = df[df["Ram_GB"] == 8]["Price"].mean()
    p_ram16 = df[df["Ram_GB"] == 16]["Price"].mean()
    p_no_ssd = df[df["Has_SSD"] == 0]["Price"].mean()
    p_has_ssd = df[df["Has_SSD"] == 1]["Price"].mean()
    p_no_ips = df[df["IPS"] == 0]["Price"].mean()
    p_has_ips = df[df["IPS"] == 1]["Price"].mean()

    u1, u2, u3 = st.columns(3)
    u1.metric("Nâng RAM 8GB → 16GB", "+" + fmt_trieu(p_ram16 - p_ram8), f"+{(p_ram16/p_ram8 - 1)*100:.1f}% so với 8GB")
    u2.metric("Có ổ SSD vs Không SSD", "+" + fmt_trieu(p_has_ssd - p_no_ssd), f"+{(p_has_ssd/p_no_ssd - 1)*100:.1f}% khi có SSD")
    u3.metric("Có màn IPS vs Không IPS", "+" + fmt_trieu(p_has_ips - p_no_ips), f"+{(p_has_ips/p_no_ips - 1)*100:.1f}% khi có IPS")

    st.markdown("---")

    # --- CÂU HỎI 4 ---
    st.markdown(
        """
        <div class="question-box">
            <b>Câu hỏi 4 (Relate — Cơ sở xây dựng mô hình dự đoán):</b>
            Thông số nào có mối liên hệ chặt chẽ nhất với giá bán và liệu mô hình Hồi quy đa biến có dự đoán tốt hơn hẳn Hồi quy đơn biến không?
        </div>
        """,
        unsafe_allow_html=True,
    )
    r_ram = df["Ram_GB"].corr(df["Price"])
    r_ssd = df["SSD_GB"].corr(df["Price"])
    st.markdown(
        f"""
        <div class="insight-card">
            <strong>📌 Bằng chứng dẫn sang Mô hình AI:</strong>
            <b>RAM (r = {r_ram:.2f})</b> và <b>SSD (r = {r_ssd:.2f})</b> liên hệ rất chặt với giá bán.
            Khi chỉ dùng 1 biến RAM, mô hình đạt <b>R² = {metrics_uni['r2']*100:.1f}%</b>; nhưng khi kết hợp đa biến (RAM, SSD, Hãng, Loại máy, CPU, IPS...), độ chính xác tăng lên <b>R² = {metrics_multi['r2']*100:.1f}%</b> (chi tiết tại Trang 5).
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# TRANG 5: MÔ HÌNH HỒI QUY TUYẾN TÍNH & DỰ ĐOÁN GIÁ
# ==============================================================================
elif page == "5. Mô hình Hồi quy & Dự đoán Giá":
    st.markdown(
        """
        <div class="hero-box">
            <h1>🤖 Mô hình Hồi quy Tuyến tính & Công cụ Dự đoán Giá Laptop</h1>
            <p>So sánh hiệu năng giữa Hồi quy Đơn biến và Hồi quy Đa biến, kiểm chứng bằng biểu đồ Scatterplot và dùng thử công cụ định giá trực tiếp bằng VNĐ.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # KPI Cards Đánh giá mô hình
    st.subheader("1. Chỉ số Đánh giá Mô hình (Tập kiểm thử 20% — Test Set)")
    m1, m2, m3, m4 = st.columns(4)
    r2_diff = (metrics_multi["r2"] - metrics_uni["r2"]) * 100
    rmse_diff_tr = (metrics_multi["rmse"] - metrics_uni["rmse"]) / 1_000_000
    m1.metric("R² — Hồi quy Đa biến", f"{metrics_multi['r2']*100:.2f}%", f"+{r2_diff:.1f}% so với Đơn biến")
    m2.metric("RMSE — Hồi quy Đa biến", fmt_trieu(metrics_multi["rmse"]), f"{rmse_diff_tr:+.1f} tr VNĐ (giảm sai số)")
    m3.metric("MAE — Sai số tuyệt đối TB", fmt_trieu(metrics_multi["mae"]), fmt_vnd(metrics_multi["mae"]))
    m4.metric("R² — Hồi quy Đơn biến (RAM)", f"{metrics_uni['r2']*100:.2f}%", f"RMSE: {fmt_trieu(metrics_uni['rmse'])}")

    # Bảng so sánh 2 mô hình
    compare_df = pd.DataFrame(
        [
            (
                "Hồi quy Đơn biến (chỉ dùng RAM)",
                round(metrics_uni["r2"], 4),
                fmt_trieu(metrics_uni["rmse"]),
                fmt_trieu(metrics_uni["mae"]),
                f"{metrics_uni['mse']/1e12:,.2f} (nghìn tỷ VNĐ²)",
            ),
            (
                "Hồi quy Đa biến (Phần cứng + Hãng + Loại + CPU)",
                round(metrics_multi["r2"], 4),
                fmt_trieu(metrics_multi["rmse"]),
                fmt_trieu(metrics_multi["mae"]),
                f"{metrics_multi['mse']/1e12:,.2f} (nghìn tỷ VNĐ²)",
            ),
        ],
        columns=["Mô hình", "R² Score", "RMSE", "MAE", "MSE"],
    )
    st.dataframe(compare_df, use_container_width=True, hide_index=True)

    # 2 Biểu đồ Scatterplot đánh giá tương quan & dự đoán
    st.subheader("2. Biểu đồ Scatterplot kiểm chứng Tương quan & Độ chính xác Dự đoán")
    sc1, sc2 = st.columns(2)
    with sc1:
        fig_u, ax_u = plt.subplots(figsize=(6.5, 4.8))
        ax_u.scatter(
            metrics_uni["X_test"]["Ram_GB"],
            metrics_uni["y_test"] / 1_000_000,
            color="#3B82F6",
            alpha=0.55,
            label="Giá thực tế (Test)",
        )
        x_vals = np.linspace(df["Ram_GB"].min(), df["Ram_GB"].max(), 100).reshape(-1, 1)
        y_vals = model_uni.predict(pd.DataFrame(x_vals, columns=["Ram_GB"])) / 1_000_000
        ax_u.plot(x_vals, y_vals, color="#DC2626", linewidth=2.3, label="Đường hồi quy tuyến tính")
        ax_u.set_title(f"Hồi quy Đơn biến: RAM → Giá (R² = {metrics_uni['r2']*100:.1f}%)")
        ax_u.set_xlabel("Dung lượng RAM (GB)")
        ax_u.set_ylabel("Giá bán (Triệu VNĐ)")
        ax_u.legend()
        ax_u.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_u)
        plt.close(fig_u)
        st.caption(
            f"Phương trình đơn biến: `Giá (VNĐ) = {fmt_vnd(metrics_uni['coef']).replace(' VNĐ','')} × RAM + {fmt_vnd(metrics_uni['intercept'])}`"
        )

    with sc2:
        fig_m, ax_m = plt.subplots(figsize=(6.5, 4.8))
        y_te_tr = metrics_multi["y_test"] / 1_000_000
        y_pr_tr = metrics_multi["y_pred"] / 1_000_000
        ax_m.scatter(y_te_tr, y_pr_tr, color="#10B981", alpha=0.55, edgecolors="white", linewidth=0.3, label="Điểm dự đoán (Test)")
        min_v = min(y_te_tr.min(), y_pr_tr.min())
        max_v = max(y_te_tr.max(), y_pr_tr.max())
        ax_m.plot([min_v, max_v], [min_v, max_v], color="#DC2626", linestyle="--", linewidth=2, label="Dự đoán hoàn hảo (y = x)")
        ax_m.set_title(f"Hồi quy Đa biến: Thực tế vs Dự đoán (R² = {metrics_multi['r2']*100:.1f}%)")
        ax_m.set_xlabel("Giá thực tế (Triệu VNĐ)")
        ax_m.set_ylabel("Giá dự đoán (Triệu VNĐ)")
        ax_m.legend()
        ax_m.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_m)
        plt.close(fig_m)
        st.caption("Các điểm càng bám sát đường đỏ nét đứt → mô hình dự đoán càng chính xác.")

    st.markdown(
        f"""
        <div class="insight-card">
            <strong>💡 Đánh giá mô hình:</strong>
            Khi mở rộng từ Đơn biến lên Đa biến, <b>R² tăng từ {metrics_uni['r2']*100:.1f}% lên {metrics_multi['r2']*100:.1f}%</b> và sai số RMSE giảm từ <b>{fmt_trieu(metrics_uni['rmse'])}</b> xuống còn <b>{fmt_trieu(metrics_multi['rmse'])}</b>.
            Các điểm trên Scatterplot Thực tế vs Dự đoán bám sát đường chéo ở phân khúc phổ thông–tầm trung; độ lệch lớn hơn tập trung ở vài mẫu máy siêu cao cấp (ngoại lai).
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Công cụ dự đoán giá Laptop trực tiếp
    st.subheader("3. Thử nghiệm Định giá Laptop trực tiếp (Interactive Predictor)")
    with st.form("predict_form"):
        p1, p2, p3, p4 = st.columns(4)
        companies_sorted = sorted(df["Company"].unique())
        types_sorted = sorted(df["TypeName"].unique())
        cpus_sorted = sorted(df["Cpu_Brand"].unique())

        in_company = p1.selectbox("Thương hiệu (Company)", companies_sorted, index=companies_sorted.index("Dell") if "Dell" in companies_sorted else 0)
        in_type = p2.selectbox("Loại máy (TypeName)", types_sorted, index=types_sorted.index("Ultrabook") if "Ultrabook" in types_sorted else 0)
        in_cpu = p3.selectbox("Dòng CPU", cpus_sorted, index=cpus_sorted.index("Intel Core i5") if "Intel Core i5" in cpus_sorted else 0)
        in_ram = p4.selectbox("RAM (GB)", [4, 6, 8, 12, 16, 24, 32, 64], index=2)

        p5, p6, p7, p8 = st.columns(4)
        in_ssd = p5.selectbox("Ổ cứng SSD (GB)", [0, 128, 256, 512, 1024], index=2)
        in_hdd = p6.selectbox("Ổ cứng HDD (GB)", [0, 500, 1024, 2048], index=0)
        in_inches = p7.slider("Màn hình (Inch)", 11.0, 18.0, 14.0, step=0.1)
        in_weight = p8.slider("Cân nặng (kg)", 0.8, 4.5, 1.5, step=0.1)

        p9, p10 = st.columns(2)
        in_ips = p9.checkbox("Màn hình IPS", value=True)
        in_touch = p10.checkbox("Màn hình cảm ứng (Touchscreen)", value=False)

        submitted = st.form_submit_button("🔮 Dự đoán giá Laptop ngay", use_container_width=True)

    if submitted:
        input_row = pd.DataFrame(0, index=[0], columns=metrics_multi["feature_cols"])
        input_row["Ram_GB"] = in_ram
        input_row["SSD_GB"] = in_ssd
        input_row["HDD_GB"] = in_hdd
        input_row["Weight_kg"] = in_weight
        input_row["Inches"] = in_inches
        input_row["IPS"] = int(in_ips)
        input_row["Touchscreen"] = int(in_touch)

        for col_name in [f"Company_{in_company}", f"TypeName_{in_type}", f"Cpu_Brand_{in_cpu}"]:
            if col_name in input_row.columns:
                input_row[col_name] = 1

        pred_price = max(float(model_multi.predict(input_row)[0]), 2_000_000.0)
        same_type_avg = df[df["TypeName"] == in_type]["Price"].mean()
        diff_pct = (pred_price / same_type_avg - 1) * 100

        res1, res2, res3 = st.columns(3)
        res1.metric("Giá dự đoán (VNĐ)", fmt_vnd(pred_price))
        res2.metric("Mức giá làm tròn", fmt_trieu(pred_price))
        res3.metric(f"So với TB dòng {in_type}", f"{diff_pct:+.1f}%", fmt_trieu(same_type_avg))
