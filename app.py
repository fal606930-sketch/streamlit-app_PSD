import streamlit as st
import numpy as np
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

# Page configuration
st.set_page_config(
    page_title="Wine Classification - FTIR Spectroscopy",
    page_icon="🍷",
    layout="wide"
)

# Load model dan scaler
@st.cache_resource
def load_model():
    model = joblib.load('best_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_model()

# Title
st.title("🍷 Wine Classification System")
st.markdown("### Klasifikasi Strawberry menggunakan FTIR Spectroscopy")
st.markdown("---")

# Sidebar
st.sidebar.header("📊 Tentang Aplikasi")
st.sidebar.info("""
Aplikasi ini mengklasifikasikan sampel berdasarkan data spektral FTIR:
- **Kelas 1**: Strawberry Asli
- **Kelas 2**: Bukan Strawberry (Palsu/Lainnya)
""")

# Main content
tab1, tab2, tab3 = st.tabs(["🔮 Prediksi", "📈 Visualisasi Data", "ℹ️ Info Model"])

with tab1:
    st.header("Input Data Spektral")
    
    input_method = st.radio("Pilih metode input:", 
                            ["Upload File", "Input Manual", "Gunakan Sample Data"])
    
    if input_method == "Upload File":
        uploaded_file = st.file_uploader("Upload file spektral (.txt atau .csv)", 
                                         type=['txt', 'csv'])
        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('.csv'):
                    data = pd.read_csv(uploaded_file, header=None)
                else:
                    data = pd.read_csv(uploaded_file, sep='\s+', header=None)
                
                # Ambil fitur (asumsikan kolom pertama adalah label jika ada 235 kolom)
                if data.shape[1] == 235:
                    X_input = data.iloc[:, 1:].values
                    st.info(f"Terdeteksi {len(X_input)} sampel dengan label")
                else:
                    X_input = data.values
                    st.info(f"Terdeteksi {len(X_input)} sampel")
                
                if st.button("🔍 Prediksi", key="predict_file"):
                    X_scaled = scaler.transform(X_input)
                    predictions = model.predict(X_scaled)
                    probabilities = model.predict_proba(X_scaled)
                    
                    results_df = pd.DataFrame({
                        'Sample': range(1, len(predictions) + 1),
                        'Prediksi': ['Strawberry Asli' if p == 1 else 'Bukan Strawberry' for p in predictions],
                        'Confidence': [max(prob) * 100 for prob in probabilities]
                    })
                    
                    st.success("Prediksi berhasil!")
                    st.dataframe(results_df, use_container_width=True)
                    
            except Exception as e:
                st.error(f"Error membaca file: {e}")
    
    elif input_method == "Input Manual":
        st.markdown("Masukkan 234 nilai spektral (dipisahkan koma atau spasi):")
        input_text = st.text_area("Nilai spektral:", height=150)
        
        if st.button("🔍 Prediksi", key="predict_manual"):
            if input_text:
                try:
                    values = input_text.replace(',', ' ').split()
                    X_input = np.array([float(v) for v in values]).reshape(1, -1)
                    
                    if X_input.shape[1] == 234:
                        X_scaled = scaler.transform(X_input)
                        prediction = model.predict(X_scaled)[0]
                        probability = model.predict_proba(X_scaled)[0]
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            if prediction == 1:
                                st.success("### ✅ Strawberry Asli")
                            else:
                                st.error("### ❌ Bukan Strawberry")
                        
                        with col2:
                            st.metric("Confidence", f"{max(probability)*100:.2f}%")
                        
                        # Plot spektrum
                        fig = px.line(x=range(1, 235), y=X_input.flatten(),
                                     labels={'x': 'Wavelength Index', 'y': 'Absorbance'},
                                     title='Spektrum Input')
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.error(f"Jumlah fitur harus 234, ditemukan {X_input.shape[1]}")
                except Exception as e:
                    st.error(f"Error: {e}")
    
    else:  # Sample Data
        st.markdown("Menggunakan sample data dari dataset testing")
        
        # Load sample data
        test_data = np.loadtxt('Wine_TEST.txt')
        X_sample = test_data[:, 1:]
        y_sample = test_data[:, 0]
        
        sample_idx = st.slider("Pilih sample index:", 0, len(X_sample)-1, 0)
        
        if st.button("🔍 Prediksi Sample", key="predict_sample"):
            X_input = X_sample[sample_idx:sample_idx+1]
            X_scaled = scaler.transform(X_input)
            prediction = model.predict(X_scaled)[0]
            probability = model.predict_proba(X_scaled)[0]
            
            col1, col2, col3 = st.columns(3)
            with col1:
                actual_label = "Strawberry Asli" if y_sample[sample_idx] == 1 else "Bukan Strawberry"
                st.info(f"**Label Asli:** {actual_label}")
            with col2:
                pred_label = "Strawberry Asli" if prediction == 1 else "Bukan Strawberry"
                if prediction == y_sample[sample_idx]:
                    st.success(f"**Prediksi:** {pred_label} ✅")
                else:
                    st.error(f"**Prediksi:** {pred_label} ❌")
            with col3:
                st.metric("Confidence", f"{max(probability)*100:.2f}%")
            
            # Plot spektrum
            fig = px.line(x=range(1, 235), y=X_input.flatten(),
                         labels={'x': 'Wavelength Index', 'y': 'Absorbance'},
                         title=f'Spektrum Sample #{sample_idx}')
            st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.header("Visualisasi Dataset")
    
    # Load data
    train_data = np.loadtxt('Wine_TRAIN.txt')
    test_data = np.loadtxt('Wine_TEST.txt')
    
    X_train = train_data[:, 1:]
    y_train = train_data[:, 0]
    X_test = test_data[:, 1:]
    y_test = test_data[:, 0]
    
    viz_option = st.selectbox("Pilih visualisasi:", 
                              ["Distribusi Kelas", "Rata-rata Spektrum per Kelas", 
                               "Perbandingan Spektrum"])
    
    if viz_option == "Distribusi Kelas":
        fig = go.Figure()
        
        train_counts = [np.sum(y_train == 1), np.sum(y_train == 2)]
        test_counts = [np.sum(y_test == 1), np.sum(y_test == 2)]
        
        fig.add_trace(go.Bar(name='Training', x=['Strawberry Asli', 'Bukan Strawberry'], 
                            y=train_counts, marker_color='#2ecc71'))
        fig.add_trace(go.Bar(name='Testing', x=['Strawberry Asli', 'Bukan Strawberry'], 
                            y=test_counts, marker_color='#3498db'))
        
        fig.update_layout(title='Distribusi Kelas', barmode='group',
                         xaxis_title='Kelas', yaxis_title='Jumlah Sampel')
        st.plotly_chart(fig, use_container_width=True)
    
    elif viz_option == "Rata-rata Spektrum per Kelas":
        mean_class1 = X_train[y_train == 1].mean(axis=0)
        mean_class2 = X_train[y_train == 2].mean(axis=0)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(range(1, 235)), y=mean_class1, 
                                name='Strawberry Asli', line=dict(color='#2ecc71')))
        fig.add_trace(go.Scatter(x=list(range(1, 235)), y=mean_class2, 
                                name='Bukan Strawberry', line=dict(color='#e74c3c')))
        
        fig.update_layout(title='Rata-rata Spektrum per Kelas',
                         xaxis_title='Wavelength Index', yaxis_title='Absorbance')
        st.plotly_chart(fig, use_container_width=True)
    
    else:  # Perbandingan Spektrum
        n_samples = st.slider("Jumlah sampel per kelas:", 1, 10, 3)
        
        fig = go.Figure()
        
        class1_idx = np.where(y_train == 1)[0][:n_samples]
        class2_idx = np.where(y_train == 2)[0][:n_samples]
        
        for i, idx in enumerate(class1_idx):
            fig.add_trace(go.Scatter(x=list(range(1, 235)), y=X_train[idx],
                                    name=f'Strawberry #{i+1}', 
                                    line=dict(color='#2ecc71'), opacity=0.7))
        
        for i, idx in enumerate(class2_idx):
            fig.add_trace(go.Scatter(x=list(range(1, 235)), y=X_train[idx],
                                    name=f'Non-Strawberry #{i+1}', 
                                    line=dict(color='#e74c3c'), opacity=0.7))
        
        fig.update_layout(title='Perbandingan Spektrum Antar Kelas',
                         xaxis_title='Wavelength Index', yaxis_title='Absorbance')
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.header("Informasi Model")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Detail Model")
        st.write(f"**Tipe Model:** {type(model).__name__}")
        st.write(f"**Jumlah Fitur:** 234")
        st.write(f"**Jumlah Kelas:** 2")
        
        st.subheader("Kelas Target")
        st.markdown("""
        | Kelas | Label | Deskripsi |
        |-------|-------|-----------|
        | 1 | Strawberry Asli | Sampel strawberry murni |
        | 2 | Bukan Strawberry | Sampel palsu/buah lain |
        """)
    
    with col2:
        st.subheader("Metodologi")
        st.markdown("""
        **CRISP-DM Framework:**
        1. Business Understanding
        2. Data Understanding
        3. Data Preprocessing
        4. Modeling
        5. Evaluation
        6. Deployment
        
        **Teknik Pengumpulan Data:**
        - FTIR Spectroscopy
        - ATR Sampling
        """)
    
    st.subheader("Cara Penggunaan")
    st.markdown("""
    1. Pilih tab **Prediksi** untuk melakukan klasifikasi
    2. Pilih metode input (upload file, manual, atau sample data)
    3. Klik tombol **Prediksi** untuk melihat hasil
    4. Tab **Visualisasi Data** menampilkan eksplorasi dataset
    """)
