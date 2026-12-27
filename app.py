import os
from pathlib import Path
import streamlit as st
from core import *

os.chdir(Path(__file__).parent)
st.set_page_config(page_title='Prediksi Hujan Aceh Besar', page_icon='🌧️', layout='centered')

ck = torch.load('hasil/model_terbaik.pt', map_location='cpu', weights_only=True)
model = Net(ck['kind'], ck['units']); model.load_state_dict(ck['state']); model.eval()
prep = np.load('hasil/preprocess.npz')

st.title('🌧️ Besok Hujan Seberapa Deras?')
st.write('Perkiraan hujan di **Aceh Besar** berdasarkan cuaca **7 hari terakhir**.')

a1, a2, a3 = st.columns(3)
a1.info('☁️ **Hujan Ringan**\n\nTermasuk tidak hujan, sampai 20 mm')
a2.warning('🌧️ **Hujan Sedang**\n\nDi atas 20 sampai 50 mm')
a3.error('⛈️ **Hujan Lebat**\n\nDi atas 50 mm')

st.subheader('1️⃣ Isi cuaca 7 hari terakhir')
st.caption('Klik kotak angka untuk mengubahnya. Baris paling bawah adalah hari terbaru.')

# Urutan kolom harus sama dengan FEATURES di core.py
nama_kolom = ['Suhu terendah (°C)', 'Suhu tertinggi (°C)', 'Suhu rata-rata (°C)',
              'Kelembapan udara (%)', 'Lama matahari bersinar (jam)',
              'Angin terkencang (m/s)', 'Angin rata-rata (m/s)']
contoh = [23., 32., 27., 80., 5., 10., 4.]
tabel = pd.DataFrame([contoh] * 7, columns=nama_kolom,
                     index=[f'Hari {i}' for i in range(1, 8)])
isi = st.data_editor(tabel, width='stretch',
                     column_config={k: st.column_config.NumberColumn(k, format='%.1f') for k in nama_kolom})

st.subheader('2️⃣ Lihat perkiraannya')
if st.button('🔍 Perkirakan hujan besok', type='primary', width='stretch'):
    a = isi.to_numpy(dtype=float)
    a = np.where(np.isnan(a), prep['median'], a)
    a = ((a - prep['mean']) / prep['scale']).astype('float32')
    with torch.no_grad():
        peluang = torch.softmax(model(torch.tensor(a[None, :, :])), dim=1).numpy()[0]
    nomor = int(peluang.argmax())
    tampil = [st.info, st.warning, st.error][nomor]
    judul = ['☁️ Besok diperkirakan **hujan ringan atau tidak hujan**',
             '🌧️ Besok diperkirakan **hujan sedang**',
             '⛈️ Besok diperkirakan **hujan lebat**'][nomor]
    saran = ['Aktivitas luar ruangan umumnya aman.',
             'Sebaiknya bawa payung atau jas hujan.',
             'Waspadai genangan dan kurangi aktivitas di luar.'][nomor]
    tampil(f'### {judul}\n\n{saran}')
    st.write('**Seberapa condong tebakan aplikasi:**')
    for nama, nilai in zip(['Ringan', 'Sedang', 'Lebat'], peluang):
        st.progress(float(nilai), text=f'{nama}: {nilai:.0%}')

st.divider()
with st.expander('🤔 Seberapa bisa dipercaya?'):
    st.write('Aplikasi ini sudah dicoba menebak **341 hari pada tahun 2020**. '
             'Kira-kira **62 dari 100 tebakannya benar**.')
    st.write('Aplikasi masih sering keliru, terutama untuk hujan lebat: '
             'dari 14 hari hujan lebat, hanya 5 yang berhasil ditebak.')
with st.expander('ℹ️ Tentang aplikasi'):
    st.write('Tugas kuliah Kelompok 6. Cara menebak yang dipakai bernama **SimpleRNN**, '
             'yaitu program komputer yang belajar dari urutan cuaca hari-hari sebelumnya.')

st.caption('Hanya untuk tugas kuliah, bukan peringatan cuaca resmi dari BMKG.')
