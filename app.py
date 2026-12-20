"""Demo inferensi: rekomendasi transisi karier dengan GraphSAGE.

Jalankan dari folder proyek:  streamlit run demo/app.py
"""
import pandas as pd
import streamlit as st

from inferensi import Rekomender

st.set_page_config(page_title="Rekomendasi Transisi Karier", layout="wide")


@st.cache_resource(show_spinner="Memuat graf dan model GraphSAGE...")
def muat():
    return Rekomender()


r = muat()

st.title("Rekomendasi transisi karier")
st.caption("GraphSAGE pada graf okupasi dan keterampilan (JobHop v2 + ESCO v1.2.0). "
           "Pilih pekerjaan sekarang, lalu lihat okupasi tujuan yang disarankan beserta skill gap-nya.")

with st.sidebar:
    st.header("Pengaturan")
    default = r.labels.index("secondary school teacher")
    asal = st.selectbox("Pekerjaan sekarang", r.labels, index=default,
                        help="Ketik untuk mencari dari 2.973 okupasi ESCO.")
    top_k = st.slider("Jumlah rekomendasi", 3, 20, 5)
    st.divider()
    st.subheader("Model")
    st.markdown(f"Epoch terbaik: **{int(r.best.epoch):,}**".replace(",", "."))
    if st.button("Cek ulang performa data uji"):
        with st.spinner("Menghitung..."):
            st.session_state["uji"] = r.evaluasi_test()
    if "uji" in st.session_state:
        st.dataframe(pd.Series(st.session_state["uji"], name="%").to_frame(), use_container_width=True)
        st.caption("Harus sama dengan laporan: MRR 13,29 | R@1 6,39 | R@5 18,87 | R@10 27,52.")

info = r.info_asal(asal)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Kode ESCO", info["kode"])
c2.metric("Skill essential / optional", f'{info["n_essential"]} / {info["n_optional"]}')
c3.metric("Transisi keluar (train)", f'{info["transisi_keluar_train"]:,}'.replace(",", "."))
c4.metric("Tujuan berbeda (train)", f'{info["tujuan_unik_train"]:,}'.replace(",", "."))
if info["transisi_keluar_train"] == 0:
    st.info("Okupasi ini tidak punya transisi keluar di data train. Rekomendasi hanya berasal dari "
            "kemiripan skill dan kode ISCO yang dipelajari model.")

rows = r.rekomendasi(asal, top_k)
tabel = pd.DataFrame([{k: v for k, v in x.items() if k not in ("skill_dimiliki", "skill_gap")} for x in rows])
tabel["baru?"] = tabel["transisi di train"].eq(0).map({True: "ya", False: ""})

st.subheader(f"Top-{top_k} okupasi tujuan")
st.dataframe(
    tabel.set_index("peringkat"),
    use_container_width=True,
    column_config={
        "skor model (%)": st.column_config.NumberColumn(help="Softmax skor model di antara semua okupasi tujuan."),
        "porsi transisi nyata (%)": st.column_config.NumberColumn(help="Porsi transisi train dari okupasi asal ke tujuan ini."),
        "skill essential dimiliki (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%"),
        "baru?": st.column_config.TextColumn(help="'ya' = belum pernah terjadi di data train; disarankan karena kemiripan."),
    },
)

st.subheader("Skill gap per rekomendasi")
st.caption("Skill gap = skill essential okupasi tujuan yang belum dimiliki okupasi asal, "
           "baik sebagai skill essential maupun optional.")
for x in rows:
    judul = f'{x["peringkat"]}. {x["okupasi tujuan"]}: {x["skill essential dimiliki (%)"]}% skill essential sudah dimiliki'
    with st.expander(judul, expanded=x["peringkat"] == 1):
        a, b = st.columns(2)
        a.markdown(f"**Perlu dipelajari ({len(x['skill_gap'])})**")
        a.write("\n".join(f"- {s}" for s in x["skill_gap"]) or "Tidak ada, semua skill essential sudah dimiliki.")
        b.markdown(f"**Sudah dimiliki ({len(x['skill_dimiliki'])})**")
        b.write("\n".join(f"- {s}" for s in x["skill_dimiliki"]) or "Belum ada yang sama.")

st.caption("Model: outputs_gabungan/model_graphsage.pt. Graf dibangun hanya dari transisi train; "
           "skor dihitung untuk semua 2.973 okupasi, okupasi asal dikeluarkan.")
