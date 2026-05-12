# Bloch Sphere Simulator (Python)

Tek qubit için etkileşimli Bloch sphere simülatörü.

## Kurulum

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Çalıştırma

```bash
streamlit run app.py
```

## Özellikler

- Sol tarafta 3D Bloch küresi (Plotly)
- Sağ tarafta kontrol paneli (Streamlit)
- Durum girişi:
  - Açılar: \( \theta, \phi \)
  - Genlikler: \( \alpha, \beta \) (normalize edilir)
- Kapılar / rotasyonlar:
  - I, X, Y, Z, H, S, T
  - Rx/Ry/Rz ve özel eksen + açı

