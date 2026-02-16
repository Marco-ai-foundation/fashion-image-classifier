"""
app_streamlit.py - Interface Streamlit pour le classificateur d'images
Upload une image ou teste avec le dataset Fashion-MNIST
"""

import streamlit as st
import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

from src.model import FashionCNN

# === CONFIG ===
st.set_page_config(
    page_title="Classificateur de Vêtements | Deep Learning",
    page_icon="👗",
    layout="wide",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=Playfair+Display:wght@600;700&display=swap');
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        font-family: 'DM Sans', sans-serif;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .hero-title {
        font-family: 'Playfair Display', serif;
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #f8fafc 0%, #94a3b8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 1.1rem;
        color: #94a3b8;
        margin-top: 0.3rem;
    }
    .hero-badge {
        display: inline-block;
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 2rem;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 1rem;
    }
    .result-card {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.15), rgba(139, 92, 246, 0.1));
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
    }
    .result-class {
        font-family: 'Playfair Display', serif;
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #6366f1 0%, #a78bfa 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .result-conf {
        font-size: 1.1rem;
        color: #94a3b8;
        margin-top: 0.3rem;
    }
    .metric-card {
        background: rgba(30, 41, 59, 0.8);
        border: 1px solid rgba(148, 163, 184, 0.1);
        border-radius: 16px;
        padding: 1.2rem;
        text-align: center;
    }
    .metric-label { font-size: 0.8rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.1em; }
    .metric-value { font-family: 'Playfair Display', serif; font-size: 1.5rem; font-weight: 700; color: #f8fafc; }
    .metric-value.green { color: #10b981; }
    .metric-value.purple { color: #a78bfa; }
    .prob-bar-container { background: rgba(30, 41, 59, 0.6); border-radius: 8px; padding: 0.4rem 0.8rem; margin: 0.25rem 0; }
    .prob-label { color: #cbd5e1; font-size: 0.85rem; }
    .prob-value { color: #a78bfa; font-weight: 700; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

CLASSES = [
    "T-shirt/Top", "Pantalon", "Pull", "Robe", "Manteau",
    "Sandale", "Chemise", "Basket", "Sac", "Bottine"
]

EMOJIS = ["👕", "👖", "🧶", "👗", "🧥", "🩴", "👔", "👟", "👜", "👢"]


@st.cache_resource
def charger_modele():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_path = os.path.join(script_dir, "models")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FashionCNN().to(device)
    model.load_state_dict(torch.load(
        os.path.join(models_path, "best_model.pth"),
        map_location=device, weights_only=True
    ))
    model.eval()
    return model, device


@st.cache_resource
def charger_test_dataset():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    return torchvision.datasets.FashionMNIST(
        root=os.path.join(script_dir, "data"), train=False,
        download=True, transform=test_transform
    )


try:
    model, device = charger_modele()
    test_dataset = charger_test_dataset()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Erreur : {e}")


def predire_image(image_tensor):
    with torch.no_grad():
        image_tensor = image_tensor.unsqueeze(0).to(device)
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = probabilities.max(1)
        return predicted.item(), confidence.item(), probabilities.squeeze().cpu().numpy()


# === HEADER ===
st.markdown('<div class="hero-badge">CNN PYTORCH · FASHION-MNIST</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">Classificateur de Vêtements</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">Deep Learning — Classification d\'images en 10 catégories</div>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

if model_loaded:
    tab1, tab2 = st.tabs(["🎲 Images aléatoires", "📤 Upload une image"])

    with tab1:
        col_btn, col_info = st.columns([1, 3])
        with col_btn:
            if st.button("🔄 Nouvelles images", use_container_width=True, type="primary"):
                st.session_state["random_seed"] = np.random.randint(0, 100000)

        seed = st.session_state.get("random_seed", 42)
        rng = np.random.RandomState(seed)
        indices = rng.randint(0, len(test_dataset), 8)
        mean, std = 0.2860, 0.3530

        for row in range(2):
            cols = st.columns(4)
            for i in range(4):
                idx = indices[row * 4 + i]
                image, label = test_dataset[idx]
                pred, conf, probs = predire_image(image)
                correct = pred == label

                with cols[i]:
                    img_display = image.squeeze().numpy() * std + mean
                    img_display = np.clip(img_display, 0, 1)

                    fig, ax = plt.subplots(figsize=(3, 3))
                    ax.imshow(img_display, cmap="gray")
                    ax.axis("off")
                    border_color = "#10b981" if correct else "#ef4444"
                    for spine in ax.spines.values():
                        spine.set_edgecolor(border_color)
                        spine.set_linewidth(3)
                        spine.set_visible(True)
                    st.pyplot(fig, use_container_width=True)
                    plt.close()

                    emoji = EMOJIS[pred]
                    status = "✅" if correct else "❌"
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">PRÉDICTION {status}</div>
                        <div class="metric-value purple">{emoji} {CLASSES[pred]}</div>
                        <div class="metric-label">Confiance : {conf*100:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                    if not correct:
                        st.caption(f"Réel : {EMOJIS[label]} {CLASSES[label]}")

    with tab2:
        uploaded = st.file_uploader("Upload une image (28x28 niveaux de gris)", type=["png", "jpg", "jpeg"])

        if uploaded:
            img = Image.open(uploaded).convert("L").resize((28, 28))
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.2860,), (0.3530,)),
            ])
            img_tensor = transform(img)
            pred, conf, probs = predire_image(img_tensor)

            col_img, col_result = st.columns([1, 2])

            with col_img:
                st.image(img, caption="Image uploadée", width=200)

            with col_result:
                st.markdown(f"""
                <div class="result-card">
                    <div class="metric-label">CLASSIFICATION</div>
                    <div class="result-class">{EMOJIS[pred]} {CLASSES[pred]}</div>
                    <div class="result-conf">Confiance : {conf*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("**Probabilités par classe :**")
                sorted_idx = np.argsort(probs)[::-1]
                for idx in sorted_idx[:5]:
                    pct = probs[idx] * 100
                    st.markdown(f"""
                    <div class="prob-bar-container" style="display:flex; justify-content:space-between;">
                        <span class="prob-label">{EMOJIS[idx]} {CLASSES[idx]}</span>
                        <span class="prob-value">{pct:.1f}%</span>
                    </div>
                    """, unsafe_allow_html=True)

    # Stats
    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="metric-card"><div class="metric-label">Architecture</div><div class="metric-value purple">CNN 3 couches</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><div class="metric-label">Paramètres</div><div class="metric-value green">422,474</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><div class="metric-label">Dataset</div><div class="metric-value purple">70,000 images</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="metric-card"><div class="metric-label">Catégories</div><div class="metric-value green">10 classes</div></div>', unsafe_allow_html=True)