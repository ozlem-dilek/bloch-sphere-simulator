import math
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
import streamlit as st


def _normalize_state(psi: np.ndarray) -> np.ndarray:
    psi = np.asarray(psi, dtype=np.complex128).reshape((2,))
    n = np.linalg.norm(psi)
    if n == 0:
        return np.array([1.0 + 0j, 0.0 + 0j], dtype=np.complex128)
    return psi / n


def state_from_angles(theta: float, phi: float) -> np.ndarray:
    # |ψ> = cos(θ/2)|0> + e^{iφ} sin(θ/2)|1>
    return _normalize_state(
        np.array(
            [math.cos(theta / 2.0), np.exp(1j * phi) * math.sin(theta / 2.0)],
            dtype=np.complex128,
        )
    )


def bloch_vector_from_state(psi: np.ndarray) -> np.ndarray:
    psi = _normalize_state(psi)
    a, b = psi[0], psi[1]
    x = 2.0 * np.real(np.conjugate(a) * b)
    y = 2.0 * np.imag(np.conjugate(a) * b)
    z = (np.abs(a) ** 2) - (np.abs(b) ** 2)
    return np.array([x, y, z], dtype=float)


def angles_from_bloch(v: np.ndarray) -> tuple[float, float]:
    x, y, z = map(float, v)
    zc = max(-1.0, min(1.0, z))
    theta = math.acos(zc)
    phi = math.atan2(y, x)
    return theta, phi


def density_matrix(psi: np.ndarray) -> np.ndarray:
    psi = _normalize_state(psi).reshape((2, 1))
    return psi @ np.conjugate(psi.T)


def apply_unitary(psi: np.ndarray, u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.complex128).reshape((2, 2))
    return _normalize_state(u @ _normalize_state(psi))


def gate_matrix(name: str) -> np.ndarray:
    I = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    H = (1.0 / math.sqrt(2.0)) * np.array([[1, 1], [1, -1]], dtype=np.complex128)
    S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    T = np.array([[1, 0], [0, np.exp(1j * math.pi / 4)]], dtype=np.complex128)

    gates = {"I": I, "X": X, "Y": Y, "Z": Z, "H": H, "S": S, "T": T}
    return gates[name]


def rotation_matrix(axis: str, angle: float) -> np.ndarray:
    # Rn(α) = exp(-i α/2 σn)
    c = math.cos(angle / 2.0)
    s = math.sin(angle / 2.0)
    I = np.eye(2, dtype=np.complex128)
    if axis == "x":
        sigma = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    elif axis == "y":
        sigma = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    elif axis == "z":
        sigma = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    else:
        raise ValueError("axis must be x, y, or z")
    return c * I - 1j * s * sigma


def axis_angle_unitary(axis_vec: np.ndarray, angle: float) -> np.ndarray:
    # U = exp(-i angle/2 * (n·σ))
    n = np.asarray(axis_vec, dtype=float).reshape((3,))
    norm = float(np.linalg.norm(n))
    if norm == 0:
        return np.eye(2, dtype=np.complex128)
    n = n / norm
    nx, ny, nz = map(float, n)
    sigma_x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sigma_y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sigma_z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    n_sigma = nx * sigma_x + ny * sigma_y + nz * sigma_z
    c = math.cos(angle / 2.0)
    s = math.sin(angle / 2.0)
    return c * np.eye(2, dtype=np.complex128) - 1j * s * n_sigma


@dataclass(frozen=True)
class SphereStyle:
    sphere_opacity: float
    show_axes: bool
    show_equator: bool
    show_meridians: bool
    show_grid: bool


def bloch_figure(v: np.ndarray, style: SphereStyle) -> go.Figure:
    v = np.asarray(v, dtype=float).reshape((3,))
    r = 1.0

    # Sphere mesh
    u = np.linspace(0, 2 * math.pi, 80)
    w = np.linspace(0, math.pi, 40)
    uu, ww = np.meshgrid(u, w)
    xs = r * np.cos(uu) * np.sin(ww)
    ys = r * np.sin(uu) * np.sin(ww)
    zs = r * np.cos(ww)

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=xs,
            y=ys,
            z=zs,
            opacity=style.sphere_opacity,
            showscale=False,
            colorscale=[[0, "rgb(230,230,240)"], [1, "rgb(210,210,230)"]],
            hoverinfo="skip",
        )
    )

    # Axes
    if style.show_axes:
        axis_color = "rgb(40,40,60)"
        for ax in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
            x2, y2, z2 = ax
            fig.add_trace(
                go.Scatter3d(
                    x=[-x2, x2],
                    y=[-y2, y2],
                    z=[-z2, z2],
                    mode="lines",
                    line=dict(color=axis_color, width=4),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        # Labels
        fig.add_trace(
            go.Scatter3d(
                x=[1.15, 0, 0],
                y=[0, 1.15, 0],
                z=[0, 0, 1.15],
                mode="text",
                text=["X", "Y", "Z"],
                textfont=dict(size=16, color=axis_color),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Equator & meridians
    if style.show_equator:
        t = np.linspace(0, 2 * math.pi, 240)
        fig.add_trace(
            go.Scatter3d(
                x=np.cos(t),
                y=np.sin(t),
                z=np.zeros_like(t),
                mode="lines",
                line=dict(color="rgba(80,80,110,0.55)", width=3),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    if style.show_meridians:
        t = np.linspace(0, math.pi, 180)
        p = np.linspace(0, 2 * math.pi, 6, endpoint=False)
        for phi in p:
            fig.add_trace(
                go.Scatter3d(
                    x=np.cos(phi) * np.sin(t),
                    y=np.sin(phi) * np.sin(t),
                    z=np.cos(t),
                    mode="lines",
                    line=dict(color="rgba(80,80,110,0.22)", width=2),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    # State vector arrow
    vx, vy, vz = map(float, v)
    fig.add_trace(
        go.Cone(
            x=[0],
            y=[0],
            z=[0],
            u=[vx],
            v=[vy],
            w=[vz],
            anchor="tail",
            sizemode="absolute",
            sizeref=0.45,
            colorscale=[[0, "rgb(20,120,240)"], [1, "rgb(20,120,240)"]],
            showscale=False,
            hovertemplate="Bloch v = (%{u:.3f}, %{v:.3f}, %{w:.3f})<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[vx],
            y=[vy],
            z=[vz],
            mode="markers",
            marker=dict(size=6, color="rgb(20,120,240)"),
            hovertemplate="Uç: (%{x:.3f}, %{y:.3f}, %{z:.3f})<extra></extra>",
            showlegend=False,
        )
    )

    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        scene=dict(
            xaxis=dict(visible=False, showgrid=style.show_grid, range=[-1.2, 1.2]),
            yaxis=dict(visible=False, showgrid=style.show_grid, range=[-1.2, 1.2]),
            zaxis=dict(visible=False, showgrid=style.show_grid, range=[-1.2, 1.2]),
            aspectmode="cube",
        ),
    )
    return fig


def _fmt_complex(z: complex, digits: int = 6) -> str:
    re = float(np.real(z))
    im = float(np.imag(z))
    if abs(im) < 10 ** (-digits):
        return f"{re:.{digits}f}"
    sign = "+" if im >= 0 else "-"
    return f"{re:.{digits}f} {sign} {abs(im):.{digits}f}i"


def main() -> None:
    st.set_page_config(page_title="Bloch Sphere Simulator", layout="wide")
    st.title("Bloch Sphere Simulator (Tek Qubit)")

    if "psi" not in st.session_state:
        st.session_state.psi = state_from_angles(theta=math.pi / 3, phi=math.pi / 4)

    left, right = st.columns([1.35, 1.0], gap="large")

    with right:
        st.subheader("Kontrol Paneli")

        input_mode = st.segmented_control(
            "Durum Girişi",
            options=["Açılar (θ, φ)", "Genlikler (α, β)"],
            default="Açılar (θ, φ)",
        )

        if input_mode == "Açılar (θ, φ)":
            v_now = bloch_vector_from_state(st.session_state.psi)
            th0, ph0 = angles_from_bloch(v_now)

            theta = st.slider("θ (0..π)", 0.0, float(math.pi), float(th0), step=0.001)
            phi = st.slider("φ (-π..π)", float(-math.pi), float(math.pi), float(ph0), step=0.001)
            if st.button("Açıları uygula", use_container_width=True):
                st.session_state.psi = state_from_angles(theta, phi)
        else:
            psi = _normalize_state(st.session_state.psi)
            a0, b0 = psi[0], psi[1]

            st.caption("Not: Global faz fiziksel olarak önemsizdir; yine de genliklerden hesapta yer alır.")
            col1, col2 = st.columns(2)
            with col1:
                a_re = st.number_input("Re(α)", value=float(np.real(a0)), step=0.01, format="%.6f")
                a_im = st.number_input("Im(α)", value=float(np.imag(a0)), step=0.01, format="%.6f")
            with col2:
                b_re = st.number_input("Re(β)", value=float(np.real(b0)), step=0.01, format="%.6f")
                b_im = st.number_input("Im(β)", value=float(np.imag(b0)), step=0.01, format="%.6f")
            if st.button("Genlikleri uygula (normalize)", use_container_width=True):
                st.session_state.psi = _normalize_state(
                    np.array([a_re + 1j * a_im, b_re + 1j * b_im], dtype=np.complex128)
                )

        st.divider()
        st.subheader("Kapılar / Rotasyonlar")

        gate_kind = st.selectbox(
            "İşlem tipi",
            ["Temel Kapı", "Eksen Rotasyonu (Rx/Ry/Rz)", "Özel Eksen + Açı"],
        )

        if gate_kind == "Temel Kapı":
            gname = st.selectbox("Kapı", ["I", "X", "Y", "Z", "H", "S", "T"])
            if st.button("Uygula", use_container_width=True):
                st.session_state.psi = apply_unitary(st.session_state.psi, gate_matrix(gname))
        elif gate_kind == "Eksen Rotasyonu (Rx/Ry/Rz)":
            axis = st.selectbox("Eksen", ["x", "y", "z"])
            angle = st.slider("Açı (radyan)", float(-2 * math.pi), float(2 * math.pi), 0.0, step=0.001)
            if st.button("Rotasyonu uygula", use_container_width=True):
                st.session_state.psi = apply_unitary(st.session_state.psi, rotation_matrix(axis, angle))
        else:
            ax1, ax2, ax3 = st.columns(3)
            with ax1:
                nx = st.number_input("n_x", value=1.0, step=0.1, format="%.6f")
            with ax2:
                ny = st.number_input("n_y", value=0.0, step=0.1, format="%.6f")
            with ax3:
                nz = st.number_input("n_z", value=0.0, step=0.1, format="%.6f")
            angle = st.slider("Açı (radyan)", float(-2 * math.pi), float(2 * math.pi), 0.0, step=0.001)
            if st.button("Özel rotasyonu uygula", use_container_width=True):
                st.session_state.psi = apply_unitary(
                    st.session_state.psi, axis_angle_unitary(np.array([nx, ny, nz]), angle)
                )

        st.divider()
        st.subheader("Görselleştirme")
        sphere_opacity = st.slider("Küre opaklığı", 0.05, 0.9, 0.25, step=0.01)
        show_axes = st.toggle("Eksenleri göster", value=True)
        show_equator = st.toggle("Ekvatoru göster", value=True)
        show_meridians = st.toggle("Meridyenleri göster", value=True)
        show_grid = st.toggle("Izgara (grid)", value=False)

        st.divider()
        st.subheader("Hızlı işlemler")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("|0⟩", use_container_width=True):
                st.session_state.psi = np.array([1.0 + 0j, 0.0 + 0j], dtype=np.complex128)
        with c2:
            if st.button("|1⟩", use_container_width=True):
                st.session_state.psi = np.array([0.0 + 0j, 1.0 + 0j], dtype=np.complex128)
        if st.button("Rastgele saf durum", use_container_width=True):
            # Haar-random qubit
            u1, u2 = np.random.rand(), np.random.rand()
            theta = math.acos(1 - 2 * u1)
            phi = 2 * math.pi * u2
            st.session_state.psi = state_from_angles(theta, phi)

    with left:
        v = bloch_vector_from_state(st.session_state.psi)
        style = SphereStyle(
            sphere_opacity=sphere_opacity,
            show_axes=show_axes,
            show_equator=show_equator,
            show_meridians=show_meridians,
            show_grid=show_grid,
        )
        fig = bloch_figure(v, style)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True})

        st.subheader("Durum Özeti")
        psi = _normalize_state(st.session_state.psi)
        a, b = psi[0], psi[1]
        th, ph = angles_from_bloch(v)
        rho = density_matrix(psi)

        colA, colB, colC = st.columns(3)
        with colA:
            st.markdown("**|ψ⟩ (normalize)**")
            st.code(f"α = {_fmt_complex(a)}\nβ = {_fmt_complex(b)}")
        with colB:
            st.markdown("**Bloch v = (x, y, z)**")
            st.code(f"x = {v[0]:.6f}\ny = {v[1]:.6f}\nz = {v[2]:.6f}")
        with colC:
            st.markdown("**Açılar (θ, φ)**")
            st.code(f"θ = {th:.6f} rad\nφ = {ph:.6f} rad")

        st.markdown("**Yoğunluk matrisi ρ = |ψ⟩⟨ψ|**")
        st.code(
            "\n".join(
                [
                    f"[{_fmt_complex(rho[0,0])}, {_fmt_complex(rho[0,1])}]",
                    f"[{_fmt_complex(rho[1,0])}, {_fmt_complex(rho[1,1])}]",
                ]
            )
        )


if __name__ == "__main__":
    main()

