
import streamlit as st
import numpy as np
import plotly.graph_objects as go
from scipy.signal import welch

st.set_page_config(
    page_title="WaveLab-X",
    page_icon="📡",
    layout="wide"
)

st.title("WaveLab-X")
st.header("Wireless Communication System Modeling and Simulation")
st.write("FI1940 | Anna University | Regulation 2021")

st.sidebar.header("Simulation Parameters")

modulation = st.sidebar.selectbox(
    "Digital Modulation", ["QPSK", "16-QAM"]
)

channel_type = st.sidebar.selectbox(
    "Wireless Channel", ["AWGN", "Rayleigh", "Rician"]
)

snr_db = st.sidebar.slider("SNR (dB)", -5, 35, 15)
nfft = st.sidebar.selectbox("OFDM Subcarriers", [32, 64, 128, 256], index=1)
num_symbols = st.sidebar.slider("Number of OFDM Symbols", 50, 500, 150, step=50)
multipath = st.sidebar.slider("Multipath Taps", 1, 12, 4)
cp_length = st.sidebar.slider("Cyclic Prefix Length", 8, 32, 16)
rician_k = st.sidebar.slider("Rician K Factor", 0.0, 15.0, 5.0)
seed = st.sidebar.number_input("Random Seed", 0, 999999, 42)

run = st.sidebar.button("Run Simulation", type="primary")


# MODULATION ENGINE

def create_constellation(name):
    m = 4 if name == "QPSK" else 16
    k = int(np.log2(m))
    side = int(np.sqrt(m))

    constellation = []

    for i in range(m):
        i_bits = i >> (k // 2)
        q_bits = i & ((1 << (k // 2)) - 1)

        gray_i = i_bits ^ (i_bits >> 1)
        gray_q = q_bits ^ (q_bits >> 1)

        real = 2 * gray_i - (side - 1)
        imag = 2 * gray_q - (side - 1)

        constellation.append(complex(real, imag))

    constellation = np.array(constellation)
    constellation /= np.sqrt(np.mean(np.abs(constellation) ** 2))

    return constellation, k


def modulate(bits, constellation, k):
    groups = bits.reshape(-1, k)
    indexes = groups.dot(1 << np.arange(k - 1, -1, -1))
    return constellation[indexes]


def demodulate(symbols, constellation, k):
    distances = np.abs(
        symbols[:, None] - constellation[None, :]
    ) ** 2

    indexes = np.argmin(distances, axis=1)

    return (
        (indexes[:, None] >> np.arange(k - 1, -1, -1)) & 1
    ).astype(int).reshape(-1)


# CHANNEL ENGINE

def generate_channel(rng, taps, channel_type, k_factor):
    power = np.exp(-np.arange(taps))
    power /= np.sum(power)

    h = (
        rng.normal(size=taps)
        + 1j * rng.normal(size=taps)
    ) / np.sqrt(2)

    h *= np.sqrt(power)

    if channel_type == "Rician":
        los = np.zeros(taps, dtype=complex)
        los[0] = 1.0

        K = 10 ** (k_factor / 10)

        h = (
            np.sqrt(K / (K + 1)) * los
            + np.sqrt(1 / (K + 1)) * h
        )

    return h


# SIMULATION ENGINE

def simulate(params):
    rng = np.random.default_rng(params["seed"])

    modulation = params["modulation"]
    channel_type = params["channel"]
    snr = params["snr"]

    nfft = params["nfft"]
    num_symbols = params["symbols"]
    cp = params["cp"]

    taps = min(params["taps"], cp + 1)

    constellation, k = create_constellation(modulation)

    total_bits = num_symbols * nfft * k

    tx_bits = rng.integers(0, 2, total_bits)

    tx_qam = modulate(tx_bits, constellation, k)

    tx_grid = tx_qam.reshape(num_symbols, nfft)

    # OFDM modulation
    tx_time = np.fft.ifft(tx_grid, axis=1, norm="ortho")

    # Cyclic prefix
    tx_cp = np.concatenate(
        [tx_time[:, -cp:], tx_time],
        axis=1
    )

    # Noise
    eb_n0 = 10 ** (snr / 10)
    noise_variance = 1 / (k * eb_n0)

    rx_grid = np.zeros_like(tx_grid)

    channel_response = np.zeros(
        (num_symbols, nfft),
        dtype=complex
    )

    all_noise = []

    previous_h = None
    correlation = 0.90

    for i in range(num_symbols):

        h_new = generate_channel(
            rng, taps, channel_type, params["rician_k"]
        )

        if channel_type != "AWGN":
            if previous_h is None:
                h = h_new
            else:
                h = (
                    correlation * previous_h
                    + np.sqrt(1 - correlation**2) * h_new
                )

            previous_h = h
        else:
            h = np.zeros(taps, dtype=complex)
            h[0] = 1.0

        h /= np.sqrt(np.sum(np.abs(h) ** 2))

        # Multipath channel
        convolved = np.convolve(tx_cp[i], h)

        received = convolved[cp:cp + nfft]

        # Gaussian noise
        noise = np.sqrt(noise_variance / 2) * (
            rng.normal(size=nfft)
            + 1j * rng.normal(size=nfft)
        )

        all_noise.append(noise)

        noisy = received + noise

        # OFDM demodulation
        rx_grid[i] = np.fft.fft(noisy, norm="ortho")

        channel_response[i] = np.fft.fft(h, n=nfft)

    # Ideal channel knowledge for baseline equalization
    equalized = rx_grid / (channel_response + 1e-10)

    # Demodulation
    rx_bits = demodulate(
        equalized.flatten(),
        constellation,
        k
    )

    # Performance estimation
    errors = np.count_nonzero(tx_bits != rx_bits)
    ber = errors / total_bits

    tx_power = np.mean(np.abs(tx_time) ** 2)
    rx_power = np.mean(np.abs(rx_grid) ** 2)

    noise_array = np.array(all_noise)
    measured_noise = np.mean(np.abs(noise_array) ** 2)

    measured_snr = 10 * np.log10(
        max(tx_power, 1e-15) / max(measured_noise, 1e-15)
    )

    equalization_error = np.mean(
        np.abs(equalized - tx_grid) ** 2
    )

    evm = np.sqrt(equalization_error) * 100

    # PSD estimation
    signal = tx_time.flatten()

    frequencies, psd = welch(
        signal,
        nperseg=min(256, len(signal)),
        return_onesided=False,
        scaling="density"
    )

    frequencies = np.fft.fftshift(frequencies)
    psd = np.fft.fftshift(psd)

    psd_db = 10 * np.log10(np.maximum(psd, 1e-15))

    return {
        "bits": total_bits,
        "errors": errors,
        "ber": ber,
        "tx_grid": tx_grid,
        "rx_grid": rx_grid,
        "equalized": equalized,
        "constellation": constellation,
        "psd_freq": frequencies,
        "psd": psd_db,
        "tx_power": tx_power,
        "rx_power": rx_power,
        "noise": measured_noise,
        "snr": measured_snr,
        "evm": evm,
        "channel_response": np.mean(
            np.abs(channel_response), axis=0
        ),
        "tx_time": tx_time
    }


# PARAMETERS

params = {
    "modulation": modulation,
    "channel": channel_type,
    "snr": snr_db,
    "nfft": nfft,
    "symbols": num_symbols,
    "taps": multipath,
    "cp": cp_length,
    "rician_k": rician_k,
    "seed": seed
}


# RUN SIMULATION

if run or "simulation" not in st.session_state:
    with st.spinner("Simulating wireless communication system..."):
        st.session_state.simulation = simulate(params)
        st.session_state.params = params

result = st.session_state.simulation
params = st.session_state.params


# PERFORMANCE DASHBOARD

st.header("Simulation Performance")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Bit Error Rate", f"{result['ber']:.6f}")
c2.metric("Bit Errors", f"{result['errors']:,}")
c3.metric("Measured SNR", f"{result['snr']:.2f} dB")
c4.metric("EVM", f"{result['evm']:.2f}%")

st.write("Total transmitted bits:", result["bits"])
st.write("Modulation:", params["modulation"])
st.write("Channel:", params["channel"])

st.divider()


# CONSTELLATION DIAGRAM

st.header("1. Constellation Diagram")

tx = result["tx_grid"].flatten()
rx = result["equalized"].flatten()

sample_count = min(1500, len(tx))

fig = go.Figure()

fig.add_trace(go.Scattergl(
    x=tx[:sample_count].real,
    y=tx[:sample_count].imag,
    mode="markers",
    name="Transmitted"
))

fig.add_trace(go.Scattergl(
    x=rx[:sample_count].real,
    y=rx[:sample_count].imag,
    mode="markers",
    name="Received"
))

fig.update_layout(
    title="Transmitted and Received Constellation",
    xaxis_title="In-phase",
    yaxis_title="Quadrature",
    height=450
)

st.plotly_chart(fig, use_container_width=True)


# SIGNAL ANALYSIS

st.header("2. Signal Analysis")

col1, col2 = st.columns(2)

with col1:
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        y=result["tx_time"][0].real,
        mode="lines",
        name="In-phase"
    ))

    fig.add_trace(go.Scatter(
        y=result["tx_time"][0].imag,
        mode="lines",
        name="Quadrature"
    ))

    fig.update_layout(
        title="OFDM Time Domain Signal",
        xaxis_title="Sample Index",
        yaxis_title="Amplitude"
    )

    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=result["psd_freq"],
        y=result["psd"],
        mode="lines",
        name="PSD"
    ))

    fig.update_layout(
        title="Power Spectral Density",
        xaxis_title="Normalized Frequency",
        yaxis_title="PSD (dB)"
    )

    st.plotly_chart(fig, use_container_width=True)


# CHANNEL ANALYSIS

st.header("3. Wireless Channel Analysis")

col1, col2 = st.columns(2)

with col1:
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        y=result["channel_response"],
        mode="lines",
        name="Channel Response"
    ))

    fig.update_layout(
        title="Frequency Domain Channel Response",
        xaxis_title="Subcarrier",
        yaxis_title="Magnitude"
    )

    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        y=np.abs(result["tx_grid"][0]),
        mode="lines",
        name="Transmitted"
    ))

    fig.add_trace(go.Scatter(
        y=np.abs(result["rx_grid"][0]),
        mode="lines",
        name="Received"
    ))

    fig.update_layout(
        title="Transmitted vs Received Signal",
        xaxis_title="Subcarrier",
        yaxis_title="Magnitude"
    )

    st.plotly_chart(fig, use_container_width=True)


# BER VS SNR

st.header("4. BER Performance Analysis")

st.write(
    "Independent Monte Carlo simulations are performed "
    "at different SNR values."
)

if st.button("Generate BER vs SNR Curve"):

    snr_values = [0, 5, 10, 15, 20, 25, 30]
    ber_values = []

    progress = st.progress(0)

    for index, value in enumerate(snr_values):
        test_params = params.copy()
        test_params["snr"] = value

        test_result = simulate(test_params)

        ber_values.append(
            max(
                test_result["ber"],
                1 / test_result["bits"]
            )
        )

        progress.progress(
            (index + 1) / len(snr_values)
        )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=snr_values,
        y=ber_values,
        mode="lines+markers",
        name="Simulated BER"
    ))

    fig.update_layout(
        title="Bit Error Rate vs SNR",
        xaxis_title="SNR (dB)",
        yaxis_title="BER",
        yaxis_type="log",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)


# PARAMETER ESTIMATION

st.header("5. Parameter Estimation")

p1, p2, p3 = st.columns(3)

p1.metric("Average Transmitted Power", f"{result['tx_power']:.5f}")
p2.metric("Average Received Power", f"{result['rx_power']:.5f}")
p3.metric("Estimated Noise Power", f"{result['noise']:.6f}")


# SIMULATION REPORT

st.header("6. Simulation Report")

report = f"""
WAVELAB-X SIMULATION REPORT
============================

Project: Wireless Communication System Simulation
Subject: FI1940

Modulation       : {params['modulation']}
Channel          : {params['channel']}
SNR              : {params['snr']} dB

Subcarriers      : {params['nfft']}
OFDM Symbols     : {params['symbols']}

Multipath Taps   : {params['taps']}
Cyclic Prefix    : {params['cp']}

Total Bits       : {result['bits']}
Bit Errors       : {result['errors']}

BER              : {result['ber']:.8f}
Measured SNR     : {result['snr']:.4f} dB
EVM              : {result['evm']:.4f} %

Average TX Power : {result['tx_power']:.6f}
Average RX Power : {result['rx_power']:.6f}
Noise Power      : {result['noise']:.8f}

Simulation completed.
"""

st.download_button(
    "Download Simulation Report",
    report,
    file_name="WaveLabX_Report.txt",
    mime="text/plain"
)

st.success("WaveLab-X simulation completed successfully.")

st.caption(
    "Mathematical wireless communication simulation. "
    "No external datasets or pretrained models are used."
)
