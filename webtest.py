import base64
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from matplotlib.patches import Patch

import ndvi_history
from georef import GridGeoref
from i18n import N_, _, init_language, language_selector
from ndvi import get_landsat_ndvi_and_temp_matrix
from sim_class import simModel
from simulation import create_polygon, plot_overlay
from unet import (
    _fit_grid,
    _window_from_reports,
    build_inputs,
    load_unet,
)

# Ship exactly these four checkpoints in the repo, all with window_size=6.
# Keys are the forecast horizon k each model was trained for.
MODELS = {
    1: "models/unet_h1_w6.pth",
    2: "models/unet_h2_w6.pth",
    3: "models/unet_h3_w6.pth",
    4: "models/unet_h4_w6.pth",
}
WINDOW_SIZE = 6  # shared across all four

# simModel is created in preallocated mode, which requires a fixed maximum
# number of days up front. Users can still step the sim in chunks; if they try
# to exceed this, sim.step raises IndexError and the app shows an error.
MAX_SIM_DAYS = 365

st.set_page_config(layout="wide")

# Choose the UI language (from ?lang=xx or the picker) before any text is drawn.
init_language()

# Labels from ndvi_history.METHOD_NAMES, marked here so they are extracted for
# translation; they are translated where they are displayed.
_METHOD_NAME_STRINGS = (
    N_("none"),
    N_("seasonal + recent change"),
    N_("recent trend"),
    N_("same month last year"),
    N_("last valid month"),
    N_("image median"),
)

@st.cache_resource
def get_unet(horizon):
    """Load one model per horizon and cache it across sessions."""
    path = MODELS.get(horizon)
    if path is None:
        return None, None
    p = Path(path)
    if not p.exists():
        return None, None
    model, ckpt = load_unet(str(p), device="cpu")
    model.eval()
    return model, ckpt


# Show the popup on first load
if "show_popup" not in st.session_state:
    st.session_state.show_popup = True


@st.dialog(_("What is this?"), dismissible=False)
def quick_test_popup():
    # Language picker inside the popup, so visitors can read it before
    # agreeing. A change reruns the whole app so the title updates too.
    if language_selector(key="language_selector_popup"):
        st.rerun()

    st.markdown(_(
        "This page lets you watch a crop disease spread across a real "
        "agricultural field and see an AI model try to predict where it will "
        "go next."
    ))

    st.markdown("**" + _("What's real and what's simulated") + "**")
    st.markdown(
        "- " + _("The vegetation map comes from real satellite imagery at the "
                 "location you choose.") + "\n"
        "- " + _("The disease outbreak is simulated. You control how fast it "
                 "spreads, how wind carries it, and detection rates.") + "\n"
        "- " + _("The AI forecast is a neural network trained on hundreds of "
                 "simulated outbreaks. It only sees the detection reports, not "
                 "the true infection, and predicts where the outbreak will be "
                 "in the next 1 to 4 days.")
    )

    st.markdown(_(
        "[Check out this video]({url}) for a step-by-step walkthrough."
    ).format(url="https://youtu.be/Y1aokfLRu8k"))

    st.warning(
        _("This is a research demo, not a real outbreak warning system.")
        + "\n\n"
        + _("All disease spread shown on this page is simulated.")
        + "\n\n"
        + _("NDVI images will be cropped to 80x80 grids for model inputs")
    )
    agreed = st.checkbox(_("I understand that this website is a demo"))

    if st.button(_("Close"), disabled=not agreed):
        st.session_state.show_popup = False
        st.rerun()


# Open the dialog if the flag is True
if st.session_state.show_popup:
    quick_test_popup()


# -----------------------------------------------------------------------------
# UNet prediction / comparison
# -----------------------------------------------------------------------------
def run_unet_prediction(horizon, threshold=0.5):
    """
    Run one model (chosen by horizon k) on the current simulation state
    and display its k-day forecast.
    """
    model, ckpt = get_unet(horizon)
    if model is None:
        st.error(
            _("Model for horizon {horizon} not found at {path}. "
              "Add the .pth file to the models/ folder.").format(
                horizon=horizon, path=MODELS[horizon]
            )
        )
        return

    sim = st.session_state.get("sim")
    if sim is None:
        st.warning(
            _("No simulation yet. Click '{button}' and run some timesteps "
              "first.").format(button=_("Initialize Spreading Capabilities"))
        )
        return

    reports = sim.report_grids
    if reports.shape[0] < WINDOW_SIZE:
        st.warning(
            _("Need at least {needed} simulated days to build the model "
              "input; have {have}. Run the simulation longer.").format(
                needed=WINDOW_SIZE, have=reports.shape[0]
            )
        )
        return

    info = ckpt["training_info"]
    cfg = ckpt["model_config"]
    k = cfg.get("n_horizons", horizon)
    target_size = tuple(info.get("target_size", (80, 80)))
    subtract_one = info.get("subtract_one", True)
    log1p_window = info.get("log1p_window", True)

    ndvi = sim.ndvi

    window = _window_from_reports(reports, WINDOW_SIZE).astype(np.int32)
    th, tw = target_size
    ndvi_fit = _fit_grid(ndvi, th, tw, pad_value=0.0)
    window_fit = _fit_grid(window, th, tw, pad_value=0)

    if subtract_one:
        m = window_fit > 0
        window_fit = window_fit.copy()
        window_fit[m] -= 1

    x_seq = build_inputs(ndvi_fit, window_fit, log1p_window=log1p_window)

    with torch.no_grad():
        logits_list = model(x_seq)
    probs = torch.sigmoid(torch.stack(logits_list)).cpu().numpy()  # (D, k, H, W)

    t = probs.shape[0] - 1
    current_window = window_fit[t]
    current_I = _fit_grid(sim.I, th, tw, 0.0)

    # --- figure ---
    fig, axes = plt.subplots(2, k + 2, figsize=(3 * (k + 2), 6.5))

    ax = axes[0, 0]
    im = ax.imshow(current_window, cmap="Greys", origin="upper")
    ax.set_title(
        _("window input (day {day})").format(day=reports.shape[0]), fontsize=10
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([])
    ax.set_yticks([])

    ax = axes[0, 1]
    im = ax.imshow(current_I, cmap="hot", vmin=0, vmax=1, origin="upper")
    ax.set_title(_("current infected (sim)"), fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([])
    ax.set_yticks([])

    for c in range(k):
        ax = axes[0, c + 2]
        im = ax.imshow(probs[t, c], cmap="hot", vmin=0, vmax=1, origin="upper")
        ax.set_title(
            _("pred +{day}  (m={mean})").format(
                day=c + 1, mean=f"{probs[t, c].mean():.3f}"
            ),
            fontsize=10,
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks([])
        ax.set_yticks([])

    ax = axes[1, 0]
    ax.imshow(
        (current_window > 0).astype(float), cmap="Greys", vmin=0, vmax=1, origin="upper"
    )
    ax.set_title(_("reported cells"), fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

    ax = axes[1, 1]
    ax.imshow(current_I, cmap="hot", vmin=0, vmax=1, origin="upper")
    ax.set_title(_("infected truth"), fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

    for c in range(k):
        ax = axes[1, c + 2]
        mask = (probs[t, c] > threshold).astype(float)
        ax.imshow(mask, cmap="hot", vmin=0, vmax=1, origin="upper")
        ax.set_title(
            _("mask +{day}  ({pct}%)").format(
                day=c + 1, pct=f"{mask.mean() * 100:.1f}"
            ),
            fontsize=10,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        _("UNet forecast (horizon k={k}, window={window}, threshold={threshold})")
        .format(k=k, window=WINDOW_SIZE, threshold=threshold),
        fontsize=12,
    )
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("**" + _("Predicted infection coverage by horizon") + "**")
    cols = st.columns(k)
    for c in range(k):
        mask = probs[t, c] > threshold
        cols[c].metric(
            _("+{day} day").format(day=c + 1),
            f"{mask.mean() * 100:.1f}%",
            help=_("mean prob = {prob}").format(prob=f"{probs[t, c].mean():.4f}"),
        )


def run_unet_comparison(threshold=0.5):
    """
    Run every shipped model on the current simulation state and show the
    predicted infection mask for each model's own horizon side by side.
    Because horizon and window size are fixed across models, the input
    tensor is identical for all four; only the head differs.
    """
    sim = st.session_state.get("sim")
    if sim is None:
        st.warning(_("No simulation yet. Initialize and run some timesteps first."))
        return

    reports = sim.report_grids
    if reports.shape[0] < WINDOW_SIZE:
        st.warning(
            _("Need at least {needed} simulated days; have {have}.").format(
                needed=WINDOW_SIZE, have=reports.shape[0]
            )
        )
        return

    ndvi = sim.ndvi
    window = _window_from_reports(reports, WINDOW_SIZE).astype(np.int32)

    # all models share target_size / subtract_one, so use the first one
    first_model, first_ckpt = get_unet(min(MODELS.keys()))
    if first_model is None:
        st.error(_("No models available."))
        return
    info = first_ckpt["training_info"]
    target_size = tuple(info.get("target_size", (80, 80)))
    subtract_one = info.get("subtract_one", True)
    log1p_window = info.get("log1p_window", True)

    th, tw = target_size
    ndvi_fit = _fit_grid(ndvi, th, tw, 0.0)
    window_fit = _fit_grid(window, th, tw, 0)
    if subtract_one:
        m = window_fit > 0
        window_fit = window_fit.copy()
        window_fit[m] -= 1

    x_seq = build_inputs(ndvi_fit, window_fit, log1p_window=log1p_window)

    current_I = _fit_grid(sim.I, th, tw, 0.0)

    rows = []
    for horizon in sorted(MODELS.keys()):
        model, _ = get_unet(horizon)
        if model is None:
            continue
        with torch.no_grad():
            logits_list = model(x_seq)
        probs = torch.sigmoid(torch.stack(logits_list)).cpu().numpy()
        t = probs.shape[0] - 1
        # take the final horizon this model predicts
        pred = probs[t, -1]
        rows.append((horizon, pred, current_I))

    if not rows:
        st.warning(_("No models loaded."))
        return

    fig, axes = plt.subplots(1, len(rows) + 2, figsize=(3 * (len(rows) + 2), 3.5))

    ax = axes[0]
    ax.imshow(current_I, cmap="hot", vmin=0, vmax=1, origin="upper")
    ax.set_title(_("sim truth"), fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

    ax = axes[1]
    ax.imshow(
        (window_fit[-1] > 0).astype(float), cmap="Greys", vmin=0, vmax=1, origin="upper"
    )
    ax.set_title(_("reported"), fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

    for i, (horizon, pred, _) in enumerate(rows):
        ax = axes[i + 2]
        ax.imshow(pred, cmap="hot", vmin=0, vmax=1, origin="upper")
        cov = (pred > threshold).mean() * 100
        ax.set_title(
            _("k={horizon} pred  ({pct}%)").format(horizon=horizon, pct=f"{cov:.1f}"),
            fontsize=10,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(_("Forecast comparison across horizons"), fontsize=12)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Satellite data
# -----------------------------------------------------------------------------
def get_NDVI(lati, longi, dist):
    status_placeholder = st.empty()

    status_placeholder.info(_("Attempting to get data from API..."))

    time.sleep(1)
    try:
        ndvi, temp = get_landsat_ndvi_and_temp_matrix(
            lati, longi, half_side_meters=dist
        )
        st.session_state["ndvi"] = ndvi
        st.session_state["temps"] = temp
        st.write(_("Got Ndvi"))
        st.session_state["lati"] = lati
        st.session_state["long"] = longi
        st.session_state["dist"] = dist
        # New NDVI invalidates any running sim.
        st.session_state.pop("sim", None)
        status_placeholder.success(_("Data Acquired"))
    except Exception as e:
        print(f"An error occurred: {e}")
        status_placeholder.error(
            _("Failed to fetch data. Error {error}").format(error=e)
        )


# -----------------------------------------------------------------------------
# Historic NDVI (ndvi_history.py)
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def fetch_ndvi_history(lati, longi, dist, months, max_cloud):
    """Monthly Landsat history + its GIF, cached per location and settings."""
    history = ndvi_history.get_landsat_ndvi_history(
        lati, longi, half_side_meters=dist, months=months, max_cloud=max_cloud
    )
    return history, ndvi_history.history_gif(history)


def show_gif(data, filename, alt):
    """Inline animated GIF plus a download button (same as combined_apps.py)."""
    encoded = base64.b64encode(data).decode("ascii")
    st.markdown(
        f'<img src="data:image/gif;base64,{encoded}" alt="{alt}" '
        'style="display:block;width:100%;max-width:720px;height:auto;">',
        unsafe_allow_html=True,
    )
    st.download_button(_("Download GIF"), data, filename, "image/gif", key=filename)


def plot_repair(current, predicted, flags, repaired, target_label):
    """Current scene, prediction, flagged pixels and repaired NDVI side by side."""
    cmap = plt.get_cmap("YlGn").copy()
    cmap.set_bad(color="#d3d3d3")
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    panels = [
        (current, _("current scene ({month})").format(month=target_label)),
        (predicted, _("predicted from history ({month})").format(month=target_label)),
        (None, _("flagged pixels")),
        (repaired, _("repaired (sent to sim/U-Net)")),
    ]
    for ax, (arr, title) in zip(axes, panels):
        if arr is None:
            ax.imshow(flags, cmap="Reds", vmin=0, vmax=2, origin="upper",
                      interpolation="nearest")
        else:
            im = ax.imshow(np.ma.masked_invalid(arr), cmap=cmap, vmin=-0.2, vmax=0.8,
                           origin="upper", interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes.tolist(), fraction=0.015, pad=0.01, label="NDVI")
    return fig


# -----------------------------------------------------------------------------
# Simulation
# -----------------------------------------------------------------------------
def init_matrix(spreadability, variance, wind_x, wind_y, magni_mult):
    """
    Build a fresh simModel: dispersal kernel, initial infection, and
    preallocated history/report buffers. Replaces the old manual
    S/I/R + conv_matrix + reports_list bookkeeping.
    """
    status_placeholder = st.empty()
    ndvi = st.session_state["ndvi"]
    status_placeholder.info(_("Calculating Kernel"))

    sim = simModel(
        ndvi=ndvi,
        center_coords=(st.session_state["lati"], st.session_state["long"]),
        dist_per_grid=15,
        fp=0.01,
        fn=0.01,
        beta=st.session_state["beta"],
        gamma=st.session_state["gamma"],
        total_steps=MAX_SIM_DAYS,
    )

    # simModel.createMatrix does exactly what generate_wind_kernel used to.
    sim.createMatrix(
        radius=int(spreadability),
        sigma=variance,
        wind_x=wind_x * magni_mult,
        wind_y=-wind_y * magni_mult,
    )

    # Place one infected cell in the middle third of the grid (same behaviour
    # as start_SIR_random_middle) and build the lat/lon lookup matrix.
    sim.initSim(mode="middle")

    st.session_state["sim"] = sim
    st.session_state["var"] = variance
    st.session_state["spread"] = spreadability
    st.session_state["wind_x"] = wind_x
    st.session_state["wind_y"] = wind_y
    st.session_state["magni_mult"] = magni_mult

    status_placeholder.success(_("Finished"))
    ndvi = st.session_state["ndvi"]
    print(ndvi.min(), (ndvi < 0).sum(), ndvi.shape)


def simulate_steps(timestep):
    """
    Advance the current simModel by `timestep` days. Report grids and history
    are written internally by sim.step -> sim._single_step, so this function
    only needs to render the SIR composite figure.
    """
    status_placeholder = st.empty()
    sim = st.session_state["sim"]
    status_placeholder.info(_("Starting"))

    try:
        sim.step(steps=int(timestep))
    except IndexError as e:
        # simModel preallocates history/report buffers; stepping past
        # total_steps raises IndexError.
        status_placeholder.error(
            _("Reached the preallocated simulation length ({days} days): "
              "{error}").format(days=MAX_SIM_DAYS, error=e)
        )
        return

    status_placeholder.success(_("Finished"))

    rgb_grid = np.stack([sim.I, sim.R, sim.S], axis=-1)

    fig2, ax2 = plt.subplots(figsize=(8, 8))

    ax2.imshow(rgb_grid, origin="upper")

    ax2.set_title(_("Current simulation"), fontsize=14, pad=15)
    ax2.axis("off")

    legend_elements = [
        Patch(facecolor="blue", label=_("Susceptible (S)")),
        Patch(facecolor="red", label=_("Infectious (I)")),
        Patch(facecolor="green", label=_("Recovered (R)")),
    ]

    ax2.legend(handles=legend_elements, loc="upper right", bbox_to_anchor=(1.15, 1))

    fig2.tight_layout()
    st.session_state["Simulation_graph"] = fig2
    st.session_state["Simulation_ax"] = ax2


# Hides the declaration block of the website
def toggle_layout():
    st.session_state.show_all = not st.session_state.show_all


with st.sidebar:
    language_selector(key="language_selector_sidebar")

st.title(_("NDVI Based Crop SIR Simulation"))

with st.expander(_("About this app"), expanded=True):
    st.write(_(
        "NDVI is Normalized Difference Vegetation Index. NDVI is a measurement "
        "comparing the difference between near infrared and red light divided "
        "by their sum. This is a helpful approximation for how dense an area's "
        "vegetation is, since healthy plants absorb most visible red light and "
        "reflect a large amount of near-infrared light. See more about NDVI "
        "[here]({url})."
    ).format(url="https://www.earthdata.nasa.gov/topics/land-surface/"
                 "normalized-difference-vegetation-index-ndvi"))


# code block below is to make sure the variables are saved when the declaration code is toggled
# functionally an api :)
PARAM_DEFAULTS = {
    "wind_x":    0.0,          # float
    "wind_y":    0.0,          # float
    "magni_mult": 1.0,         # float
    "beta":      0.3,          # float
    "gamma":     0.0,          # float
    "show_all":  True,         # bool
    "lati":      37.498056,    # float
    "long":     -120.812583,   # float
    "dist":      3000,         # int
    "spread":    5,            # int
    "var":       3,            # int
}



# ?lat=37.498056&lon=-120.812583
def get_param(key: str, default):
    raw = st.query_params.get(key)
    if raw is None or raw == "":
        return default
    try:
        if isinstance(default, bool):
            return raw.strip().lower() in ("1", "true", "yes", "on")
        if isinstance(default, int):
            return int(raw)
        if isinstance(default, float):
            return float(raw)
        return str(raw)
    except (TypeError, ValueError):
        return default

PARAM_VALIDATORS = {
    "beta": lambda v: 0.0 < v < 1.0,   # strict open interval
}

if "params_initialized" not in st.session_state:
    for key, default in PARAM_DEFAULTS.items():
        value = get_param(key, default)
        validator = PARAM_VALIDATORS.get(key)
        if validator is not None and not validator(value):
            value = default
        st.session_state[key] = value
    st.session_state["params_initialized"] = True

if "ndvi" not in st.session_state:
    lati = st.session_state["lati"]
    long = st.session_state["long"]
    if (st.session_state["lati"] != PARAM_DEFAULTS["lati"]
            or st.session_state["long"] != PARAM_DEFAULTS["long"]):
        get_NDVI(lati, long, st.session_state["dist"])
        if st.session_state.get("ndvi") is None:
            st.session_state["ndvi"] = np.load("Default_ndvi_data.npy")
    else:
        st.session_state["ndvi"] = np.load("Default_ndvi_data.npy")


if st.session_state.show_all:
    st.header(_("Declare Variables"))
    with st.expander(_("About the Variables"), expanded=True):
        st.write("\n\n".join([
            _("Range is the size of the ndvi to request from the planetary "
              "computer api, please note, the current minimum to be used with "
              "the U-Net is 80x80 with all NDVI grid calculations being "
              "cropped to that size."),
            _("Approximately 15 square meters is one grid value. If you do not "
              "wish to see the predictions, there is no restriction on size."),
            _("Maximum Spread Range is the maximum distance one infected plant "
              "can potentially infect another."),
            _("Spread Concentration how likely the disease is to spread to its "
              "maximum range, issues occur when the value provided is higher "
              "than the spread range and values between 0 and 1."),
            _("Rate of transmissions is an additional scalar to adjust how "
              "likely a plant is to get infected, value must be between 0 "
              "and 1."),
        ]))

    # satellite data init
    sat_init_1, sat_init_2, sat_init_3 = st.columns(3)

    # Widgets get fixed keys so that switching language (which changes the
    # label) keeps the values the user has typed in.
    with sat_init_1:
        lat = st.number_input(
            _("Latitude"), value=st.session_state["lati"], key="in_lat"
        )
    with sat_init_2:
        long = st.number_input(
            _("Longitude"), value=st.session_state["long"], key="in_long"
        )
    with sat_init_3:
        dist = st.number_input(
            _("Range"), value=st.session_state["dist"], key="in_dist"
        )

    # for creating the conv matrix
    mat1, mat2, mat3 = st.columns(3)
    with mat1:
        spreadability = st.number_input(
            _("Maximum Spread Range"), value=st.session_state["spread"],
            key="in_spread",
        )
    with mat2:
        variance = st.number_input(
            _("Spread Concentration"), value=st.session_state["var"],
            key="in_var",
        )
    with mat3:
        beta = st.number_input(
            _("Rate of Transmission"),
            key="in_beta",
            value=st.session_state["beta"],
            min_value=0.0,
            max_value=1.0,
        )

    # slider input test
    wind1, wind2, wind3, wind4 = st.columns(4)
    with wind1:
        wind_x = st.slider(
            _("Wind Horizontal Component"),
            key="in_wind_x",
            min_value=-1.0,
            max_value=1.0,
            value=st.session_state["wind_x"],
            step=0.01,
        )
    with wind2:
        wind_y = st.slider(
            _("Wind Vertical Component"),
            key="in_wind_y",
            min_value=-1.0,
            max_value=1.0,
            value=st.session_state["wind_y"],
            step=0.01,
        )
    with wind3:
        magni_mult = st.slider(
            _("Magnitude (useless without wind vector)"),
            key="in_magni_mult",
            min_value=0.1,
            max_value=5.0,
            value=st.session_state["magni_mult"],
            step=0.1,
        )

    # normalizing
    magnitude = np.sqrt(wind_x**2 + wind_y**2)

    if magnitude > 0:
        st.session_state["norm_x"] = wind_x / magnitude
        st.session_state["norm_y"] = wind_y / magnitude
    else:
        st.session_state["norm_x"], st.session_state["norm_y"] = 0.0, 0.0

    # creating unit fig diagram
    unitfig, unitax = plt.subplots(figsize=(5, 5))

    # drawing unit circle
    theta = np.linspace(0, 2 * np.pi, 100)
    unitax.plot(
        np.cos(theta),
        np.sin(theta),
        color="lightgray",
        linestyle="--",
        label=_("Unit Circle"),
    )

    # highlighting axes
    unitax.axhline(0, color="black", linewidth=0.8)
    unitax.axvline(0, color="black", linewidth=0.8)

    # drawing the vector

    unitax.quiver(
        0,
        0,
        st.session_state["norm_x"],
        st.session_state["norm_y"],
        angles="xy",
        scale_units="xy",
        scale=1,
        color="royalblue",
        width=0.015,
    )

    # small dot at the tip
    unitax.plot(
        st.session_state["norm_x"],
        st.session_state["norm_y"],
        marker="o",
        color="royalblue",
        markersize=6,
    )

    # formatting the plot
    unitax.set_xlim([-1.2, 1.2])
    unitax.set_ylim([-1.2, 1.2])
    unitax.set_aspect(
        "equal"
    )  # Forces the plot to be a perfect square, preventing oval distortion
    unitax.grid(True, which="both", linestyle=":", alpha=0.5)
    unitax.set_title(_("Resultant Unit Vector"), fontsize=12)

    #  displaying info sideby side
    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.metric(_("Normalized X"), f"{st.session_state['norm_x']:.5f}")
        st.metric(_("Normalized Y"), f"{st.session_state['norm_y']:.5f}")

        show_graph = st.toggle(
            _("Toggle Vector Graph"), value=True, key="in_show_graph"
        )

    with col2:
        # Use st.pyplot to render the Matplotlib figure directly
        if show_graph:
            st.pyplot(unitfig)

    simcol1, simcol2, simcol3 = st.columns([0.25, 0.25, 0.5])

    with simcol1:
        if st.button(
            _("Get NDVI data at {lat}, {lon}").format(
                lat=st.session_state["lati"], lon=st.session_state["long"]
            )
        ):
            get_NDVI(lat, long, dist)
    with simcol2:
        if st.button(_("Initialize Spreading Capabilities")):
            init_matrix(
                spreadability,
                variance,
                st.session_state["norm_x"],
                st.session_state["norm_y"],
                magni_mult,
            )

tab1, tab2, tab3, tab4 = st.tabs(
    [
        _("Satellite NDVI View"),
        _("SIR Simulation View"),
        _("Temperature display"),
        _("NDVI History"),
    ]
)
fig, ax = plt.subplots()

with tab1:
    st.subheader(_("NDVI Display"))
    st.button(_("Show/Hide Variable Declaration"), on_click=toggle_layout)

    graph_col, padding_col = st.columns([0.5, 0.5])

    with graph_col:
        ax.imshow(st.session_state["ndvi"], vmin=0.0, origin="upper")
        st.session_state["ndvi_fig"] = fig
        st.session_state["ndvi_ax"] = ax
        st.pyplot(fig)

with tab2:
    st.subheader(_("SIR Simulation"))
    select_sim_col, sim_col, filer_col = st.columns([0.25, 0.25, 0.5])

    with select_sim_col:
        timestep = st.number_input(
            _("Number of time steps to calculate"), value=10, key="in_timestep"
        )
        threshhold = st.number_input(
            _("threshold"), value=0.01, key="in_threshold"
        )
    with sim_col:
        if st.button(_("Simulate {n} Timesteps").format(n=timestep)):
            # Auto-init a sim if the user hasn't clicked Initialize yet.
            if "sim" not in st.session_state:
                init_matrix(
                    st.session_state["spread"],
                    st.session_state["var"],
                    st.session_state["norm_x"],
                    st.session_state["norm_y"],
                    st.session_state["magni_mult"],
                )

            simulate_steps(timestep)
            sim = st.session_state["sim"]

            # simModel.generate_latlon_matrix (called during initSim) already
            # populates sim.coordinate_matrix, so we don't need the local
            # helper any more.
            georef = GridGeoref.from_locs(sim.coordinate_matrix, dist_per_cell=15)
            polygon = create_polygon(
                prob_grid=sim.I,
                georef=georef,
                threshold=threshhold,
                method="contour",
            )
            st.session_state["Simulation_graph"] = plot_overlay(
                grid=sim.I, polygon=polygon, georef=georef
            )

    graph_col, padding_col = st.columns([0.5, 0.5])
    st.markdown("---")
    st.subheader(_("UNet forecast"))

    c1, c2, c3 = st.columns([0.4, 0.3, 0.3])
    with c1:
        unet_threshold = st.slider(
            _("prediction threshold"), 0.1, 0.9, 0.5, 0.05, key="in_unet_threshold"
        )
    with c2:
        unet_horizon = st.selectbox(
            _("model horizon (k)"), sorted(MODELS.keys()), index=len(MODELS) - 1,
            key="in_unet_horizon",
        )
    with c3:
        st.write("")  # spacer
        st.write("")
        show_single = st.button(_("Show single forecast"))
        show_all = st.button(_("Compare all horizons"))

    if show_single:
        run_unet_prediction(unet_horizon, threshold=unet_threshold)

    if show_all:
        run_unet_comparison(threshold=unet_threshold)
    with graph_col:
        if "Simulation_graph" in st.session_state:
            fig2 = st.session_state["Simulation_graph"]
            ax2 = st.session_state["Simulation_ax"]
            st.pyplot(fig2)


with tab3:
    st.subheader(_("Temperature Display"))

    graph_col2, padding_col2 = st.columns([0.5, 0.5])

    with graph_col2:
        if "temps" in st.session_state:
            fig3, ax3 = plt.subplots()

            im = ax3.imshow(st.session_state["temps"], origin="upper")

            fig3.colorbar(im, ax=ax3)

            st.pyplot(fig3)

with tab4:
    st.subheader(_("NDVI History and Current-Month Repair"))
    st.write(_(
        "Loads monthly Landsat 8/9 NDVI for the area of the current NDVI grid, "
        "then predicts this month's NDVI from that history. Pixels in the "
        "newest scene that are flagged as cloud, cloud shadow, snow or missing "
        "are replaced with the prediction. The repaired grid uses the same "
        "grid and value range as the normal NDVI request, so it can be sent "
        "straight to the simulation and the U-Net forecast."
    ))

    h_lat = st.session_state["lati"]
    h_lon = st.session_state["long"]
    h_dist = st.session_state["dist"]
    st.caption(_("Area: {lat}, {lon}, range {dist} m").format(
        lat=f"{h_lat:.5f}", lon=f"{h_lon:.5f}", dist=h_dist
    ))

    hcol1, hcol2, hcol3 = st.columns(3)
    with hcol1:
        hist_months = st.number_input(
            _("Months of history"), min_value=6, max_value=36, value=24, step=1,
            help=_("24 or more lets the prediction use the same month last year."),
            key="in_hist_months",
        )
    with hcol2:
        hist_cloud = st.slider(
            _("Max scene cloud cover (%)"), 10, 80, 40, 5,
            help=_("Clouds are also removed pixel by pixel, so this can be loose."),
            key="in_hist_cloud",
        )
    with hcol3:
        replace_outliers = st.checkbox(
            _("Also replace suspicious values"), value=False,
            help=_("Replaces valid pixels that differ from the prediction by "
                   "much more than usual. Off by default: a real harvest or "
                   "outbreak also looks suspicious."),
            key="in_replace_outliers",
        )
        outlier_z = st.number_input(
            _("Suspicion threshold (z)"), 1.0, 10.0, 3.0, 0.5, key="in_outlier_z"
        )

    if st.button(_("Load NDVI history")):
        try:
            with st.spinner(_("Loading Landsat history and rendering the animation...")):
                st.session_state["ndvi_history"] = fetch_ndvi_history(
                    h_lat, h_lon, h_dist, int(hist_months), float(hist_cloud)
                )
            st.session_state["ndvi_history_loc"] = (h_lat, h_lon, h_dist)
        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            print(f"An error occurred: {e}")
            st.error(_("Failed to load NDVI history. Error {error}").format(error=e))

    if "ndvi_history" in st.session_state:
        history, gif_bytes = st.session_state["ndvi_history"]
        if st.session_state.get("ndvi_history_loc") != (h_lat, h_lon, h_dist):
            st.warning(
                _("This history is for a different area than the current NDVI "
                  "grid. Click '{button}' again.").format(button=_("Load NDVI history"))
            )

        gif_col, info_col = st.columns([0.5, 0.5])
        with gif_col:
            show_gif(gif_bytes, "ndvi_history.gif", _("Monthly Landsat NDVI"))
        with info_col:
            st.metric(_("Source scenes"), history.scene_count)
            st.metric(_("Months"), len(history.times))
            st.write(_("Newest scene: {date} ({ids})").format(
                date=np.datetime_as_string(history.current_date, unit="D"),
                ids=", ".join(history.current_ids),
            ))

        target = history.target_month
        try:
            predicted, spread, method = ndvi_history.predict_ndvi(
                history.monthly, history.times, target
            )
        except ValueError as e:
            st.error(_("{error} Try more months of history.").format(error=e))
        else:
            fixed = ndvi_history.repair_ndvi(
                history.current, predicted, spread,
                invalid_mask=history.current_invalid,
                replace_outliers=replace_outliers, z=outlier_z,
            )
            flags = fixed["invalid"].astype(np.uint8) * 2
            flags[fixed["outliers"] & ~fixed["invalid"]] = 1
            fig4 = plot_repair(history.current, predicted, flags, fixed["ndvi"], str(target))
            st.pyplot(fig4)
            plt.close(fig4)

            m1, m2, m3 = st.columns(3)
            m1.metric(_("Invalid pixels (cloud, shadow, missing)"),
                      f"{fixed['invalid'].mean() * 100:.1f}%")
            m2.metric(_("Suspicious pixels"), f"{fixed['outliers'].mean() * 100:.1f}%")
            m3.metric(_("Pixels replaced"), f"{fixed['replaced'].mean() * 100:.1f}%")
            codes, counts = np.unique(method[fixed["replaced"]], return_counts=True)
            if len(codes):
                st.caption(_("Prediction method for replaced pixels: {methods}").format(
                    methods=", ".join(
                        f"{_(ndvi_history.METHOD_NAMES[int(c)])} "
                        f"{n / counts.sum() * 100:.0f}%"
                        for c, n in zip(codes, counts)
                    )
                ))

            if st.button(_("Use repaired NDVI for simulation")):
                repaired = ndvi_history.to_model_ndvi(fixed["ndvi"])
                st.session_state["ndvi"] = repaired
                # New NDVI invalidates any running sim (same as get_NDVI).
                st.session_state.pop("sim", None)
                if min(repaired.shape) < 80:
                    st.warning(
                        _("Grid is {shape}; the U-Net needs 80x80, so it will be "
                          "padded. Increase Range for a full input.").format(
                            shape=repaired.shape
                        )
                    )
                st.success(
                    _("Repaired NDVI {shape} is now the simulation input.").format(
                        shape=repaired.shape
                    )
                )
