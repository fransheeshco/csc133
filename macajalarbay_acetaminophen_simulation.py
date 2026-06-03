import numpy as np
import random
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.ndimage import zoom
import cmocean

from fipy import (CellVariable, Grid2D, TransientTerm,
                  DiffusionTerm, ConvectionTerm, FaceVariable)

# ═══════════════════════════════════════════════════════════
# 1. BATHYMETRY
# ═══════════════════════════════════════════════════════════

ds = xr.open_dataset("macajalarbay.nc")

lat_min, lat_max = 8.3, 8.6
lon_min, lon_max = 124.5, 124.8

subset = ds.sel(lat=slice(lat_min, lat_max),
                lon=slice(lon_min, lon_max))

depth = subset["elevation"].values
depth = np.maximum(-depth, 0)

NX, NY = 70, 70
bathymetry = zoom(depth, (NX / depth.shape[0], NY / depth.shape[1]))

land_mask  = bathymetry <= 0
ocean_mask = ~land_mask

# ---- Geographic scaling check ----

mean_lat = (lat_min + lat_max) / 2

domain_y_km = (lat_max - lat_min) * 111.0
domain_x_km = (lon_max - lon_min) * 111.0 * np.cos(np.radians(mean_lat))

DX, DY = 470.0, 470.0
CELL_AREA = DX * DY

bay_area = np.sum(ocean_mask) * CELL_AREA / 1e6
print("Modeled ocean area:", bay_area, "km²")

# ═══════════════════════════════════════════════════════════
# 2. SIMULATION SETTINGS
# ═══════════════════════════════════════════════════════════

SIMULATION_HOURS = 24
DT = 300.0
OUTPUT_HOURS = [1, 6, 12, 24]
MONTE_CARLO_RUNS = 500

SOURCE = (45, 45)
TRACER_MASS = random.uniform(0, 28)

# ═══════════════════════════════════════════════════════════
# 3. GRID
# ═══════════════════════════════════════════════════════════

mesh = Grid2D(dx=DX, dy=DY, nx=NX, ny=NY)

land_cv = CellVariable(
    name="land",
    mesh=mesh,
    value=land_mask.flatten().astype(float)
)

# ═══════════════════════════════════════════════════════════
# 4. MONTE CARLO PARAMETERS
# ═══════════════════════════════════════════════════════════

DIRECTION_CLUSTERS = [135, 180, 45, 225]

# Inside sample_parameters(), not globally
def sample_parameters():
    speed = random.uniform(0.09, 0.50)
    direction = random.choice(DIRECTION_CLUSTERS)
    D = random.uniform(5, 50)
    tracer_mass = random.uniform(0, 28)  # varies per run

    return speed, direction, D, tracer_mass

def velocity_components(speed, direction_deg):
    theta = np.radians(direction_deg)
    return speed * np.cos(theta), speed * np.sin(theta)

# ═══════════════════════════════════════════════════════════
# 5. INITIAL CONDITION
# ═══════════════════════════════════════════════════════════

def initialize(C, tracer_mass):
    arr = np.zeros(NX * NY)

    sx, sy = SOURCE
    if ocean_mask[sy, sx]:
        arr[sy * NX + sx] = tracer_mass

    C.value = arr

# ═══════════════════════════════════════════════════════════
# 6. VELOCITY FIELD
# ═══════════════════════════════════════════════════════════

def build_velocity_faces(u_scalar, v_scalar):
    ocean = 1.0 - land_cv.value

    u_cv = CellVariable(mesh=mesh, value=np.full(NX * NY, u_scalar) * ocean)
    v_cv = CellVariable(mesh=mesh, value=np.full(NX * NY, v_scalar) * ocean)

    vel_face = FaceVariable(mesh=mesh, rank=1)
    vel_face[0] = u_cv.arithmeticFaceValue.value
    vel_face[1] = v_cv.arithmeticFaceValue.value

    return vel_face

# ═══════════════════════════════════════════════════════════
# 7. BOUNDARY CONDITION
# ═══════════════════════════════════════════════════════════

def apply_outflow_bc(C, vel_face):
    face_normal_vel = (
        vel_face[0] * mesh.faceNormals[0] +
        vel_face[1] * mesh.faceNormals[1]
    )

    outflow_faces = mesh.exteriorFaces & (face_normal_vel > 0)
    C.constrain(0.0, outflow_faces)

# ═══════════════════════════════════════════════════════════
# 8. MODEL RUN
# ═══════════════════════════════════════════════════════════

def run_model(speed, direction, D, tracer_mass):

    C = CellVariable(name="tracer", mesh=mesh, value=0.0)

    initialize(C, tracer_mass)

    snapshots = {0: C.value.copy().reshape((NY, NX))}

    u, v = velocity_components(speed, direction)
    vel_face = build_velocity_faces(u, v)

    apply_outflow_bc(C, vel_face)

    D_cell = CellVariable(
        mesh=mesh,
        value=D * np.clip(1.0 - land_cv.value, 0.05, 1.0)
    )
    D_face = D_cell.arithmeticFaceValue

    eq = (
        TransientTerm()
        + ConvectionTerm(coeff=vel_face)
        == DiffusionTerm(coeff=D_face)
    )

    steps = int((SIMULATION_HOURS * 3600) / DT)

    for step in range(steps):
        eq.solve(var=C, dt=DT)

        arr = C.value.copy()
        arr[land_cv.value.astype(bool)] = 0.0
        C.value = arr

        t = (step + 1) * DT / 3600.0

        for h in OUTPUT_HOURS:
            if h > 0 and abs(t - h) < (DT / 3600.0) * 0.5:
                snapshots[h] = C.value.copy().reshape((NY, NX))

    for h in OUTPUT_HOURS:
        if h not in snapshots:
            snapshots[h] = C.value.copy().reshape((NY, NX))

    return snapshots

# ═══════════════════════════════════════════════════════════
# 9. MONTE CARLO LOOP
# ═══════════════════════════════════════════════════════════

print(f"Running {MONTE_CARLO_RUNS} Monte Carlo simulations …")

results = []

for i in range(MONTE_CARLO_RUNS):
    print(f"Run {i+1}/{MONTE_CARLO_RUNS}", end="\r")

    speed, direction, D, tracer_mass = sample_parameters()
    snapshots = run_model(speed, direction, D, tracer_mass)

    results.append(snapshots)

print("\nSimulation complete.")

# ═══════════════════════════════════════════════════════════
# 10. ENSEMBLE STATISTICS
# ═══════════════════════════════════════════════════════════

mean_maps = {}
std_maps = {}

for h in OUTPUT_HOURS:
    stack = np.array([r[h] for r in results])
    mean_maps[h] = np.mean(stack, axis=0)
    std_maps[h] = np.std(stack, axis=0)

for h in OUTPUT_HOURS:
    mean_maps[h][land_mask] = np.nan
    std_maps[h][land_mask] = np.nan

    # ═══════════════════════════════════════════════════════════
    # 11. DISPERSION METRICS (SIMPLIFIED)
    # ═══════════════════════════════════════════════════════════

    THRESHOLD_FRAC = 0.01

    def dispersion_metrics(mean_map):

        arr = np.nan_to_num(mean_map, nan=0.0)

        # plume area
        thresh = THRESHOLD_FRAC * np.nanmax(arr)
        above = (arr >= thresh) & ocean_mask
        plume_area = np.sum(above) * CELL_AREA / 1e6

        # spread radius
        ys, xs = np.meshgrid(np.arange(NY), np.arange(NX), indexing="ij")

        total = np.sum(arr)

        if total > 0:
            cx = np.sum(xs * arr) / total
            cy = np.sum(ys * arr) / total

            var_x = np.sum(arr * (xs - cx)**2) / total
            var_y = np.sum(arr * (ys - cy)**2) / total

            spread_r = np.sqrt(var_x * DX**2 + var_y * DY**2) / 1000
        else:
            spread_r = np.nan

        return plume_area, spread_r

# ═══════════════════════════════════════════════════════════
# DISPERSION STATISTICS ACROSS MONTE CARLO RUNS
# ═══════════════════════════════════════════════════════════

metric_stats = {}

for h in OUTPUT_HOURS:

    area_values = []
    spread_values = []

    for run in results:
        area, spread = dispersion_metrics(run[h])

        area_values.append(area)
        spread_values.append(spread)

    metric_stats[h] = {
        "area_mean": np.mean(area_values),
        "area_sd": np.std(area_values),
        "spread_mean": np.mean(spread_values),
        "spread_sd": np.std(spread_values)
    }
print("\n╔══════════════════════════════════════════════════════════════════════╗")
print("║                    FINAL DISPERSION RESULTS                        ║")
print("╠══════╦══════════════════════╦═══════════════════════════════════════╣")
print("║ Hour ║ Plume Area (km²)     ║ RMS Spread Distance (km)             ║")
print("╠══════╬══════════════════════╬═══════════════════════════════════════╣")

for h in OUTPUT_HOURS:

    s = metric_stats[h]

    print(
        f"║ {h:>3}h ║ "
        f"{s['area_mean']:>7.2f} ± {s['area_sd']:<7.2f} ║ "
        f"{s['spread_mean']:>7.2f} ± {s['spread_sd']:<7.2f} ║"
    )

print("╚══════╩══════════════════════╩═══════════════════════════════════════╝")

# ═══════════════════════════════════════════════════════════
# 12. SPREAD OVER TIME (GRAPH ONLY)
# ═══════════════════════════════════════════════════════════

import matplotlib.pyplot as plt

THRESHOLD_FRAC = 0.01

# ---- compute spread over time ----
times = []
spreads = []
areas = []

for h in OUTPUT_HOURS:
    area, spread = dispersion_metrics(mean_maps[h])

    times.append(h)
    spreads.append(metric_stats[h]["spread_mean"])
    areas.append(metric_stats[h]["area_mean"])


# ═══════════════════════════════════════════════════════════
# HEATMAPS OF ACETAMINOPHEN DISPERSION
# ═══════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════
# HEATMAPS OF ACETAMINOPHEN DISPERSION (SEPARATE FIGURES)
# ═══════════════════════════════════════════════════════════

global_vmax = np.percentile(
    np.concatenate([np.nan_to_num(mean_maps[h], nan=0.0).ravel() for h in OUTPUT_HOURS]),
    99
)

for h in OUTPUT_HOURS:

    fig, ax = plt.subplots(figsize=(6, 5))

    heat = mean_maps[h].copy()
    heat = np.nan_to_num(heat, nan=0.0)

    im = ax.imshow(
        heat,
        origin="lower",
        cmap="plasma",
        vmin=0,
        vmax=global_vmax
    )

    # land overlay
    land_overlay = np.zeros((*land_mask.shape, 4))
    land_overlay[land_mask] = [0.45, 0.35, 0.25, 1.0]

    ax.imshow(
        land_overlay,
        origin="lower"
    )

    # source location
    sx, sy = SOURCE
    ax.plot(
        sx,
        sy,
        marker="*",
        color="white",
        markersize=12,
        markeredgecolor="black"
    )

    ax.set_title(f"Acetaminophen Dispersion at {h} Hours")
    ax.set_xlabel("Grid X")
    ax.set_ylabel("Grid Y")

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Acetaminophen Concentration (ppb)")

    plt.tight_layout()
    plt.show()

# ---- plot ----
plt.figure(figsize=(7,5))
plt.plot(times, spreads, marker='o', linewidth=2)

plt.title("Plume Spread Over Time (Macajalar Bay)")
plt.xlabel("Time (hours)")
plt.ylabel("RMS Spread Distance (km)")
plt.grid(True, alpha=0.3)

for t, s in zip(times, spreads):
    plt.text(t, s, f"{s:.2f}", ha='left', va='bottom', fontsize=9)

plt.subplots_adjust(
    left=0.08,
    right=0.88,
    bottom=0.08,
    top=0.90,
    wspace=0.25,
    hspace=0.30
)

plt.show()

# ---- plume area over time ----
plt.figure(figsize=(7,5))
plt.plot(times, areas, marker='o', linewidth=2)

plt.title("Plume Area Over Time (Macajalar Bay)")
plt.xlabel("Time (hours)")
plt.ylabel("Plume Area (km²)")
plt.grid(True, alpha=0.3)

for t, a in zip(times, areas):
    plt.text(t, a, f"{a:.1f}", ha='left', va='bottom', fontsize=9)

plt.show()
