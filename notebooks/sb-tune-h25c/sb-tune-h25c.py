# Smart Buildings: necogy's parameter search on top of the public policy 'Round 2 V9' by Vitor Hugo Barbedo,
# which embeds Daniel Wu's public controller (cells below, unchanged). Private.
from __future__ import annotations
import os
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'): os.environ[_v]='1'
# ---- cell 2 ----
# ===================== CONFIGURAÇÃO (V9) =====================
NOTEBOOK_VERSION = "V9"

SAVE_OUTPUTS = True          # salva JSON/relatório .md em /kaggle/working (ou ./outputs)
SAVE_TO_DRIVE = False        # copia as saídas para o Google Drive (só tem efeito no Colab)
DRIVE_DIR = "/content/drive/MyDrive/smart_buildings_r2"

SUBMISSION_POLICY = "H25c_ahu_cold_lead92_h19a"   # H25c (V28, 36 cenas) | H18vModelWater (V8, LB 0,00928) | H14f_census_capacity_forecast (V7, LB 0,00930)
BASELINE = "H9b_h4e_margin0_flush"     # referência histórica dos A/B do Colab (não é submetida)

RUN_SMOKE = False            # teste sintético rápido (sem simulador), ~1 min
RUN_AB = False               # A/B no simulador oficial (pesado; nunca roda na re-execução)
AB_BASE = "H18vModelWater"
AB_CANDIDATES = [AB_BASE, "H25c_ahu_cold_lead92_h19a"]
AB_SCENARIOS = "subset"      # "subset" (2 por estação = 10) | "all" (30 públicas)
AB_ADD_MINNEAPOLIS = True    # gera 6 cenas frias (6 prédios × minneapolis_1..6); as ocultas são mais frias que as públicas
AB_STEPS = 8640              # 8640 = episódio completo; menos só para depurar (não comparável)
AB_WORKERS = None            # None = os.cpu_count()
AB_BOOTSTRAP = 5000
AB_SEED = 0

# Regra de decisão PRÉ-REGISTRADA (fixada antes de ver o A/B):
# um candidato substitui AB_BASE se (a) melhora a média relativa em >= 0,3 %,
# (b) o IC95 % pareado da diferença relativa fica todo abaixo de 0 e
# (c) nenhuma estação piora mais que +1,0 %.
DECISION_MIN_GAIN = 0.003
DECISION_MAX_STATION_LOSS = 0.010

# ---- cell 3 ----
import os, sys, time, json, math, glob, shutil, subprocess, platform, hashlib
from pathlib import Path
import numpy as np

try:
    from tqdm.auto import tqdm
except Exception:  # barra de progresso mínima se tqdm faltar
    class tqdm:
        def __init__(self, iterable=None, total=None, desc="", **k):
            self.iterable, self.n, self.total, self.desc = iterable, 0, total, desc
        def __iter__(self):
            for x in self.iterable:
                yield x; self.update(1)
            self.close()
        def update(self, n=1):
            self.n += n
            print(f"\r{self.desc}: {self.n}/{self.total}", end="", flush=True)
        def set_postfix_str(self, s): pass
        def close(self): print()

IS_RERUN = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))
IN_COLAB = "google.colab" in sys.modules
OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT = {"version": NOTEBOOK_VERSION, "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
          "is_rerun": IS_RERUN, "python": platform.python_version(), "cpus": os.cpu_count(),
          "submission_policy": SUBMISSION_POLICY}
print(REPORT)

# ---- cell 4 ----
candidates = [Path('/kaggle/input/competitions/neurips-2026-smart-buildings'),
              Path('/kaggle/input/neurips-2026-smart-buildings')]
DATA_ROOT = next((p for p in candidates if (p / 'smart_buildings').exists()), None)
if DATA_ROOT is None:
    raise FileNotFoundError('Anexe os dados da competição Smart Buildings')
sys.path.insert(0, str(DATA_ROOT))
sys.path.insert(0, str(DATA_ROOT / 'kaggle_evaluation'))
REPORT["data_root"] = str(DATA_ROOT)
print("DATA_ROOT =", DATA_ROOT)

# ---- cell 6 ----
# Public controller by Daniel Wu, reviewed 2026-11-03.
# Source: https://www.kaggle.com/code/danielwuu/cpu-b-conditional-hotwater-20261022
# Embedded policy.py SHA256: 185eccbe60fdfc3728b03ecf834de9a2e58943d241d25ce16a1012a043bb33f6
# Preserved unmodified below; reference-only benchmark, no learned weights.
"""Adaptive, physics-informed HVAC policy for the Smart Buildings challenge.

The only runtime dependency is NumPy.  All learned state belongs to the current
episode.  No building IDs, station IDs, hidden files, or weather traces are used.

The controller identifies a small thermal model for every zone, compensates for
the simulator's delayed zone-temperature observation, then searches feasible
air-handler operating points.  Airflow and reheat are allocated independently to
each zone; fan and hot-water pressure are reset to the smallest useful values.
"""


import math
import re
from collections import deque
from typing import Any, Mapping

import numpy as np


class TransferPolicy:
    """A transferable controller implementing the official two-method API."""

    name = "adaptive_physics"
    DEFAULTS = {
        "comfort_margin": 0.12,
        "precondition_hours": 1.0,
        "recovery_steps": 1.5,
        "forgetting_factor": 0.997,
        "model_residual_gain": 0.16,
        "comfort_cost": 65000.0,
        "gas_cost_ratio": 0.30,
        "hot_water_target": 345.0,
        "standby_minimum": 282.0,
        "standby_maximum": 307.0,
        "observation_delay": 1,
        "response_scale": 0.75,
        "disturbance_rate": 0.35,
    }
    AIR_CAPACITY = 1.2 * 1006.0  # volumetric heat capacity, J/(m3 K)
    WATER_VALVE_CAPACITY = 4180.0 * 1000.0 * 0.108 / 3600.0
    DESIGN_PRESSURE = 2000.0
    MIN_PRESSURE = 200.0
    MIN_DAMPER = 0.10
    MAX_RECIRCULATION = 0.70
    MAX_DISCHARGE_K = 308.15

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any = None,
        parameters: Mapping[str, float] | None = None,
    ) -> None:
        self.metadata = building_meta_data
        self.action_spec = action_spec
        self.parameters = dict(self.DEFAULTS)
        if parameters:
            unknown = set(parameters) - set(self.parameters)
            if unknown:
                raise ValueError(f"Unknown policy parameters: {sorted(unknown)}")
            self.parameters.update(parameters)
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.field_names = [str(x) for x in building_meta_data["observation_field_names"]]
        self.field_index = {name: i for i, name in enumerate(self.field_names)}
        self.obs_norm = building_meta_data.get("observation_normalization_metadata", {})
        self.action_norm = building_meta_data.get("action_normalization_metadata", {})
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.recirculation_indices = list(building_meta_data["recirculation_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.num_ahus = len(self.temp_indices)
        zone_actions = building_meta_data["zone_action_indices"]
        self.zone_ids = sorted(zone_actions, key=self._natural_key)
        self.n_zones = len(self.zone_ids)
        if not self.n_zones:
            raise ValueError("Building metadata contains no zone actuators")
        self.zone_number = {name: i for i, name in enumerate(self.zone_ids)}
        self.zone_obs = np.array([
            self.field_index.get(f"{z}_zone_air_temperature_sensor", -1)
            for z in self.zone_ids
        ], dtype=int)
        if np.any(self.zone_obs < 0):
            raise ValueError("A zone actuator has no matching temperature observation")
        self.zone_low_obs = np.array([
            self.field_index.get(f"{z}_zone_air_heating_temperature_setpoint_sensor", -1)
            for z in self.zone_ids
        ], dtype=int)
        self.zone_high_obs = np.array([
            self.field_index.get(f"{z}_zone_air_cooling_temperature_setpoint_sensor", -1)
            for z in self.zone_ids
        ], dtype=int)
        self.zone_flow_obs = np.array([
            self.field_index.get(f"{z}_supply_air_flowrate_setpoint", -1)
            for z in self.zone_ids
        ], dtype=int)
        self.damper_indices = np.array([
            zone_actions[z]["supply_air_damper_percentage_command"] for z in self.zone_ids
        ], dtype=int)
        self.valve_indices = np.array([
            zone_actions[z]["reheat_valve_percentage_command"] for z in self.zone_ids
        ], dtype=int)

        assignments = building_meta_data.get(
            "ahu_zone_assignments", building_meta_data.get("aha_zone_assignments", {})
        )
        self.ahu_ids = sorted(assignments, key=self._natural_key)
        if len(self.ahu_ids) != self.num_ahus:
            raise ValueError("AHU action indices and zone assignments disagree")
        self.groups = []
        self.zone_ahu = np.zeros(self.n_zones, dtype=int)
        self.outside_obs = []
        for i, ahu in enumerate(self.ahu_ids):
            group = np.array([
                self.zone_number[str(room).replace("room_", "VAV_")]
                for room in assignments[ahu]
                if str(room).replace("room_", "VAV_") in self.zone_number
            ], dtype=int)
            self.groups.append(group)
            self.zone_ahu[group] = i
            self.outside_obs.append(self._find_field(
                f"ahs_{ahu}_outside_air_temperature_sensor",
                f"{ahu}_outside_air_temperature_sensor",
                suffix="outside_air_temperature_sensor",
            ))
        self.water_sensor = self._find_field(suffix="supply_water_temperature_sensor")
        self.comfort_now_index = self.field_index.get("comfort_mode_now")
        self.comfort_soon_index = self.field_index.get("comfort_mode_soon")
        self.occupancy_index = self.field_index.get("num_occupants")
        self.comfort_band = tuple(map(float, building_meta_data["comfort_temp_window"]))
        self.eco_band = tuple(map(float, building_meta_data["eco_temp_window"]))
        self.start_hour = float(building_meta_data.get("morning_start_hour", 6))
        self.end_hour = float(building_meta_data.get("evening_start_hour", 19))

        self.zone_area, self.zone_ua = self._geometry_priors(building_meta_data.get("zone_map"))
        # The five-minute effective capacitance includes air, near-surface
        # furnishings, and the part of the fabric coupled over one time step.
        effective_capacity = 3800.0 * self.zone_area + 21000.0 * np.sqrt(self.zone_area)
        self.initial_gain = np.clip(300000.0 / effective_capacity, 0.08, 2.5)
        self.reset()

    @staticmethod
    def _natural_key(value: str) -> tuple:
        return tuple(int(x) if x.isdigit() else x for x in re.split(r"(\d+)", str(value)))

    def _find_field(self, *exact: str, suffix: str = "") -> int | None:
        for name in exact:
            if name in self.field_index:
                return self.field_index[name]
        if suffix:
            for name, index in self.field_index.items():
                if name.endswith(suffix):
                    return index
        return None

    def _geometry_priors(self, zone_map: Any) -> tuple[np.ndarray, np.ndarray]:
        """Read public floor geometry without importing a vision dependency.

        Official maps encode interior=0, wall=1, exterior=2; room numbering is
        the row-major order of four-connected interior components.
        """
        areas = np.full(self.n_zones, 55.0)
        ua = np.full(self.n_zones, 18.0)
        if zone_map is None:
            return areas, ua
        grid = np.asarray(zone_map)
        if grid.ndim != 2 or grid.size > 5000000:
            return areas, ua
        height, width = grid.shape
        inside = (grid == 0).ravel()
        visited = np.zeros(grid.size, dtype=bool)
        flat = grid.ravel()
        counts, external_edges = [], []
        for start in np.flatnonzero(inside):
            if visited[start]:
                continue
            stack = [int(start)]
            visited[start] = True
            count = 0
            edge = 0
            while stack:
                p = stack.pop()
                count += 1
                row, col = divmod(p, width)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = row + dr, col + dc
                    if not (0 <= nr < height and 0 <= nc < width):
                        continue
                    q = nr * width + nc
                    if inside[q] and not visited[q]:
                        visited[q] = True
                        stack.append(q)
                    elif flat[q] == 2:
                        edge += 1
                    elif flat[q] == 1:
                        rr, cc = row + 2 * dr, col + 2 * dc
                        if 0 <= rr < height and 0 <= cc < width and grid[rr, cc] == 2:
                            edge += 1
            counts.append(count)
            external_edges.append(edge)
        if len(counts) != self.n_zones:
            return areas, ua
        for j, name in enumerate(self.zone_ids):
            match = re.search(r"(\d+)$", name)
            label = int(match.group(1)) - 1 if match else j
            if 0 <= label < len(counts):
                areas[j] = max(1.0, 0.04 * counts[label])
                ua[j] = max(0.5, external_edges[label] * 0.2 * 3.0 * 1.3)
        return areas, ua

    def reset(self) -> None:
        self.step_count = 0
        self.history: deque[dict[str, Any]] = deque(maxlen=3)
        self.previous_observed = None
        self.slow_temperature = None
        self.residual = np.zeros(self.n_zones)
        self.model_error = np.full(self.n_zones, 0.08)
        self.theta = np.zeros((self.n_zones, 6))
        self.theta[:, 0] = self.initial_gain * self.zone_area * 2.0 / 1000.0
        self.theta[:, 1] = self.initial_gain * self.zone_ua * 20.0 / 1000.0
        self.theta[:, 2] = 0.18
        self.theta[:, 3] = 0.08
        self.theta[:, 4] = self.initial_gain * self.zone_area * 8.0 / 1000.0
        self.theta[:, 5] = self.initial_gain * self.parameters["response_scale"]
        self.theta[:, :2] *= self.parameters["response_scale"]
        self.theta[:, 4] *= self.parameters["response_scale"]
        prior = np.array([0.12, 0.20, 0.15, 0.15, 0.16, 0.8])
        self.covariance = np.repeat(np.diag(prior)[None, :, :], self.n_zones, axis=0)
        self.last_heating_step = -1000
        self.last_action = None

    def _temperature(self, obs: np.ndarray, index: int | None, kind: str, fallback: float) -> float:
        if index is None:
            return fallback
        value = float(obs[index])
        # In the published normalizer, AHU-prefixed measurement names are
        # exact-match misses and remain native.  Physical-range detection also
        # supports a future gateway that normalizes those fields correctly.
        if 150.0 < value < 450.0:
            return value
        norm = self.obs_norm.get(kind, {})
        mean = float(norm.get("sample_mean", fallback))
        std = float(norm.get("sample_std", math.sqrt(norm.get("sample_variance", 1.0))))
        value = value * std + mean
        return value if np.isfinite(value) and 150.0 < value < 450.0 else fallback

    def _zone_temperatures(self, obs: np.ndarray) -> np.ndarray:
        norm = self.obs_norm.get("zone_air_temperature_sensor", {})
        mean = float(norm.get("sample_mean", 295.0))
        std = float(norm.get("sample_std", math.sqrt(norm.get("sample_variance", 25.0))))
        raw = obs[self.zone_obs].astype(float)
        value = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
        fallback = self.previous_observed if self.previous_observed is not None else mean
        return np.where(np.isfinite(value) & (value > 150.0) & (value < 450.0), value, fallback)

    def _hour(self, obs: np.ndarray) -> float:
        sine = self.field_index.get("hod_sin_000")
        cosine = self.field_index.get("hod_cos_000")
        if sine is None or cosine is None:
            return (self.start_hour + self.step_count / 12.0) % 24.0
        return (math.atan2(float(obs[sine]), float(obs[cosine])) % (2.0 * math.pi)) * 12.0 / math.pi

    def _band(self, obs: np.ndarray, temperature: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        now = bool(obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else (
            self.start_hour <= self._hour(obs) < self.end_hour
        )
        soon = bool(obs[self.comfort_soon_index] > 0.5) if self.comfort_soon_index is not None else now
        default = self.comfort_band if now else self.eco_band
        low = np.full(self.n_zones, default[0])
        high = np.full(self.n_zones, default[1])
        valid = (self.zone_low_obs >= 0) & (self.zone_high_obs >= 0)
        if np.any(valid):
            sensor_low = obs[self.zone_low_obs[valid]].astype(float)
            sensor_high = obs[self.zone_high_obs[valid]].astype(float)
            good = (sensor_low > 150.0) & (sensor_high < 450.0) & (sensor_high > sensor_low)
            indices = np.flatnonzero(valid)[good]
            low[indices] = sensor_low[good]
            high[indices] = sensor_high[good]
        # Band sensors, like zone temperatures, are one step old at transitions.
        if now:
            low = np.maximum(low, self.comfort_band[0])
            high = np.minimum(high, self.comfort_band[1])
        elif soon:
            hour = self._hour(obs)
            remaining = max(0.0, (self.start_hour - hour) % 24.0)
            progress = np.clip(1.0 - remaining / max(0.1, self.parameters["precondition_hours"]), 0.0, 1.0)
            low = self.eco_band[0] + progress * (self.comfort_band[0] - self.eco_band[0]) + np.zeros(self.n_zones)
            high = self.eco_band[1] + progress * (self.comfort_band[1] - self.eco_band[1]) + np.zeros(self.n_zones)
        else:
            # With no occupants, comfort does not contribute to reward. Keep a
            # recoverable building but permit useful night/weekend setback.
            low[:] = self.parameters["standby_minimum"]
            high[:] = self.parameters["standby_maximum"]
        margin = self.parameters["comfort_margin"] if (now or soon) else 0.0
        low += margin
        high -= margin
        # Do not request the entire recovery in a single five-minute step.
        recovery = max(1.0, self.parameters["recovery_steps"])
        low = np.minimum(low, temperature + np.maximum((low - temperature) / recovery, 0.0))
        high = np.maximum(high, temperature - np.maximum((temperature - high) / recovery, 0.0))
        return low, high, now

    def _group_temperature(self, temperature: np.ndarray) -> np.ndarray:
        means = np.zeros(self.n_zones)
        for group in self.groups:
            if group.size:
                means[group] = np.average(temperature[group], weights=self.zone_area[group])
        return means

    def _features(self, temperature: np.ndarray, outside: np.ndarray, mode: bool, slow: np.ndarray) -> np.ndarray:
        return np.column_stack((
            np.ones(self.n_zones),
            np.clip((outside - temperature) / 20.0, -5.0, 5.0),
            np.clip((slow - temperature) / 5.0, -5.0, 5.0),
            np.clip((self._group_temperature(temperature) - temperature) / 5.0, -5.0, 5.0),
            np.full(self.n_zones, float(mode)),
        ))

    def _learn(self, observed: np.ndarray) -> None:
        delay = int(self.parameters["observation_delay"])
        if self.previous_observed is None or len(self.history) <= delay:
            return
        applied = list(self.history)[-(delay + 1)]
        old = self.previous_observed
        power = (applied["conductance"] * (applied["supply"] - observed) + applied["reheat"]) / 1000.0
        features = self._features(old, applied["outside"], applied["mode"], applied["slow"])
        x = np.column_stack((features, power))
        delta = np.clip(observed - old, -15.0, 15.0)
        prediction = np.einsum("ij,ij->i", self.theta, x)
        remaining = delta - prediction
        rate = float(self.parameters["disturbance_rate"])
        self.model_error = 0.94 * self.model_error + 0.06 * np.minimum(np.abs(remaining - self.residual), 2.0)
        self.residual = np.clip((1.0 - rate) * self.residual + rate * remaining, -5.0, 5.0)

    def _free_drift(self, temperature: np.ndarray, outside: np.ndarray, mode: bool) -> np.ndarray:
        features = self._features(temperature, outside, mode, self.slow_temperature)
        return np.clip(np.einsum("ij,ij->i", self.theta[:, :5], features) + self.residual, -5.0, 5.0)

    def _native_action(self, kind: str, value: Any, low: float, high: float) -> Any:
        spec = self.action_norm.get(kind)
        if spec is None:
            spec = next((v for k, v in self.action_norm.items() if str(k).endswith(kind)), None)
        if spec:
            low = float(spec.get("min_native_value", low))
            high = float(spec.get("max_native_value", high))
            out_low = float(spec.get("min_normalized_value", -1.0))
            out_high = float(spec.get("max_normalized_value", 1.0))
        else:
            out_low, out_high = -1.0, 1.0
        return np.clip(out_low + (np.asarray(value) - low) * (out_high - out_low) / max(high - low, 1e-12), out_low, out_high)

    def _choose_ahu(self, group: np.ndarray, temperature: np.ndarray, free: np.ndarray,
                    low: np.ndarray, high: np.ndarray, max_flow: np.ndarray,
                    outside: float, water: float) -> dict[str, Any]:
        """Joint supply-temperature, economizer, airflow, and reheat search."""
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        response = self.theta[group, 5]
        capacity = max_flow[group]
        inside = float(np.average(t, weights=self.zone_area[group]))
        targets = np.array([285.0, 287.0, 289.0, 291.0, 293.0, 295.0, 297.0, 299.0, 302.0, 305.0])
        targets = np.concatenate((targets, [float(np.clip(np.min(hi) - 1.5, 285.0, 305.0))]))
        setpoint = np.repeat(targets, 2)
        recirc = np.full_like(setpoint, self.MAX_RECIRCULATION)
        if outside < inside - 0.5:
            recirc[1::2] = np.clip((targets - outside) / max(inside - outside, 1e-6), 0.0, self.MAX_RECIRCULATION)
        mixed = recirc * inside + (1.0 - recirc) * outside
        supply = np.minimum(mixed, setpoint)
        sa = supply[:, None]
        # Invert the implicit thermal model at the two comfort boundaries.
        cool_need = np.maximum(t + d - hi, 0.0) * 1000.0 / response
        heat_need = np.maximum(lo - t - d, 0.0) * 1000.0 / response
        cooling_flow = cool_need[None, :] / (self.AIR_CAPACITY * np.maximum(hi[None, :] - sa, 0.05))
        heating_flow = heat_need[None, :] / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo[None, :], 0.5))
        # Once the water coil saturates, more cold supply air reduces net
        # heating. The maximum useful heating flow occurs where the coil can
        # just lift the supply stream to the discharge-temperature limit.
        maximum_water_heat = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
        maximum_heating_flow = maximum_water_heat / (
            self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1)
        )
        heating_flow = np.minimum(heating_flow, maximum_heating_flow)
        needed_flow = np.maximum(cooling_flow, heating_flow)
        fraction = np.max(needed_flow / capacity[None, :], axis=1)
        pressure = np.clip(self.DESIGN_PRESSURE * fraction ** 2, self.MIN_PRESSURE, self.DESIGN_PRESSURE)
        pressure_ratio = np.sqrt(pressure / self.DESIGN_PRESSURE)
        dampers = np.clip(needed_flow / (capacity[None, :] * pressure_ratio[:, None]), self.MIN_DAMPER, 1.0)
        flow = dampers * capacity[None, :] * pressure_ratio[:, None]
        conductance = flow * self.AIR_CAPACITY
        water_gap = np.maximum(water - sa, 0.0)
        wanted_reheat = np.maximum((lo[None, :] - t[None, :] - d[None, :]) * 1000.0 / response[None, :]
                                    + conductance * (lo[None, :] - sa), 0.0)
        reheat_limit = np.minimum(
            conductance * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
            self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * water_gap,
        )
        reheat = np.minimum(wanted_reheat, reheat_limit)
        predicted = (t[None, :] + d[None, :] + response[None, :] * (conductance * sa + reheat) / 1000.0) / (
            1.0 + response[None, :] * conductance / 1000.0
        )
        violation = np.maximum(lo[None, :] - predicted, 0.0) + np.maximum(predicted - hi[None, :], 0.0)
        thermal_penalty = np.sum(violation + 2.0 * violation ** 2, axis=1)
        total_flow = flow.sum(axis=1)
        fan = total_flow * pressure * (2.0 - recirc) / 0.9
        chiller = total_flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0.0) / 3.5
        gas = reheat.sum(axis=1)
        objective = fan + chiller + self.parameters["gas_cost_ratio"] * gas
        objective += self.parameters["comfort_cost"] * thermal_penalty
        # The off candidate removes the enforced ventilation floor when the
        # building's own thermal inertia can keep this AHU's zones comfortable.
        off_prediction = t + d
        off_violation = np.maximum(lo - off_prediction, 0.0) + np.maximum(off_prediction - hi, 0.0)
        off_objective = self.parameters["comfort_cost"] * np.sum(off_violation + 2.0 * off_violation ** 2)
        best = int(np.argmin(objective))
        if off_objective <= objective[best]:
            return {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": 0.7,
                    "damper": np.full(group.size, self.MIN_DAMPER), "conductance": np.zeros(group.size),
                    "supply": np.full(group.size, mixed[best]), "reheat": np.zeros(group.size)}
        return {"run": 1, "pressure": float(pressure[best]), "setpoint": float(setpoint[best]),
                "recirc": float(recirc[best]), "damper": dampers[best],
                "conductance": conductance[best], "supply": np.full(group.size, supply[best]),
                "reheat": reheat[best]}

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        obs = np.asarray(obs, dtype=float).reshape(-1)
        if obs.size != len(self.field_names):
            raise ValueError(f"Observation has {obs.size} fields; expected {len(self.field_names)}")
        observed = self._zone_temperatures(obs)
        if self.slow_temperature is None:
            self.slow_temperature = observed.copy()
        self._learn(observed)
        outside_ahu = np.array([
            self._temperature(obs, index, "outside_air_temperature_sensor", 290.0)
            for index in self.outside_obs
        ])
        outside = outside_ahu[self.zone_ahu]
        mode = bool(obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else True
        temperature = observed.copy()
        if self.history and int(self.parameters["observation_delay"]) == 1:
            last = self.history[-1]
            drift = self._free_drift(observed, last["outside"], last["mode"])
            gain = self.theta[:, 5] / 1000.0
            temperature = (observed + drift + gain * (last["conductance"] * last["supply"] + last["reheat"])) / (
                1.0 + gain * last["conductance"]
            )
            temperature = np.clip(temperature, observed - 8.0, observed + 8.0)
        low, high, mode = self._band(obs, temperature)
        free = self._free_drift(temperature, outside, mode)
        max_flow = np.full(self.n_zones, 2.0)
        valid = self.zone_flow_obs >= 0
        if np.any(valid):
            flow_reading = obs[self.zone_flow_obs[valid]]
            max_flow[valid] = np.where(np.isfinite(flow_reading) & (flow_reading > 0.0), flow_reading, 2.0)
        max_flow = np.clip(max_flow, 0.01, 100.0)
        water_observed = self._temperature(obs, self.water_sensor, "supply_water_temperature_sensor", 340.0)
        heat_demand = np.any(temperature + free < low)
        if heat_demand:
            self.last_heating_step = self.step_count
        recent_heat = self.step_count - self.last_heating_step < 24
        water_target = self.parameters["hot_water_target"] if recent_heat else 310.0
        water_available = water_observed
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.n_zones)
        supply = outside.copy()
        reheat = np.zeros(self.n_zones)
        for i, group in enumerate(self.groups):
            if not group.size:
                continue
            choice = self._choose_ahu(group, temperature, free, low, high, max_flow,
                                      float(outside_ahu[i]), float(water_available))
            discrete[i] = choice["run"]
            continuous[self.temp_indices[i]] = self._native_action(
                f"{self.ahu_ids[i]}_supply_air_temperature_setpoint", choice["setpoint"], 285.0, 305.0)
            continuous[self.pressure_indices[i]] = self._native_action(
                f"{self.ahu_ids[i]}_supply_air_static_pressure_setpoint", choice["pressure"], 0.0, 2000.0)
            continuous[self.recirculation_indices[i]] = self._native_action(
                f"{self.ahu_ids[i]}_recirculation_percentage_command", choice["recirc"], 0.0, 1.0)
            continuous[self.damper_indices[group]] = self._native_action(
                "supply_air_damper_percentage_command", choice["damper"], 0.0, 1.0)
            conductance[group] = choice["conductance"]
            supply[group] = choice["supply"]
            reheat[group] = choice["reheat"]
        if np.any(reheat > 10.0):
            # Reheat can also be needed to protect a satisfied zone from the
            # cold air supplied to its neighbour. Keep the boiler available in
            # that case even when there was no free-floating heating demand.
            self.last_heating_step = self.step_count
            water_target = self.parameters["hot_water_target"]
        # The valve law is Q = Kv * sqrt(dP) * rho_w * cp_w * (Tw - Ta).
        # Choose pressure from the most demanding valve, then allocate each
        # valve its own heat.  This avoids running the pump at 20 bar by habit.
        valve_need = reheat / (self.WATER_VALVE_CAPACITY * np.maximum(water_available - supply, 1.0))
        pressure_water = float(np.clip(np.max(valve_need) ** 2 * 1.05, 0.0, 20.0))
        if pressure_water > 1e-8:
            valves = np.clip(valve_need / math.sqrt(pressure_water), 0.0, 1.0)
            discrete[-1] = 1
        else:
            valves = np.zeros(self.n_zones)
        continuous[self.valve_indices] = self._native_action("reheat_valve_percentage_command", valves, 0.0, 1.0)
        if self.water_indices:
            continuous[self.water_indices[0]] = self._native_action("supply_water_temperature_setpoint", water_target, 310.0, 350.0)
        if len(self.pressure_indices) > self.num_ahus:
            continuous[self.pressure_indices[-1]] = self._native_action("differential_pressure_setpoint", pressure_water, 0.0, 20.0)
        # Record the physically delivered quantity, including actuator caps.
        actual_reheat = np.minimum(
            self.WATER_VALVE_CAPACITY * math.sqrt(pressure_water) * valves * np.maximum(water_available - supply, 0.0),
            conductance * np.maximum(self.MAX_DISCHARGE_K - supply, 0.0),
        )
        self.history.append({"conductance": conductance, "supply": supply,
                             "reheat": actual_reheat, "outside": outside.copy(),
                             "mode": mode, "slow": self.slow_temperature.copy()})
        self.slow_temperature += (temperature - self.slow_temperature) / 48.0
        self.previous_observed = observed.copy()
        self.step_count += 1
        action = {"continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
                  "discrete_action": discrete.astype(np.int32)}
        self.last_action = action
        return action



"""Deterministic thermal-control adaptations, developed against frozen V35.

Attribution: Daniel Wu's public analytical controller supplies the zone model,
observer, SAT/mixing search, fan reset and hydraulic allocation, unchanged in
public_daniel_thermal.py. No neural weights or RL are loaded here.
https://www.kaggle.com/code/danielwuu/cpu-b-conditional-hotwater-20261022
https://www.kaggle.com/code/danielwuu/cpu-a-alpha075-control-20261022
V35's telemetry principle is retained: reject nonphysical data and keep acting.
https://github.com/smart-buildings-2026/starter-kit

The public observer assumes T_next=(T+d+g*(G*T_supply+H))/(1+g*G).
Here G=rho*cp*q [W/K], H [W], g [K/W per decision], d [K/decision].
V41 tests bounded recursive least squares for the six observable heat-balance
coefficients, with exponential forgetting, instead of fixed geometry priors.
P <- (P-K*x.T*P)/lambda; K=P*x/(lambda+x.T*P*x).
Bounds and clipped innovations are engineering hypotheses, not calibrated
confidence intervals. Native five-minute reward, physics and limits decide gains.
V42 tests a modest reserve derived from past prediction error. That error is
not calibrated uncertainty and this reserve is not a comfort guarantee.
"""
import numpy as np


class GuardedJointThermalPolicy(TransferPolicy):
    name = 'facilities_v40_joint_thermal'

    def _zone_temperatures(self, obs):
        value = super()._zone_temperatures(obs)
        previous = self.previous_observed if self.previous_observed is not None else np.mean(self.comfort_band)
        return np.where(np.isfinite(value) & (value >= 150.) & (value <= 400.), value, previous)

    def get_action(self, obs):
        action = super().get_action(obs)
        self.last_diagnostics = dict(model_error_mean_K=float(np.mean(self.model_error)),
            model_residual_mean_K=float(np.mean(self.residual)),
            thermal_response_mean_K_per_kW=float(np.mean(self.theta[:, 5])))
        return action


def bounded_rls(theta, covariance, x, target, lower, upper, forgetting=.997):
    """Independent per-zone least-squares updates; caller supplies past data only."""
    px = np.einsum('nij,nj->ni', covariance, x)
    denominator = forgetting + np.einsum('ni,ni->n', x, px)
    gain = px / np.maximum(denominator[:, None], 1e-9)
    innovation = np.clip(target - np.einsum('ni,ni->n', theta, x), -2., 2.)
    fitted = np.clip(theta + gain * innovation[:, None], lower, upper)
    updated = (covariance - np.einsum('ni,nj->nij', gain, px)) / forgetting
    updated = .5 * (updated + updated.transpose(0, 2, 1))
    return fitted, updated


class IdentifiedJointThermalPolicy(GuardedJointThermalPolicy):
    name = 'facilities_v41_identified_thermal'

    def reset(self):
        super().reset()
        self._thermal_prior = self.theta[:, 5].copy()

    def _learn(self, observed):
        delay = int(self.parameters['observation_delay'])
        if self.previous_observed is None or len(self.history) <= delay:
            return
        applied = list(self.history)[-(delay + 1)]
        power = (applied['conductance'] * (applied['supply'] - observed) + applied['reheat']) / 1000.
        features = self._features(self.previous_observed, applied['outside'], applied['mode'], applied['slow'])
        x = np.column_stack((features, power))
        delta = observed - self.previous_observed
        valid = np.isfinite(x).all(axis=1) & np.isfinite(delta) & (np.abs(delta) <= 3.)
        lower = np.zeros_like(self.theta)
        upper = np.ones_like(self.theta) * np.array([2., 5., 2., 2., 2., 1.])
        lower[:, 0] = -2.
        lower[:, 5] = .5 * self._thermal_prior
        upper[:, 5] = 1.5 * self._thermal_prior
        if np.any(valid):
            fit, covariance = bounded_rls(self.theta[valid], self.covariance[valid], x[valid],
                delta[valid] - self.residual[valid], lower[valid], upper[valid],
                float(self.parameters['forgetting_factor']))
            self.theta[valid], self.covariance[valid] = fit, covariance
        remaining = np.clip(delta - np.einsum('ni,ni->n', self.theta, x), -5., 5.)
        self.model_error = .94 * self.model_error + .06 * np.minimum(np.abs(remaining-self.residual), 2.)
        rate = float(self.parameters['disturbance_rate'])
        self.residual = np.clip((1-rate)*self.residual + rate*remaining, -5., 5.)


class ErrorReserveJointThermalPolicy(GuardedJointThermalPolicy):
    name = 'facilities_v42_error_reserve_thermal'

    def _band(self, obs, temperature):
        low, high, mode = super()._band(obs, temperature)
        if mode:
            extra = np.minimum(np.clip(.5*(self.model_error-.08), 0., .25), .25*np.maximum(high-low, 0.))
            low, high = low+extra, high-extra
        return low, high, mode


NOV03_MODELS = {c.name: c for c in (GuardedJointThermalPolicy, IdentifiedJointThermalPolicy,
                                   ErrorReserveJointThermalPolicy)}


"""Four isolated operating-point variations of frozen V42, authorized Nov 3.

Analytical controller attribution and native model equations are preserved in
public_daniel_thermal.py and facilities_nov03_models.py.
https://www.kaggle.com/code/danielwuu/cpu-a-alpha075-control-20261022
These constants are control hypotheses evaluated with the native reward.
"""


class LeanReserveThermalPolicy(ErrorReserveJointThermalPolicy):
    name = 'facilities_v43_lean_reserve_thermal'
    DEFAULTS = dict(ErrorReserveJointThermalPolicy.DEFAULTS, comfort_margin=.08)


class WiderReserveThermalPolicy(ErrorReserveJointThermalPolicy):
    name = 'facilities_v44_wider_reserve_thermal'
    DEFAULTS = dict(ErrorReserveJointThermalPolicy.DEFAULTS, comfort_margin=.20)


class GradualRecoveryThermalPolicy(ErrorReserveJointThermalPolicy):
    name = 'facilities_v45_gradual_recovery_thermal'
    DEFAULTS = dict(ErrorReserveJointThermalPolicy.DEFAULTS, recovery_steps=2.)


class HeatingCostThermalPolicy(ErrorReserveJointThermalPolicy):
    name = 'facilities_v46_heating_cost_thermal'
    DEFAULTS = dict(ErrorReserveJointThermalPolicy.DEFAULTS, gas_cost_ratio=.45)


NOV03_RELEASE = {42: ErrorReserveJointThermalPolicy, 43: LeanReserveThermalPolicy,
                 44: WiderReserveThermalPolicy, 45: GradualRecoveryThermalPolicy,
                 46: HeatingCostThermalPolicy}

class IdentifiedReservePolicy(IdentifiedJointThermalPolicy, ErrorReserveJointThermalPolicy):
    name = "identified_reserve"

from collections import deque
from typing import Any, Mapping
import copy
import math
import numpy as np
import re
class CausalIdentifiedReservePolicy(IdentifiedReservePolicy):
    """Keep the supplied bounded fit; measure actual forecast error first.

    Computing reserve from the already-fitted equation residual can conceal
    prediction error. Use the old coefficients to predict the newly received
    temperature, then fit them and update the reserve from that prior forecast.
    All inputs are observations and actions already available in this episode.
    """

    name = "causal_identified"

    def _learn(self, observed):
        delay = int(self.parameters["observation_delay"])
        if self.previous_observed is None or len(self.history) <= delay:
            return
        applied = list(self.history)[-(delay + 1)]
        old = self.previous_observed
        features = self._features(old, applied["outside"], applied["mode"], applied["slow"])
        drift = np.einsum("ij,ij->i", self.theta[:, :5], features) + self.residual
        gain = self.theta[:, 5] / 1000.0
        prediction = (old + drift + gain * (applied["conductance"] * applied["supply"] + applied["reheat"])) / (
            1.0 + gain * applied["conductance"])
        error = np.where(np.isfinite(observed - prediction), np.minimum(np.abs(observed - prediction), 2.0), 2.0)
        previous_error = self.model_error.copy()
        super()._learn(observed)
        self.model_error = 0.94 * previous_error + 0.06 * error

class WarmStandbyPolicy(CausalIdentifiedReservePolicy):
    """Keep the existing hot setpoint for 36 hours after measured heat demand.

    The public controller drops the requested water temperature after two
    hours without demand. Reheating that reservoir the following morning can
    dominate short cold-period losses. A longer hold costs tank dissipation
    but avoids daily forced cooling and repeated recovery of stored heat.
    Demand timing is episode-local; no future weather or station ID is read.
    """

    name = "causal_warm_standby"
    HOLD_STEPS = 36 * 12

    def _native_action(self, kind, value, low, high):
        if (kind == "supply_water_temperature_setpoint"
                and self.step_count - self.last_heating_step < self.HOLD_STEPS):
            value = self.parameters["hot_water_target"]
        return super()._native_action(kind, value, low, high)

class WeekendWaterHoldPolicy(WarmStandbyPolicy):
    """Carry the warm reservoir through a longer pause after heat demand."""

    name = "warm_hold72"
    HOLD_STEPS = 72 * 12

class DeepFastRecoveryPolicy(WeekendWaterHoldPolicy):
    """Use a 274 K empty-period floor and one-step requested band recovery."""

    name = "hold72_deep_fast_recovery"
    DEFAULTS = dict(WeekendWaterHoldPolicy.DEFAULTS, standby_minimum=274.0, recovery_steps=1.0)

class EmptyDayConsistentPolicy(DeepFastRecoveryPolicy):
    """Use the empty-day band but keep the real schedule mode in the model."""

    name = "deep_empty_day_consistent_model"
    EMPTY_CONFIRMATION_HOURS = 2.0

    def reset(self):
        super().reset()
        self.empty_day_relaxed_steps = 0

    def _band(self, obs, temperature):
        low, high, schedule_mode = super()._band(obs, temperature)
        if not schedule_mode or self.occupancy_index is None:
            return low, high, schedule_mode
        occupants = float(obs[self.occupancy_index])
        elapsed = (self._hour(obs) - self.start_hour) % 24.0
        scheduled_duration = (self.end_hour - self.start_hour) % 24.0
        if (not np.isfinite(occupants) or occupants != 0.0
                or not self.EMPTY_CONFIRMATION_HOURS <= elapsed < scheduled_duration):
            return low, high, schedule_mode
        self.empty_day_relaxed_steps += 1
        # Empty low/high limits control the AHU allocation independently of
        # this bit. Schedule-driven internal heat is still physically active,
        # so keep its real mode for free drift and history['mode']. Historical
        # learning/observer calls then naturally use their own stored modes.
        return (np.full(self.n_zones, self.parameters["standby_minimum"]),
                np.full(self.n_zones, self.parameters["standby_maximum"]), schedule_mode)

    def experiment_diagnostics(self):
        return {"empty_day_relaxed_steps": self.empty_day_relaxed_steps}

class FineSupplySearchPolicy(WarmStandbyPolicy):
    """Enrich the supplied SAT search from coarse points to a 0.5 K grid."""

    name = "warm_fine_sat"

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        # The physical equations, limits and cost weights below match V42.
        # The 0.5 K grid includes every original fixed setpoint candidate.
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        response = self.theta[group, 5]
        capacity = max_flow[group]
        inside = float(np.average(t, weights=self.zone_area[group]))
        targets = np.arange(285.0, 305.01, 0.5)
        targets = np.concatenate((targets, [float(np.clip(np.min(hi) - 1.5, 285.0, 305.0))]))
        setpoint = np.repeat(targets, 2)
        recirc = np.full_like(setpoint, self.MAX_RECIRCULATION)
        if outside < inside - 0.5:
            recirc[1::2] = np.clip((targets - outside) / max(inside - outside, 1e-6), 0.0, self.MAX_RECIRCULATION)
        mixed = recirc * inside + (1.0 - recirc) * outside
        supply = np.minimum(mixed, setpoint)
        sa = supply[:, None]
        cool_need = np.maximum(t + d - hi, 0.0) * 1000.0 / response
        heat_need = np.maximum(lo - t - d, 0.0) * 1000.0 / response
        cooling_flow = cool_need[None, :] / (self.AIR_CAPACITY * np.maximum(hi[None, :] - sa, 0.05))
        heating_flow = heat_need[None, :] / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo[None, :], 0.5))
        maximum_water_heat = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
        maximum_heating_flow = maximum_water_heat / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1))
        heating_flow = np.minimum(heating_flow, maximum_heating_flow)
        needed_flow = np.maximum(cooling_flow, heating_flow)
        fraction = np.max(needed_flow / capacity[None, :], axis=1)
        pressure = np.clip(self.DESIGN_PRESSURE * fraction ** 2, self.MIN_PRESSURE, self.DESIGN_PRESSURE)
        pressure_ratio = np.sqrt(pressure / self.DESIGN_PRESSURE)
        dampers = np.clip(needed_flow / (capacity[None, :] * pressure_ratio[:, None]), self.MIN_DAMPER, 1.0)
        flow = dampers * capacity[None, :] * pressure_ratio[:, None]
        conductance = flow * self.AIR_CAPACITY
        water_gap = np.maximum(water - sa, 0.0)
        wanted_reheat = np.maximum((lo[None, :] - t[None, :] - d[None, :]) * 1000.0 / response[None, :]
                                    + conductance * (lo[None, :] - sa), 0.0)
        reheat_limit = np.minimum(conductance * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
                                  self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * water_gap)
        reheat = np.minimum(wanted_reheat, reheat_limit)
        predicted = (t[None, :] + d[None, :] + response[None, :] * (conductance * sa + reheat) / 1000.0) / (
            1.0 + response[None, :] * conductance / 1000.0)
        violation = np.maximum(lo[None, :] - predicted, 0.0) + np.maximum(predicted - hi[None, :], 0.0)
        thermal_penalty = np.sum(violation + 2.0 * violation ** 2, axis=1)
        total_flow = flow.sum(axis=1)
        fan = total_flow * pressure * (2.0 - recirc) / 0.9
        chiller = total_flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0.0) / 3.5
        gas = reheat.sum(axis=1)
        objective = fan + chiller + self.parameters["gas_cost_ratio"] * gas
        objective += self.parameters["comfort_cost"] * thermal_penalty
        off_prediction = t + d
        off_violation = np.maximum(lo - off_prediction, 0.0) + np.maximum(off_prediction - hi, 0.0)
        off_objective = self.parameters["comfort_cost"] * np.sum(off_violation + 2.0 * off_violation ** 2)
        best = int(np.argmin(objective))
        if off_objective <= objective[best]:
            return {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": 0.7,
                    "damper": np.full(group.size, self.MIN_DAMPER), "conductance": np.zeros(group.size),
                    "supply": np.full(group.size, mixed[best]), "reheat": np.zeros(group.size)}
        return {"run": 1, "pressure": float(pressure[best]), "setpoint": float(setpoint[best]),
                "recirc": float(recirc[best]), "damper": dampers[best], "conductance": conductance[best],
                "supply": np.full(group.size, supply[best]), "reheat": reheat[best]}

class EmptyDayConsistentFineLeanPolicy(EmptyDayConsistentPolicy):
    """Combine consistent empty-day features with fine SAT and a lean margin."""

    name = "deep_empty_consistent_fine_margin08"
    DEFAULTS = dict(DeepFastRecoveryPolicy.DEFAULTS, comfort_margin=.08)

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        return FineSupplySearchPolicy._choose_ahu(
            self, group, temperature, free, low, high, max_flow, outside, water)

class StableMarginPolicy(EmptyDayConsistentFineLeanPolicy):
    """Halve fixed padding only for zones with small causal forecast error."""

    name = "deep_empty_stable_margin04"
    ERROR_THRESHOLD_K = .01
    FIXED_MARGIN_FRACTION = .5

    def reset(self):
        super().reset()
        self.adaptive_margin_band_calls = 0
        self.adaptive_margin_zone_decisions = 0

    def _eligible_margin_zones(self):
        error = self.model_error
        return np.isfinite(error) & (error >= 0.0) & (error <= self.ERROR_THRESHOLD_K)

    def _band(self, obs, temperature):
        previous_empty_count = self.empty_day_relaxed_steps
        low, high, physical_mode = super()._band(obs, temperature)
        # EmptyDayConsistentPolicy deliberately replaces both bands with
        # exact standby limits. A changed counter identifies this call, even
        # if earlier observations already triggered empty-day relaxation.
        if self.empty_day_relaxed_steps != previous_empty_count:
            return low, high, physical_mode
        soon = (bool(obs[self.comfort_soon_index] > .5)
                if self.comfort_soon_index is not None else bool(physical_mode))
        if not (physical_mode or soon):
            return low, high, physical_mode
        reduction = max(0.0, float(self.parameters["comfort_margin"])) * (1.0 - self.FIXED_MARGIN_FRACTION)
        eligible = self._eligible_margin_zones()
        if not reduction or not np.any(eligible):
            return low, high, physical_mode
        # Eligibility is below the inherited .08 K error-reserve threshold,
        # so the reserve is exactly zero for these zones. Keep all other
        # bands untouched. Undo/reapply only the inherited recovery transform
        # to remove fixed padding at its original point before recovery; this
        # also preserves prestart semantics for configured recovery >1.
        recovery = max(1.0, float(self.parameters["recovery_steps"]))
        t = temperature[eligible]
        old_low, old_high = low[eligible], high[eligible]
        target_low = np.where(old_low > t, t + recovery * (old_low - t), old_low) - reduction
        target_high = np.where(old_high < t, t + recovery * (old_high - t), old_high) + reduction
        low = low.copy()
        high = high.copy()
        low[eligible] = np.minimum(target_low, t + np.maximum((target_low - t) / recovery, 0.0))
        high[eligible] = np.maximum(target_high, t - np.maximum((t - target_high) / recovery, 0.0))
        self.adaptive_margin_band_calls += 1
        self.adaptive_margin_zone_decisions += int(np.count_nonzero(eligible))
        return low, high, physical_mode

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),
                "adaptive_margin_band_calls": self.adaptive_margin_band_calls,
                "adaptive_margin_zone_decisions": self.adaptive_margin_zone_decisions}

class VacancyBoundaryTolerancePolicy(EmptyDayConsistentFineLeanPolicy):
    """Correct only roundoff at a vacancy boundary, leaving prestart intact."""

    CLOCK_TOLERANCE_HOURS = 1e-6  # 3.6 ms; far below a five-minute decision.

    def _band(self, obs, temperature):
        before = self.empty_day_relaxed_steps
        low, high, mode = super()._band(obs, temperature)
        if (not mode or self.empty_day_relaxed_steps != before
                or self.occupancy_index is None):
            return low, high, mode
        occupants = float(obs[self.occupancy_index])
        if not np.isfinite(occupants) or occupants != 0.0:
            return low, high, mode
        raw_elapsed = self._hour(obs) - self.start_hour
        elapsed = 0.0 if abs(raw_elapsed) <= self.CLOCK_TOLERANCE_HOURS else raw_elapsed % 24.0
        duration = (self.end_hour - self.start_hour) % 24.0
        if (abs(elapsed - self.EMPTY_CONFIRMATION_HOURS) <= self.CLOCK_TOLERANCE_HOURS
                and elapsed < duration):
            self.empty_day_relaxed_steps += 1
            return (np.full(self.n_zones, self.parameters["standby_minimum"]),
                    np.full(self.n_zones, self.parameters["standby_maximum"]), mode)
        return low, high, mode

class StableHalfHourVacancyPolicy(StableMarginPolicy, VacancyBoundaryTolerancePolicy):
    """Compose stable half-padding with thirty-minute current-zero timing."""

    name = "deep_empty_confirm30m_stable_margin04"
    EMPTY_CONFIRMATION_HOURS = .5

class DemandSized340Policy(StableHalfHourVacancyPolicy):
    """Revisit the 340 K demand-sized reserve around the new best policy."""

    name = "best_water_demand340"
    MIN_HEATING_TARGET_K = 340.0
    COIL_CAPACITY_HEADROOM = .95
    TARGET_HEADROOM_K = 2.0

    def reset(self):
        super().reset()
        self.held_water_target = None
        self.observed_water_for_reserve = 340.0
        self.required_water_target = 310.0
        self.initial_water_temperature = None
        self.maximum_water_target = 310.0
        self.maximum_required_water_target = 310.0
        self.capacity_limited_target_requests = 0
        self.demand_sized_water_steps = 0

    def get_action(self, obs):
        self.observed_water_for_reserve = self._temperature(
            np.asarray(obs), self.water_sensor, "supply_water_temperature_sensor", 340.0)
        self.required_water_target = 310.0
        return super().get_action(obs)

    def _required_target(self, group, temperature, free, low, max_flow, choice):
        if not choice["run"]:
            return 310.0
        supply = choice["supply"]
        heating_need = np.maximum(low[group] - temperature[group] - free[group], 0.0) * 1000.0 / self.theta[group, 5]
        # Recover useful airflow before the inherited search clips it to the
        # current water capacity. Inspecting only selected reheat would never
        # request sufficient recovery from a cold, water-limited reservoir.
        desired_flow = heating_need / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - low[group], .5))
        desired_conductance = np.maximum(
            choice["conductance"], self.AIR_CAPACITY * np.minimum(desired_flow, max_flow[group]))
        wanted_reheat = np.maximum((low[group] - temperature[group] - free[group]) * 1000.0 / self.theta[group, 5] + desired_conductance * (low[group] - supply), 0.0)
        air_limit = desired_conductance * np.maximum(self.MAX_DISCHARGE_K - supply, 0.0)
        feasible_reheat = np.minimum(wanted_reheat, air_limit)
        active = feasible_reheat > 10.0
        if not np.any(active):
            return 310.0
        maximum_water_conductance = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * self.COIL_CAPACITY_HEADROOM
        targets = supply + feasible_reheat / maximum_water_conductance + self.TARGET_HEADROOM_K
        uncapped_target = float(np.max(targets[active]))
        self.maximum_required_water_target = max(self.maximum_required_water_target, uncapped_target)
        if uncapped_target > 350.0:
            self.capacity_limited_target_requests += 1
        return float(np.clip(uncapped_target, 310.0, 350.0))

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        self.required_water_target = max(
            self.required_water_target,
            self._required_target(group, temperature, free, low, max_flow, choice))
        return choice

    def _native_action(self, kind, value, low, high):
        if kind != "supply_water_temperature_setpoint":
            return super()._native_action(kind, value, low, high)
        if self.step_count - self.last_heating_step < self.HOLD_STEPS:
            if self.held_water_target is None:
                self.initial_water_temperature = self.observed_water_for_reserve
                self.held_water_target = float(np.clip(
                    max(self.MIN_HEATING_TARGET_K, self.observed_water_for_reserve), 310.0, 350.0))
            self.held_water_target = min(350.0, max(self.held_water_target, self.required_water_target))
            value = self.held_water_target
            self.demand_sized_water_steps += 1
        else:
            value = 310.0
            self.held_water_target = None
        self.maximum_water_target = max(self.maximum_water_target, float(value))
        # Encode directly with the inherited normalizer law. Calling the
        # ancestor water-hold override here would replace the sized target
        # with 345 K. Non-water actuators still use the exact parent path.
        spec = self.action_norm.get(kind)
        if spec is None:
            spec = next((v for k, v in self.action_norm.items() if str(k).endswith(kind)), None)
        if spec:
            low = float(spec.get("min_native_value", low))
            high = float(spec.get("max_native_value", high))
            out_low = float(spec.get("min_normalized_value", -1.0))
            out_high = float(spec.get("max_normalized_value", 1.0))
        else:
            out_low, out_high = -1.0, 1.0
        return np.clip(out_low + (np.asarray(value) - low) * (out_high - out_low) / max(high - low, 1e-12), out_low, out_high)

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),
                "initial_reserve_water_k": self.initial_water_temperature,
                "maximum_water_target_k": self.maximum_water_target,
                "maximum_required_water_target_k": self.maximum_required_water_target,
                "capacity_limited_target_requests": self.capacity_limited_target_requests,
                "demand_sized_water_steps": self.demand_sized_water_steps,
                "held_water_target_k": self.held_water_target}

class SignedDemandSized320Policy(DemandSized340Policy):
    """Screen signed feasible duty with a 320 K qualified reservoir floor."""

    name = "best_water_signed320"
    MIN_HEATING_TARGET_K = 320.0

class NearMinimumPumpPressurePolicy(SignedDemandSized320Policy):
    """Retain 0.1 percent pressure reserve above the feasible valve minimum."""

    name = "best_water_pump_safety001"
    PRESSURE_SAFETY_FACTOR = 1.001
    VALVE_KV_M3_PER_HOUR = .108
    FLOW_PRODUCT_TOLERANCE = 8.0 * np.finfo(np.float32).eps

    def reset(self):
        super().reset()
        self.hydraulic_adjusted_steps = 0
        self.hydraulic_capacity_tie_steps = 0
        self.hydraulic_quantization_fallback_steps = 0
        self.hydraulic_power_wsteps_before = 0.0
        self.hydraulic_power_wsteps_after = 0.0
        self.hydraulic_maximum_flow_product_error = 0.0
        self.hydraulic_maximum_history_heat_correction_w = 0.0

    def _normalization_limits(self, kind, native_low, native_high):
        spec = self.action_norm.get(kind)
        if spec is None:
            spec = next((value for key, value in self.action_norm.items()
                         if str(key).endswith(kind)), None)
        if spec:
            return (float(spec.get("min_native_value", native_low)),
                    float(spec.get("max_native_value", native_high)),
                    float(spec.get("min_normalized_value", -1.0)),
                    float(spec.get("max_normalized_value", 1.0)))
        return float(native_low), float(native_high), -1.0, 1.0

    @staticmethod
    def _decode_action(value, limits):
        native_low, native_high, out_low, out_high = limits
        return native_low + (np.asarray(value, dtype=float) - out_low) * (
            native_high - native_low) / (out_high - out_low)

    def _encode_action_upward(self, kind, desired, limits, default_low, default_high):
        # Float32 action rounding must not silently remove the planned flow.
        encoded = np.asarray(self._native_action(kind, desired, default_low, default_high), dtype=np.float32)
        decoded = self._decode_action(encoded, limits)
        encoded = np.where(decoded < desired,
                           np.nextafter(encoded, np.float32(np.inf)), encoded).astype(np.float32)
        return np.clip(encoded, -1.0, 1.0).astype(np.float32)

    def get_action(self, obs):
        action = super().get_action(obs)
        if (len(self.pressure_indices) <= self.num_ahus
                or not action["discrete_action"][-1]):
            return action
        pressure_kind = "differential_pressure_setpoint"
        valve_kind = "reheat_valve_percentage_command"
        pressure_limits = self._normalization_limits(pressure_kind, 0.0, 20.0)
        valve_limits = self._normalization_limits(valve_kind, 0.0, 1.0)
        if (not np.isfinite(pressure_limits + valve_limits).all()
                or pressure_limits[1] <= pressure_limits[0]
                or pressure_limits[3] <= pressure_limits[2]
                or valve_limits[1] <= valve_limits[0]
                or valve_limits[3] <= valve_limits[2]):
            self.hydraulic_quantization_fallback_steps += 1
            return action
        continuous = action["continuous_action"]
        pressure_index = self.pressure_indices[-1]
        old_pressure = float(self._decode_action(continuous[pressure_index], pressure_limits))
        old_valves = np.clip(self._decode_action(continuous[self.valve_indices], valve_limits), 0.0, 1.0)
        if not np.isfinite(old_pressure) or old_pressure <= 0.0 or not np.isfinite(old_valves).all():
            return action
        # Respect the actual metadata valve cap, not an assumed full opening.
        valve_cap = min(1.0, valve_limits[1])
        if valve_cap <= 0.0:
            return action
        flow_product = old_valves * math.sqrt(old_pressure)
        hydraulic_scale = 100000.0 * self.VALVE_KV_M3_PER_HOUR / 3600.0
        old_power = hydraulic_scale * old_pressure * float(np.sum(flow_product))
        self.hydraulic_power_wsteps_before += old_power
        minimum_pressure = (float(np.max(flow_product)) / valve_cap) ** 2
        target_pressure = min(old_pressure, max(0.0, pressure_limits[0],
                                               minimum_pressure * self.PRESSURE_SAFETY_FACTOR))
        if target_pressure <= 0.0 or target_pressure >= old_pressure:
            self.hydraulic_capacity_tie_steps += 1
            self.hydraulic_power_wsteps_after += old_power
            return action
        encoded_pressure = self._encode_action_upward(
            pressure_kind, target_pressure, pressure_limits, 0.0, 20.0)
        new_pressure = float(self._decode_action(encoded_pressure, pressure_limits))
        if not (0.0 < new_pressure < old_pressure and new_pressure <= 20.0):
            self.hydraulic_quantization_fallback_steps += 1
            self.hydraulic_power_wsteps_after += old_power
            return action
        desired_valves = flow_product / math.sqrt(new_pressure)
        encoded_valves = self._encode_action_upward(
            valve_kind, desired_valves, valve_limits, 0.0, 1.0)
        new_valves = np.clip(self._decode_action(encoded_valves, valve_limits), 0.0, 1.0)
        new_product = new_valves * math.sqrt(new_pressure)
        difference = new_product - flow_product
        tolerance = self.FLOW_PRODUCT_TOLERANCE * np.maximum(1.0, flow_product)
        if (np.any(desired_valves > valve_cap)
                or np.any(new_valves > valve_cap + self.FLOW_PRODUCT_TOLERANCE)
                or np.any(np.abs(difference) > tolerance)
                or np.any(difference < -tolerance)):
            self.hydraulic_quantization_fallback_steps += 1
            self.hydraulic_power_wsteps_after += old_power
            return action
        new_power = hydraulic_scale * new_pressure * float(np.sum(new_product))
        if new_power >= old_power:
            self.hydraulic_quantization_fallback_steps += 1
            self.hydraulic_power_wsteps_after += old_power
            return action
        continuous[pressure_index] = encoded_pressure
        continuous[self.valve_indices] = encoded_valves
        # History must describe the new normalized/quantized commands. This
        # also accounts for metadata caps that clipped the parent's planned
        # pressure or valves. Every non-reheat history field stays unchanged.
        history = self.history[-1]
        delivered_reheat = np.minimum(
            self.WATER_VALVE_CAPACITY * new_product
            * np.maximum(self.observed_water_for_reserve - history["supply"], 0.0),
            history["conductance"] * np.maximum(self.MAX_DISCHARGE_K - history["supply"], 0.0))
        self.hydraulic_maximum_history_heat_correction_w = max(
            self.hydraulic_maximum_history_heat_correction_w,
            float(np.max(np.abs(delivered_reheat - history["reheat"]))))
        history["reheat"] = delivered_reheat
        self.last_action = action
        self.hydraulic_adjusted_steps += 1
        self.hydraulic_power_wsteps_after += new_power
        self.hydraulic_maximum_flow_product_error = max(
            self.hydraulic_maximum_flow_product_error, float(np.max(np.abs(difference))))
        return action

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),
                "hydraulic_adjusted_steps": self.hydraulic_adjusted_steps,
                "hydraulic_capacity_tie_steps": self.hydraulic_capacity_tie_steps,
                "hydraulic_quantization_fallback_steps": self.hydraulic_quantization_fallback_steps,
                "hydraulic_power_wsteps_before": self.hydraulic_power_wsteps_before,
                "hydraulic_power_wsteps_after": self.hydraulic_power_wsteps_after,
                "hydraulic_maximum_flow_product_error": self.hydraulic_maximum_flow_product_error,
                "hydraulic_maximum_history_heat_correction_w": self.hydraulic_maximum_history_heat_correction_w}

class DemandTrackingWaterPolicy(SignedDemandSized320Policy):
    """Stop maintaining requested capacity no longer supported by demand.

    During the inherited 72-hour qualified hold, command the greater of the
    present feasible duty, 320 K, and observed stored temperature. No earlier
    command is treated as measured stored heat. The inherited expiry still
    releases the reserve to 310 K; initial idle observations cannot qualify it.
    """

    name = "water_current_demand_nov10"
    DEMAND_MEMORY_STEPS = 0
    COAST_AFTER_EXPIRY = False

    def reset(self):
        super().reset()
        self.water_demand_window = deque()
        self.water_reserve_ever_qualified = False
        self.water_target_observed = 340.0
        self.last_valid_water_observation = None
        self.water_observation_valid = False
        self.invalid_water_observations = 0
        self.water_requested_peak_release_steps = 0
        self.water_requested_peak_release_k = 0.0
        self.water_coast_steps = 0
        self.water_peak_memory_steps = 0
        self.water_observed_above_native_cap_steps = 0

    def _tank_observation(self, obs):
        """Decode current public water using the frozen measurement convention.

        Bad measurements use the last finite observation, then the preceding
        command, then the best controller's 340 K fallback. This fallback is
        solely a reserve bound: idle or reset state does not become qualified.
        """
        fallback = self.last_valid_water_observation
        if fallback is None:
            fallback = self.held_water_target if self.held_water_target is not None else 340.0
        index = self.water_sensor
        if index is None or index >= obs.size:
            return float(fallback), False
        raw = float(obs[index])
        if np.isfinite(raw) and 150.0 < raw < 450.0:
            return raw, True
        norm = self.obs_norm.get("supply_water_temperature_sensor", {})
        mean = float(norm.get("sample_mean", 340.0))
        std = float(norm.get("sample_std", math.sqrt(norm.get("sample_variance", 1.0))))
        decoded = raw * std + mean
        if np.isfinite(decoded) and 150.0 < decoded < 450.0:
            return float(decoded), True
        return float(fallback), False

    def get_action(self, obs):
        flat_obs = np.asarray(obs, dtype=float).reshape(-1)
        self.water_target_observed, self.water_observation_valid = self._tank_observation(flat_obs)
        if self.water_observation_valid:
            self.last_valid_water_observation = self.water_target_observed
        else:
            self.invalid_water_observations += 1
        return super().get_action(flat_obs)

    def _remembered_demand(self, current):
        if self.DEMAND_MEMORY_STEPS <= 0:
            return current
        # This deque stores only requirements calculated from observations
        # available at that decision, never the future command or actual tank.
        while self.water_demand_window and (
                self.step_count - self.water_demand_window[0][0] >= self.DEMAND_MEMORY_STEPS):
            self.water_demand_window.popleft()
        if self.water_demand_window and self.water_demand_window[-1][0] == self.step_count:
            self.water_demand_window[-1] = (self.step_count, current)
        else:
            self.water_demand_window.append((self.step_count, current))
        remembered = max(demand for _, demand in self.water_demand_window)
        if remembered > current:
            self.water_peak_memory_steps += 1
        return remembered

    def _water_target(self):
        qualified = self.step_count - self.last_heating_step < self.HOLD_STEPS
        observed = float(np.clip(self.water_target_observed, 150.0, 450.0))
        if qualified:
            if self.held_water_target is None:
                self.initial_water_temperature = observed
            self.water_reserve_ever_qualified = True
            current = float(self.required_water_target)
            if not np.isfinite(current):
                current = 350.0  # Do not turn a malformed capacity request into low reserve.
            current = float(np.clip(current, 310.0, 350.0))
            remembered = self._remembered_demand(current)
            value = min(350.0, max(self.MIN_HEATING_TARGET_K, observed, remembered))
            previous = self.held_water_target
            if previous is not None and value < previous:
                self.water_requested_peak_release_steps += 1
                self.water_requested_peak_release_k += previous - value
            self.held_water_target = value
            self.demand_sized_water_steps += 1
        else:
            self.water_demand_window.clear()
            self.held_water_target = None
            if self.COAST_AFTER_EXPIRY and self.water_reserve_ever_qualified:
                # Preserve attained storage without heating to an old request.
                # This can add dissipation versus baseline expiry, and is an
                # independent experiment; the 96-hour hold did not transfer.
                value = float(np.clip(observed, 310.0, 350.0))
                self.water_coast_steps += 1
            else:
                value = 310.0
        self.maximum_water_target = max(self.maximum_water_target, value)
        return value

    def _native_action(self, kind, value, low, high):
        if kind != "supply_water_temperature_setpoint":
            return super()._native_action(kind, value, low, high)
        value = self._water_target()
        # Direct native encoding is necessary: ancestor water overrides would
        # replace the selected demand target with their fixed 345 K hold.
        spec = self.action_norm.get(kind)
        if spec is None:
            spec = next((v for k, v in self.action_norm.items() if str(k).endswith(kind)), None)
        if spec:
            low = float(spec.get("min_native_value", low))
            high = float(spec.get("max_native_value", high))
            out_low = float(spec.get("min_normalized_value", -1.0))
            out_high = float(spec.get("max_normalized_value", 1.0))
        else:
            out_low, out_high = -1.0, 1.0
        if self.water_target_observed > high:
            self.water_observed_above_native_cap_steps += 1
        return np.clip(out_low + (np.asarray(value) - low) * (out_high - out_low)
                       / max(high - low, 1e-12), out_low, out_high)

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),
                "water_reserve_ever_qualified": self.water_reserve_ever_qualified,
                "water_requested_peak_release_steps": self.water_requested_peak_release_steps,
                "water_requested_peak_release_k": self.water_requested_peak_release_k,
                "water_peak_memory_steps": self.water_peak_memory_steps,
                "water_coast_steps": self.water_coast_steps,
                "invalid_water_observations": self.invalid_water_observations,
                "water_observed_above_native_cap_steps": self.water_observed_above_native_cap_steps,
                "last_valid_water_observation_k": self.last_valid_water_observation}

class ObservedWaterCoastPolicy(DemandTrackingWaterPolicy):
    """Preserve attained reservoir heat after reserve expiry without old-peak heat."""

    name = "water_observed_coast_nov10"
    COAST_AFTER_EXPIRY = True

class StorageARXPolicy(ObservedWaterCoastPolicy):
    name="coast_storage_arx_nov12"
    MAX_RESPONSE_RATIO=4.
    INITIAL_STORAGE_RETENTION=.7

    def reset(self):
        super().reset()
        gain=self.theta[:,5]*1.1
        self.arx_theta=np.column_stack((self.theta[:,0],self.theta[:,1],
                                      np.full(self.n_zones,self.INITIAL_STORAGE_RETENTION),
                                      -self.INITIAL_STORAGE_RETENTION*gain,
                                      self.theta[:,4],gain))
        self.arx_prior=gain.copy()
        diagonal=np.asarray([.12,.2,.15,.3,.16,.8])
        self.arx_covariance=np.broadcast_to(np.diag(diagonal),(self.n_zones,6,6)).copy()
        self.arx_residual=np.zeros(self.n_zones)
        self.arx_previous_delta=np.zeros(self.n_zones)
        self.arx_observed=None
        self.arx_current_delta=np.zeros(self.n_zones)
        self.arx_observer_mode=True
        self.arx_updates=0
        self.arx_error_sum=0.
        self.arx_error_count=0
        self.theta[:,5]=gain/(1.+self.arx_theta[:,1]/20.)

    def _band(self,obs,temperature):
        self.arx_observer_mode=False
        return super()._band(obs,temperature)

    def _arx_features(self,temperature,outside,mode,delta,previous_power):
        return np.column_stack((np.ones(self.n_zones),
                                np.clip((outside-temperature)/20.,-5.,5.),
                                np.clip(delta,-8.,8.),np.clip(previous_power/1000.,-100.,100.),
                                np.full(self.n_zones,float(mode))))

    def _free_drift(self,temperature,outside,mode):
        if self.arx_observed is None:
            return super()._free_drift(temperature,outside,mode)
        if self.arx_observer_mode:
            delta=self.arx_current_delta
            previous=list(self.history)[-2] if len(self.history)>=2 else None
        else:
            delta=temperature-self.arx_observed
            previous=self.history[-1] if self.history else None
        power=(previous["conductance"]*(previous["supply"]-temperature)+previous["reheat"]
               if previous is not None else np.zeros(self.n_zones))
        features=self._arx_features(temperature,outside,mode,delta,power)
        multiplier=1.+self.arx_theta[:,1]/20.
        return np.clip((np.einsum("ij,ij->i",self.arx_theta[:,:5],features)+self.arx_residual)/multiplier,-5.,5.)

    def _learn(self,observed):
        self.arx_observer_mode=True
        old=self.previous_observed
        current_delta=np.zeros(self.n_zones) if old is None else observed-old
        if old is not None and len(self.history)>1:
            applied=self.history[-2]
            previous=self.history[-3] if len(self.history)>2 else None
            previous_power=(previous["conductance"]*(previous["supply"]-old)+previous["reheat"]
                            if previous is not None else np.zeros(self.n_zones))
            before=self._arx_features(old,applied["outside"],applied["mode"],self.arx_previous_delta,previous_power)
            raw=self.arx_theta
            multiplier=1.+raw[:,1]/20.
            gain=raw[:,5]/1000.
            drift=np.einsum("ij,ij->i",raw[:,:5],before)+self.arx_residual
            prediction=(multiplier*old+drift+gain*(applied["conductance"]*applied["supply"]+applied["reheat"]))/(
                multiplier+gain*applied["conductance"])
            error=np.where(np.isfinite(observed-prediction),np.minimum(np.abs(observed-prediction),2.),2.)
            self.model_error=.94*self.model_error+.06*error
            endpoint=self._arx_features(observed,applied["outside"],applied["mode"],self.arx_previous_delta,previous_power)
            power=(applied["conductance"]*(applied["supply"]-observed)+applied["reheat"])/1000.
            x=np.column_stack((endpoint,power))
            valid=np.isfinite(x).all(axis=1)&np.isfinite(current_delta)&(np.abs(current_delta)<=8.)
            if np.any(valid):
                covariance=self.arx_covariance[valid]
                magnitude=np.max(np.sum(np.abs(covariance),axis=2),axis=1)
                covariance*=np.minimum(1.,10./np.maximum(magnitude,1e-12))[:,None,None]
                px=np.einsum("nij,nj->ni",covariance,x[valid])
                forgetting=float(self.parameters["forgetting_factor"])
                den=forgetting+np.einsum("ni,ni->n",x[valid],px)
                kg=px/np.maximum(den[:,None],1e-9)
                innovation=np.clip(current_delta[valid]-self.arx_residual[valid]-np.einsum(
                    "ij,ij->i",raw[valid],x[valid]),-2.,2.)
                proposed=raw[valid]+kg*innovation[:,None]
                lower=np.zeros_like(proposed)
                upper=np.ones_like(proposed)*np.asarray([2.,10.,.99,0.,2.,1.])
                lower[:,0]=-2.
                lower[:,3]=-4.
                lower[:,5]=.25*self.arx_prior[valid]
                upper[:,5]=self.MAX_RESPONSE_RATIO*self.arx_prior[valid]
                proposed=np.clip(proposed,lower,upper)
                proposed[:,3]=np.maximum(proposed[:,3],-.99*proposed[:,5])
                self.arx_theta[valid]=proposed
                updated=(covariance-np.einsum("ni,nj->nij",kg,px))/forgetting
                self.arx_covariance[valid]=.5*(updated+updated.transpose(0,2,1))
                self.arx_updates+=1
                self.arx_error_sum+=float(np.sum(np.abs(observed[valid]-prediction[valid])))
                self.arx_error_count+=int(np.count_nonzero(valid))
            remaining=np.clip(current_delta-np.einsum("ij,ij->i",self.arx_theta,x),-5.,5.)
            remaining=np.where(np.isfinite(remaining),remaining,self.arx_residual)
            rate=float(self.parameters["disturbance_rate"])
            self.arx_residual=np.clip((1.-rate)*self.arx_residual+rate*remaining,-5.,5.)
        self.arx_observed=observed.copy()
        self.arx_previous_delta=current_delta.copy()
        self.arx_current_delta=current_delta.copy()
        multiplier=1.+self.arx_theta[:,1]/20.
        self.theta[:,5]=self.arx_theta[:,5]/multiplier
        self.residual=self.arx_residual/multiplier

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),"arx_updates":self.arx_updates,
                "arx_prefit_mean_absolute_error_k":self.arx_error_sum/max(1,self.arx_error_count),
                "arx_increment_coefficient_mean":float(np.mean(self.arx_theta[:,2])),
                "arx_previous_power_coefficient_mean":float(np.mean(self.arx_theta[:,3]))}

class GatedStorageARXPolicy(StorageARXPolicy):
    name="coast_gated_storage_arx_nov12"
    STORAGE_ERROR_RATIO=.9
    MIN_GATE_STEPS=24
    MAX_STORAGE_ZONE_FRACTION=1.
    RECOVERY_ONLY=False

    def reset(self):
        super().reset()
        self.reference_observer=ObservedWaterCoastPolicy(self.metadata,self.action_spec,self.parameters)
        self.storage_gate=np.zeros(self.n_zones,dtype=bool)
        self.reference_prefit_error=np.full(self.n_zones,.08)
        self.storage_prefit_error=np.full(self.n_zones,.08)
        self.gated_model_zone_steps=0
        self.gated_recovery_steps=0
        self.storage_reference_ratio_sum=0.
        self.storage_context_allowed=True

    def get_action(self,obs):
        flat=np.asarray(obs,dtype=float).reshape(-1)
        mode=bool(flat[self.comfort_now_index]>.5) if self.comfort_now_index is not None else True
        soon=bool(flat[self.comfort_soon_index]>.5) if self.comfort_soon_index is not None else mode
        hour=self._hour(flat)
        self.storage_context_allowed=(not self.RECOVERY_ONLY or soon or
                                      (mode and (hour-self.start_hour)%24.<2.))
        return super().get_action(flat)

    def _learn(self,observed):
        reference=self.reference_observer
        reference.previous_observed=None if self.previous_observed is None else self.previous_observed.copy()
        reference.history=deque((copy.deepcopy(entry) for entry in self.history),maxlen=3)
        reference.slow_temperature=self.slow_temperature.copy()
        reference._learn(observed)
        self.reference_prefit_error=reference.model_error.copy()
        # Restore the ARX forecast reserve before advancing its fit; preceding
        # action selection may have switched self.model_error to reference.
        self.model_error=self.storage_prefit_error.copy()
        super()._learn(observed)
        self.storage_prefit_error=self.model_error.copy()
        raw_response=self.arx_theta[:,5]/(1.+self.arx_theta[:,1]/20.)
        reference_response=reference.theta[:,5]
        useful=(self.step_count>=self.MIN_GATE_STEPS)&self.storage_context_allowed
        valid=(np.isfinite(raw_response)&(raw_response>.01)&np.isfinite(self.storage_prefit_error)
               &np.isfinite(self.reference_prefit_error)&(self.reference_prefit_error>.002))
        self.storage_gate=valid&useful&(self.storage_prefit_error<self.STORAGE_ERROR_RATIO*self.reference_prefit_error)
        ratio=raw_response/np.maximum(reference_response,.01)
        # Avoid selecting a gain direction not supported by safe bounded plant
        # behavior, even when a short quiet-fit residual happens to be tiny.
        self.storage_gate&=(ratio>=.35)&(ratio<=2.5)
        self.theta=reference.theta.copy()
        self.theta[self.storage_gate,5]=raw_response[self.storage_gate]
        self.residual=reference.residual.copy()
        self.model_error=np.where(self.storage_gate,self.storage_prefit_error,self.reference_prefit_error)
        count=int(np.count_nonzero(self.storage_gate))
        self.gated_model_zone_steps+=count
        if count:
            self.storage_reference_ratio_sum+=float(np.sum(self.storage_prefit_error[self.storage_gate]/
                                                           self.reference_prefit_error[self.storage_gate]))

    def _free_drift(self,temperature,outside,mode):
        reference=self.reference_observer
        reference.slow_temperature=self.slow_temperature
        baseline=reference._free_drift(temperature,outside,mode)
        if not np.any(self.storage_gate):
            return baseline
        storage=super()._free_drift(temperature,outside,mode)
        return np.where(self.storage_gate,storage,baseline)

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),"gated_storage_zone_steps":self.gated_model_zone_steps,
                "gated_storage_mean_error_ratio":self.storage_reference_ratio_sum/max(1,self.gated_model_zone_steps),
                "reference_prefit_error_k":float(np.mean(self.reference_prefit_error)),
                "storage_prefit_error_k":float(np.mean(self.storage_prefit_error)),"storage_recovery_only":self.RECOVERY_ONLY}

class StorageObserverOnlyPolicy(GatedStorageARXPolicy):
    """Use gated storage only to reconstruct the currently delayed temperature."""

    name = "split_storage_observer_nov12"
    OBSERVER_BLEND = 1.0
    MIN_GATE_STEPS = 24

    def _learn(self, observed):
        super()._learn(observed)
        self.split_reference_gain = self.reference_observer.theta[:, 5].copy()

    def _free_drift(self, temperature, outside, mode):
        baseline = self.reference_observer._free_drift(temperature, outside, mode)
        if not self.arx_observer_mode or not np.any(self.storage_gate):
            return baseline
        storage = super()._free_drift(temperature, outside, mode)
        return baseline + self.OBSERVER_BLEND * (storage - baseline)

    def _band(self, obs, temperature):
        # The parent just completed delay compensation. Restore the reference
        # inverse gain/reserve before computing targets and any action plan.
        self.theta = self.reference_observer.theta.copy()
        self.residual = self.reference_observer.residual.copy()
        self.model_error = self.reference_prefit_error.copy()
        return super()._band(obs, temperature)

class IntermediateRecirculationPolicy(SignedDemandSized320Policy):
    """Add two intermediate native ratios when they provide new mixed air."""

    name = "best_water_recirc_intermediate"
    RECIRCULATION_GRID = (.4, .55)
    ORIGINAL_POINT_COUNT = 84

    def reset(self):
        super().reset()
        self.recirculation_candidate_steps = 0
        self.recirculation_extra_choices = 0
        self.recirculation_objective_gain_sum = 0.0
        self.recirculation_lowest_selected_supply_k = 305.0

    def _operating_points(self, group, temperature, high, outside):
        inside = float(np.average(temperature[group], weights=self.zone_area[group]))
        # Exact frozen FineSupplySearchPolicy prefix, including dynamic SAT.
        targets = np.arange(285.0, 305.01, .5)
        targets = np.concatenate((targets, [float(np.clip(np.min(high[group]) - 1.5, 285.0, 305.0))]))
        setpoint = np.repeat(targets, 2)
        recirc = np.full_like(setpoint, self.MAX_RECIRCULATION)
        if outside < inside - .5:
            recirc[1::2] = np.clip((targets - outside) / max(inside - outside, 1e-6), 0.0, self.MAX_RECIRCULATION)
        if not (np.isfinite(inside) and np.isfinite(outside) and outside < inside - .5):
            return setpoint, recirc
        original_mixed = recirc * inside + (1.0 - recirc) * outside
        original_supply = np.minimum(original_mixed, setpoint)
        ratios = np.asarray(self.RECIRCULATION_GRID, dtype=float)
        mixed = ratios * inside + (1.0 - ratios) * outside
        # No new colder envelope, and no redundant maximum-recirculation or
        # coil-active intermediate points. The native 305 K SAT passes each
        # admitted mixture through unchanged under the physical cooling law.
        feasible = ((ratios >= 0.0) & (ratios < self.MAX_RECIRCULATION)
                    & (mixed >= float(np.min(original_supply)))
                    & (mixed <= float(np.max(original_supply))) & (mixed <= 305.0))
        ratios = ratios[feasible]
        if not ratios.size:
            return setpoint, recirc
        return (np.concatenate((setpoint, np.full(ratios.size, 305.0))),
                np.concatenate((recirc, ratios)))

    def _candidate_objectives(self, group, temperature, free, low, high, max_flow, outside, water):
        # All physical equations and objective weights are the frozen fine
        # search. Only its operating point arrays acquire appended mixtures.
        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        response = self.theta[group, 5]
        capacity = max_flow[group]
        inside = float(np.average(t, weights=self.zone_area[group]))
        setpoint, recirc = self._operating_points(group, temperature, high, outside)
        mixed = recirc * inside + (1.0 - recirc) * outside
        supply = np.minimum(mixed, setpoint)
        sa = supply[:, None]
        cool_need = np.maximum(t + d - hi, 0.0) * 1000.0 / response
        heat_need = np.maximum(lo - t - d, 0.0) * 1000.0 / response
        cooling_flow = cool_need[None, :] / (self.AIR_CAPACITY * np.maximum(hi[None, :] - sa, .05))
        heating_flow = heat_need[None, :] / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo[None, :], .5))
        maximum_water_heat = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
        maximum_heating_flow = maximum_water_heat / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, .1))
        heating_flow = np.minimum(heating_flow, maximum_heating_flow)
        needed_flow = np.maximum(cooling_flow, heating_flow)
        fraction = np.max(needed_flow / capacity[None, :], axis=1)
        pressure = np.clip(self.DESIGN_PRESSURE * fraction ** 2, self.MIN_PRESSURE, self.DESIGN_PRESSURE)
        pressure_ratio = np.sqrt(pressure / self.DESIGN_PRESSURE)
        dampers = np.clip(needed_flow / (capacity[None, :] * pressure_ratio[:, None]), self.MIN_DAMPER, 1.0)
        flow = dampers * capacity[None, :] * pressure_ratio[:, None]
        conductance = flow * self.AIR_CAPACITY
        water_gap = np.maximum(water - sa, 0.0)
        wanted_reheat = np.maximum((lo[None, :] - t[None, :] - d[None, :]) * 1000.0 / response[None, :]
                                    + conductance * (lo[None, :] - sa), 0.0)
        reheat_limit = np.minimum(conductance * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
                                  self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * water_gap)
        reheat = np.minimum(wanted_reheat, reheat_limit)
        predicted = (t[None, :] + d[None, :] + response[None, :] * (conductance * sa + reheat) / 1000.0) / (
            1.0 + response[None, :] * conductance / 1000.0)
        violation = np.maximum(lo[None, :] - predicted, 0.0) + np.maximum(predicted - hi[None, :], 0.0)
        thermal_penalty = np.sum(violation + 2.0 * violation ** 2, axis=1)
        total_flow = flow.sum(axis=1)
        fan = total_flow * pressure * (2.0 - recirc) / .9
        chiller = total_flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0.0) / 3.5
        gas = reheat.sum(axis=1)
        objective = fan + chiller + self.parameters["gas_cost_ratio"] * gas
        objective += self.parameters["comfort_cost"] * thermal_penalty
        off_prediction = t + d
        off_violation = np.maximum(lo - off_prediction, 0.0) + np.maximum(off_prediction - hi, 0.0)
        off_objective = self.parameters["comfort_cost"] * np.sum(off_violation + 2.0 * off_violation ** 2)
        return {"objective": objective, "off_objective": float(off_objective),
                "setpoint": setpoint, "recirc": recirc, "mixed": mixed, "supply": supply,
                "pressure": pressure, "dampers": dampers, "conductance": conductance,
                "reheat": reheat, "predicted": predicted}

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        data = self._candidate_objectives(group, temperature, free, low, high, max_flow, outside, water)
        best = int(np.argmin(data["objective"]))
        if data["objective"].size > self.ORIGINAL_POINT_COUNT:
            self.recirculation_candidate_steps += 1
        if data["off_objective"] <= data["objective"][best]:
            choice = {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": .7,
                      "damper": np.full(group.size, self.MIN_DAMPER), "conductance": np.zeros(group.size),
                      "supply": np.full(group.size, data["mixed"][best]), "reheat": np.zeros(group.size)}
        else:
            if best >= self.ORIGINAL_POINT_COUNT:
                self.recirculation_extra_choices += 1
                self.recirculation_objective_gain_sum += float(
                    np.min(data["objective"][:self.ORIGINAL_POINT_COUNT]) - data["objective"][best])
                self.recirculation_lowest_selected_supply_k = min(
                    self.recirculation_lowest_selected_supply_k, float(data["supply"][best]))
            choice = {"run": 1, "pressure": float(data["pressure"][best]), "setpoint": float(data["setpoint"][best]),
                      "recirc": float(data["recirc"][best]), "damper": data["dampers"][best],
                      "conductance": data["conductance"][best], "supply": np.full(group.size, data["supply"][best]),
                      "reheat": data["reheat"][best]}
        # The parent search wrapper sizes the current-best signed water
        # reserve from its selected air-side choice. Preserve that wrapper's
        # law here because this search deliberately replaces the parent call.
        self.required_water_target = max(
            self.required_water_target,
            self._required_target(group, temperature, free, low, max_flow, choice))
        return choice

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),
                "recirculation_candidate_steps": self.recirculation_candidate_steps,
                "recirculation_extra_choices": self.recirculation_extra_choices,
                "recirculation_objective_gain_sum": self.recirculation_objective_gain_sum,
                "recirculation_lowest_selected_supply_k": self.recirculation_lowest_selected_supply_k}

class FullRecirculationGridPolicy(IntermediateRecirculationPolicy):
    """Screen every tenth of native recirculation below the inherited cap."""

    name = "best_water_recirc_grid10"
    RECIRCULATION_GRID = (0.0, .1, .2, .3, .4, .5, .6)

class ObserverGridPumpPolicy(NearMinimumPumpPressurePolicy, StorageObserverOnlyPolicy, FullRecirculationGridPolicy):
    name = "observer_grid_pump_nov12"

def storage_temperature_step(temperature, previous_delta, previous_conductance,
                             previous_supply, previous_reheat, conductance,
                             supply, reheat, outside, mode, theta, residual):
    temperature = np.asarray(temperature, dtype=float)
    theta = np.asarray(theta, dtype=float)
    previous_power = previous_conductance * (previous_supply-temperature) + previous_reheat
    feature = np.stack((np.ones_like(temperature),
                        np.clip((outside-temperature)/20., -5., 5.),
                        np.clip(previous_delta, -8., 8.),
                        np.clip(previous_power/1000., -100., 100.),
                        np.broadcast_to(np.asarray(mode, dtype=float), temperature.shape)), axis=-1)
    multiplier = 1.+theta[..., 1]/20.
    drift = np.clip((np.sum(theta[..., :5]*feature, axis=-1)+residual)/multiplier, -5., 5.)
    gain = theta[..., 5]/(1000.*multiplier)
    return (temperature+drift+gain*(conductance*supply+reheat))/(1.+gain*conductance)

class ShortStorageHeatingPlanPolicy(ObserverGridPumpPolicy):
    name='storage_heat_plan3_nov13'
    PLAN_STEPS=3
    CHARGE_MARGINS_K=(.2,.45)
    MIN_PLAN_SAVING=.02
    MAX_PLAN_ERROR_K=.06
    MIN_QUALIFIED_FRACTION=.5
    ENABLE_PLAN=True

    def reset(self):
        super().reset()
        self.plan_mode=False
        self.plan_soon=False
        self.plan_hour=self.start_hour
        self.plan_parent_choices=0
        self.plan_eligible_groups=0
        self.plan_charge_choices=0
        self.plan_predicted_saving_wsteps=0.
        self.plan_maximum_charge_k=0.

    def _band(self,obs,temperature):
        low,high,mode=super()._band(obs,temperature)
        self.plan_mode=bool(mode)
        self.plan_soon=bool(obs[self.comfort_soon_index]>.5) if self.comfort_soon_index is not None else bool(mode)
        self.plan_hour=self._hour(obs)
        return low,high,mode

    def _plain_choice(self,group,temperature,drift,low,high,max_flow,outside,water):
        # The pure candidate producer has no reserve, history, or selected
        # action counters. Do not call the mutating parent selection wrapper.
        data=self._candidate_objectives(group,temperature,drift,low,high,max_flow,outside,water)
        best=int(np.argmin(data['objective']))
        if data['off_objective']<=data['objective'][best]:
            return {'run':0,'pressure':0.,'setpoint':305.,'recirc':.7,
                    'damper':np.full(group.size,self.MIN_DAMPER),'conductance':np.zeros(group.size),
                    'supply':np.full(group.size,data['mixed'][best]),'reheat':np.zeros(group.size)}
        return {'run':1,'pressure':float(data['pressure'][best]),'setpoint':float(data['setpoint'][best]),
                'recirc':float(data['recirc'][best]),'damper':data['dampers'][best].copy(),
                'conductance':data['conductance'][best].copy(),'supply':np.full(group.size,data['supply'][best]),
                'reheat':data['reheat'][best].copy()}

    def _plan_step(self,group,state,delta,previous,choice,outside,qualified,slow):
        graph_temperature=state.copy()
        reference=self.reference_observer
        feature=reference._features(graph_temperature,np.full(self.n_zones,outside),self.plan_mode,slow)
        drift=np.clip(np.sum(reference.theta[:,:5]*feature,axis=1)+reference.residual,-5.,5.)
        gain=reference.theta[group,5]/1000.
        fallback=(state[group]+drift[group]+gain*(choice['conductance']*choice['supply']+choice['reheat']))/(
            1.+gain*choice['conductance'])
        storage=storage_temperature_step(state[group],delta,previous['conductance'],previous['supply'],previous['reheat'],
                                        choice['conductance'],choice['supply'],choice['reheat'],outside,self.plan_mode,
                                        self.arx_theta[group],self.arx_residual[group])
        return np.where(qualified,storage,fallback)

    def _rollout_cost(self,group,first,temperature,low,high,max_flow,outside,water,qualified):
        state=temperature.copy()
        slow=self.slow_temperature.copy()
        delta=temperature[group]-self.arx_observed[group]
        last=self.history[-1]
        previous={key:last[key][group].copy() for key in ('conductance','supply','reheat')}
        choice=first
        total=0.
        for step in range(self.PLAN_STEPS):
            if step:
                reference=self.reference_observer
                feature=reference._features(state,np.full(self.n_zones,outside),self.plan_mode,slow)
                drift=np.clip(np.sum(reference.theta[:,:5]*feature,axis=1)+reference.residual,-5.,5.)
                choice=self._plain_choice(group,state,drift,low,high,max_flow,outside,water)
            predicted=self._plan_step(group,state,delta,previous,choice,outside,qualified,slow)
            # Use the original band reserve plus a bounded depth reserve.
            reserve=np.minimum(np.sqrt(step)*self.storage_prefit_error[group],.08)
            violation=np.maximum(low[group]+reserve-predicted,0.)+np.maximum(predicted-high[group]+reserve,0.)
            stage=self.parameters['comfort_cost']*float(np.sum(violation+2.*violation**2))
            if choice['run']:
                flow=float(choice['conductance'].sum())/self.AIR_CAPACITY
                inside=float(np.average(state[group],weights=self.zone_area[group]))
                mixed=choice['recirc']*inside+(1.-choice['recirc'])*outside
                stage+=flow*choice['pressure']*(2.-choice['recirc'])/.9
                stage+=flow*self.AIR_CAPACITY*max(0.,mixed-float(choice['supply'][0]))/3.5
                stage+=self.parameters['gas_cost_ratio']*float(choice['reheat'].sum())
            total+=stage
            slow[group]+=(state[group]-slow[group])/48.
            delta=predicted-state[group]
            state[group]=predicted
            previous={key:np.asarray(choice[key]).copy() for key in ('conductance','supply','reheat')}
        return float(total)

    def _choose_ahu(self,group,temperature,free,low,high,max_flow,outside,water):
        normal=super()._choose_ahu(group,temperature,free,low,high,max_flow,outside,water)
        self.plan_parent_choices+=1
        if (not self.ENABLE_PLAN or not normal['run'] or not self.plan_mode or not self.history
                or self.arx_observed is None or self.plan_hour<self.start_hour+2.
                or self.plan_hour>=self.end_hour-self.PLAN_STEPS/12.
                or not np.any(self.history[-1]['reheat'][group]>50.)
                or np.any(temperature[group]<low[group]-.15)
                or np.any(temperature[group]>high[group]+.15)):
            return normal
        qualified=(self.storage_gate[group] & np.isfinite(self.storage_prefit_error[group])
                   & (self.storage_prefit_error[group]<self.MAX_PLAN_ERROR_K)
                   & np.isfinite(self.arx_theta[group]).all(axis=1))
        if float(np.mean(qualified))<self.MIN_QUALIFIED_FRACTION:
            return normal
        heating=(free[group]<-.005)&(self.history[-1]['reheat'][group]>50.)&qualified
        if not heating.any():
            return normal
        self.plan_eligible_groups+=1
        baseline=self._rollout_cost(group,normal,temperature,low,high,max_flow,outside,water,qualified)
        best,best_cost,best_margin=normal,baseline,0.
        for margin in self.CHARGE_MARGINS_K:
            charge_low=low.copy()
            charge_low[group]=low[group]+np.where(heating,np.minimum(margin,.2*np.maximum(high[group]-low[group],0.)),0.)
            charge=self._plain_choice(group,temperature,free,charge_low,high,max_flow,outside,water)
            if not charge['run']:
                continue
            cost=self._rollout_cost(group,charge,temperature,low,high,max_flow,outside,water,qualified)
            if cost<best_cost:
                best,best_cost,best_margin=charge,cost,margin
        if best is normal or not np.isfinite(best_cost) or best_cost>=baseline*(1.-self.MIN_PLAN_SAVING):
            return normal
        self.plan_charge_choices+=1
        self.plan_predicted_saving_wsteps+=baseline-best_cost
        self.plan_maximum_charge_k=max(self.plan_maximum_charge_k,best_margin)
        self.required_water_target=max(self.required_water_target,self._required_target(group,temperature,free,low,max_flow,best))
        return best

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),'planning_horizon_steps':self.PLAN_STEPS,
                'plan_eligible_groups':self.plan_eligible_groups,'plan_charge_choices':self.plan_charge_choices,
                'plan_predicted_saving_wsteps':self.plan_predicted_saving_wsteps,
                'plan_maximum_charge_k':self.plan_maximum_charge_k}

class ForecastHeatGuardPolicy(ShortStorageHeatingPlanPolicy):
    name='forecast_heat_guard25_nov13'
    ENABLE_PLAN=False
    ENABLE_HEAT_GUARD=True
    GUARD_LIMIT_K=.25
    GUARD_GAIN=.5
    MIN_GUARD_DISAGREEMENT_K=.03
    MAX_GUARD_PRIOR_ERROR_K=.05
    GUARD_FIRST_SERVICE_HOURS=2.

    def reset(self):
        super().reset()
        self.heat_guard_choices=0
        self.heat_guard_zone_decisions=0
        self.heat_guard_added_target_k=0.
        self.heat_guard_predicted_shortfall_k=0.

    def _storage_choice_prediction(self,group,temperature,choice,outside):
        previous=self.history[-1]
        return storage_temperature_step(temperature[group],temperature[group]-self.arx_observed[group],
                                        previous['conductance'][group],previous['supply'][group],previous['reheat'][group],
                                        choice['conductance'],choice['supply'],choice['reheat'],outside,self.plan_mode,
                                        self.arx_theta[group],self.arx_residual[group])

    def _choose_ahu(self,group,temperature,free,low,high,max_flow,outside,water):
        normal=super()._choose_ahu(group,temperature,free,low,high,max_flow,outside,water)
        if (not self.ENABLE_HEAT_GUARD or not normal['run'] or not self.plan_mode or not self.history
                or self.arx_observed is None
                or not np.any(self.history[-1]['reheat'][group]>50.)):
            return normal
        elapsed=(self.plan_hour-self.start_hour)%24.
        if elapsed>=self.GUARD_FIRST_SERVICE_HOURS:
            return normal
        qualified=(self.storage_gate[group] & np.isfinite(self.storage_prefit_error[group])
                   & (self.storage_prefit_error[group]<self.MAX_GUARD_PRIOR_ERROR_K)
                   & (self.history[-1]['reheat'][group]>50.))
        prediction=self._storage_choice_prediction(group,temperature,normal,outside)
        shortfall=np.maximum(low[group]-prediction,0.)
        eligible=qualified & np.isfinite(prediction) & (shortfall>self.MIN_GUARD_DISAGREEMENT_K)
        if not eligible.any():
            return normal
        charge=low.copy()
        lift=np.where(eligible,np.minimum(self.GUARD_GAIN*shortfall,self.GUARD_LIMIT_K),0.)
        charge[group]=np.minimum(high[group]-.05,low[group]+lift)
        added=self._plain_choice(group,temperature,free,charge,high,max_flow,outside,water)
        if not added['run']:
            return normal
        revised=self._storage_choice_prediction(group,temperature,added,outside)
        # Only a strictly smaller qualified predicted shortfall may replace
        # the normal proposal. No post-hoc action mutation is performed.
        old_loss=float(np.sum(shortfall[eligible]))
        new_loss=float(np.sum(np.maximum(low[group][eligible]-revised[eligible],0.)))
        if not np.isfinite(new_loss) or new_loss>=old_loss-1e-6:
            return normal
        self.heat_guard_choices+=1
        self.heat_guard_zone_decisions+=int(eligible.sum())
        self.heat_guard_added_target_k+=float(lift.sum())
        self.heat_guard_predicted_shortfall_k+=old_loss-new_loss
        self.required_water_target=max(self.required_water_target,self._required_target(group,temperature,free,charge,max_flow,added))
        return added

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),'heat_guard_choices':self.heat_guard_choices,
                'heat_guard_zone_decisions':self.heat_guard_zone_decisions,
                'heat_guard_added_target_k':self.heat_guard_added_target_k,
                'heat_guard_predicted_shortfall_reduction_k':self.heat_guard_predicted_shortfall_k,
                'heat_guard_limit_k':self.GUARD_LIMIT_K,'heat_guard_first_service_hours':self.GUARD_FIRST_SERVICE_HOURS}

def heating_target_increment(shortfall,reference_response,forecast_response,conductance):
    reference_gain=np.maximum(np.asarray(reference_response,dtype=float),.01)/1000.
    forecast_gain=np.maximum(np.asarray(forecast_response,dtype=float),.01)/1000.
    sensitivity=(forecast_gain/reference_gain)*(1.+reference_gain*conductance)/(1.+forecast_gain*conductance)
    return np.asarray(shortfall,dtype=float)/np.maximum(sensitivity,.1)

class RefinedForecastHeatPolicy(ForecastHeatGuardPolicy):
    name='refined_heat_guard50_nov13'
    GUARD_LIMIT_K=.5
    REFINEMENT_PASSES=2

    def reset(self):
        super().reset()
        self.heat_refinement_passes=0

    def _choose_ahu(self,group,temperature,free,low,high,max_flow,outside,water):
        # Bypass only the parent's fixed-gain guard. The confirmed physical
        # proposal, grid/pump law and disabled multi-step planner remain.
        normal=ShortStorageHeatingPlanPolicy._choose_ahu(self,group,temperature,free,low,high,max_flow,outside,water)
        if (not self.ENABLE_HEAT_GUARD or not normal['run'] or not self.plan_mode or not self.history
                or self.arx_observed is None or (self.plan_hour-self.start_hour)%24.>=self.GUARD_FIRST_SERVICE_HOURS
                or not np.any(self.history[-1]['reheat'][group]>50.)):
            return normal
        qualified=(self.storage_gate[group] & np.isfinite(self.storage_prefit_error[group])
                   & (self.storage_prefit_error[group]<self.MAX_GUARD_PRIOR_ERROR_K)
                   & (self.history[-1]['reheat'][group]>50.))
        prediction=self._storage_choice_prediction(group,temperature,normal,outside)
        shortfall=np.maximum(low[group]-prediction,0.)
        eligible=qualified & np.isfinite(prediction) & (shortfall>self.MIN_GUARD_DISAGREEMENT_K)
        if not eligible.any():
            return normal
        original_loss=float(np.sum(shortfall[eligible]))
        best,best_loss=normal,original_loss
        cumulative=np.zeros(group.size)
        best_lift=cumulative.copy()
        for _ in range(self.REFINEMENT_PASSES):
            predicted=self._storage_choice_prediction(group,temperature,best,outside)
            gap=np.maximum(low[group]-predicted,0.)
            storage_response=self.arx_theta[group,5]/(1.+self.arx_theta[group,1]/20.)
            increment=heating_target_increment(gap,self.theta[group,5],storage_response,best['conductance'])
            cumulative=np.where(eligible,np.minimum(cumulative+np.clip(increment,0.,self.GUARD_LIMIT_K),self.GUARD_LIMIT_K),0.)
            requested=low.copy()
            requested[group]=np.minimum(high[group]-.05,low[group]+cumulative)
            candidate=self._plain_choice(group,temperature,free,requested,high,max_flow,outside,water)
            if not candidate['run']:
                break
            revised=self._storage_choice_prediction(group,temperature,candidate,outside)
            loss=float(np.sum(np.maximum(low[group][eligible]-revised[eligible],0.)))
            self.heat_refinement_passes+=1
            if not np.isfinite(loss) or loss>=best_loss-1e-6:
                break
            best,best_loss,best_lift=candidate,loss,cumulative.copy()
        if best is normal:
            return normal
        self.heat_guard_choices+=1
        self.heat_guard_zone_decisions+=int(eligible.sum())
        self.heat_guard_added_target_k+=float(best_lift.sum())
        self.heat_guard_predicted_shortfall_k+=original_loss-best_loss
        required_low=low.copy()
        required_low[group]+=best_lift
        self.required_water_target=max(self.required_water_target,self._required_target(group,temperature,free,required_low,max_flow,best))
        return best

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),'heat_refinement_passes':self.heat_refinement_passes}

class SmallRefinedForecastHeatPolicy(RefinedForecastHeatPolicy):
    name='refined_heat_guard25_nov13'
    GUARD_LIMIT_K=.25

class FrontloadedStartupPolicy(ObserverGridPumpPolicy):
    name='startup_frontload_nov13'
    STARTUP_EXPONENT=.5
    USE_SMOOTHSTEP=False
    ENABLE_STARTUP_SHAPE=True
    HEATING_ONLY=True

    def reset(self):
        super().reset()
        self.startup_shape_steps=0
        self.startup_shape_zone_steps=0
        self.startup_shape_target_added_k=0.

    def _band(self,obs,temperature):
        low,high,mode=super()._band(obs,temperature)
        soon=bool(obs[self.comfort_soon_index]>.5) if self.comfort_soon_index is not None else mode
        if not self.ENABLE_STARTUP_SHAPE or mode or not soon:
            return low,high,mode
        horizon=float(self.parameters['precondition_hours'])
        remaining=(self.start_hour-self._hour(obs))%24.
        if not np.isfinite(remaining) or horizon<=0. or not 1e-6<remaining<=horizon+1e-6:
            return low,high,mode
        progress=float(np.clip(1.-remaining/horizon,0.,1.))
        shaped=progress**self.STARTUP_EXPONENT
        if self.USE_SMOOTHSTEP:
            shaped=3.*progress**2-2.*progress**3
        margin=float(self.parameters['comfort_margin'])
        target=self.eco_band[0]+shaped*(self.comfort_band[0]-self.eco_band[0])+margin
        original=self.eco_band[0]+progress*(self.comfort_band[0]-self.eco_band[0])+margin
        shift=target-original
        # Preserve the inherited per-zone fixed-margin qualification and any
        # gradual recovery transform. Only the ramp's progress is reshaped.
        recovery=max(1.,float(self.parameters['recovery_steps']))
        absolute=np.where(low>temperature,temperature+recovery*(low-temperature),low)
        desired=absolute+shift
        changed=np.isfinite(temperature)&np.isfinite(self.model_error)&(self.model_error<.08)
        if self.HEATING_ONLY:
            changed&=(temperature<self.comfort_band[0])&(self.slow_temperature<self.comfort_band[0])
        requested=np.minimum(desired,temperature+np.maximum((desired-temperature)/recovery,0.))
        if not changed.any():
            return low,high,mode
        result=low.copy()
        result[changed]=np.minimum(high[changed]-.05,requested[changed])
        self.startup_shape_steps+=1
        self.startup_shape_zone_steps+=int(changed.sum())
        self.startup_shape_target_added_k+=float(np.sum(result[changed]-low[changed]))
        return result,high,mode

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),'startup_shape_steps':self.startup_shape_steps,
                'startup_shape_zone_steps':self.startup_shape_zone_steps,
                'startup_shape_target_added_k':self.startup_shape_target_added_k}

class SmoothStartupPolicy(FrontloadedStartupPolicy):
    name='startup_smoothstep_nov13'
    USE_SMOOTHSTEP=True

class SmoothRefinedRecoveryPolicy(SmallRefinedForecastHeatPolicy, SmoothStartupPolicy):
    name = "smooth_refined_recovery25_nov13"

class StorageDispatchPolicy(SmoothRefinedRecoveryPolicy):
    name = "storage_dispatch3_nov14"
    DISPATCH_HYSTERESIS_K = 3.0
    DISPATCH_CAPACITY_RESERVE_K = 1.5
    DISPATCH_START_AFTER_HOURS = 2.0
    DISPATCH_MIN_HISTORY = 24
    DISPATCH_RELEASE_COMMAND_K = 310.0

    def reset(self):
        super().reset()
        self.dispatch_required_k = 310.0
        self.dispatch_reheat_w = 0.0
        self.dispatch_charging = True
        self.dispatch_observation = None
        self.dispatch_mode = False
        self.dispatch_hour = 0.0
        self.dispatch_release_steps = 0
        self.dispatch_charge_steps = 0
        self.dispatch_capacity_restarts = 0
        self.dispatch_hold_steps = 0
        self.dispatch_water_min_k = 450.0
        self.dispatch_water_max_k = 150.0
        self.dispatch_required_sum_k = 0.0
        self.dispatch_last_command_k = 310.0

    def get_action(self, obs):
        flat = np.asarray(obs, dtype=float).reshape(-1)
        water, valid = self._tank_observation(flat)
        self.dispatch_observation = float(water) if valid else None
        self.dispatch_mode = (bool(flat[self.comfort_now_index] > .5)
                              if self.comfort_now_index is not None else True)
        self.dispatch_hour = self._hour(flat)
        self.dispatch_required_k = 310.0
        self.dispatch_reheat_w = 0.0
        if valid:
            self.dispatch_water_min_k = min(self.dispatch_water_min_k, water)
            self.dispatch_water_max_k = max(self.dispatch_water_max_k, water)
        return super().get_action(flat)

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high,
                                    max_flow, outside, water)
        if choice["run"]:
            heat = np.asarray(choice["reheat"], dtype=float)
            active = heat > 10.0
            self.dispatch_reheat_w += float(heat.sum())
            if active.any():
                # Use the heat the selected, physically capped coil can
                # actually deliver, rather than an infeasible recovery request.
                max_water_conductance = self.WATER_VALVE_CAPACITY * math.sqrt(20.0)
                need = np.asarray(choice["supply"]) + heat / max_water_conductance
                self.dispatch_required_k = max(self.dispatch_required_k,
                                              float(np.max(need[active])))
        return choice

    def _water_target(self):
        observed = self.dispatch_observation
        elapsed = (self.dispatch_hour - self.start_hour) % 24.0
        eligible = (observed is not None and self.dispatch_mode
                    and self.step_count >= self.DISPATCH_MIN_HISTORY
                    and elapsed >= self.DISPATCH_START_AFTER_HOURS
                    and self.dispatch_reheat_w > 10.0)
        if not eligible:
            self.dispatch_charging = True
            self.dispatch_hold_steps += 1
            target = super()._water_target()
        else:
            lower = min(350.0, max(310.0, self.dispatch_required_k
                                  + self.DISPATCH_CAPACITY_RESERVE_K))
            upper = min(350.0, lower + self.DISPATCH_HYSTERESIS_K)
            self.dispatch_required_sum_k += self.dispatch_required_k
            if observed < lower:
                if not self.dispatch_charging:
                    self.dispatch_capacity_restarts += 1
                self.dispatch_charging = True
            elif observed >= upper:
                self.dispatch_charging = False
            if self.dispatch_charging or lower >= 350.0:
                target = 350.0
                self.dispatch_charge_steps += 1
            else:
                target = self.DISPATCH_RELEASE_COMMAND_K
                self.dispatch_release_steps += 1
            self.held_water_target = float(target)
            self.water_reserve_ever_qualified = True
            self.maximum_water_target = max(self.maximum_water_target, float(target))
        self.dispatch_last_command_k = float(target)
        return float(target)

    def experiment_diagnostics(self):
        eligible_steps = self.dispatch_release_steps + self.dispatch_charge_steps
        return {**super().experiment_diagnostics(),
                "dispatch_hysteresis_k": self.DISPATCH_HYSTERESIS_K,
                "dispatch_capacity_reserve_k": self.DISPATCH_CAPACITY_RESERVE_K,
                "dispatch_release_steps": self.dispatch_release_steps,
                "dispatch_charge_steps": self.dispatch_charge_steps,
                "dispatch_capacity_restarts": self.dispatch_capacity_restarts,
                "dispatch_hold_steps": self.dispatch_hold_steps,
                "dispatch_observed_min_k": self.dispatch_water_min_k,
                "dispatch_observed_max_k": self.dispatch_water_max_k,
                "dispatch_mean_required_k": self.dispatch_required_sum_k / max(1, eligible_steps)}

class HotStorageReservePolicy(StorageDispatchPolicy):
    name = "hot_storage345_nov14"
    HOT_STORAGE_LOW_K = 345.0
    HOT_STORAGE_HIGH_K = 350.0

    def reset(self):
        super().reset()
        self.hot_storage_charging = True
        self.hot_storage_release_steps = 0
        self.hot_storage_charge_steps = 0
        self.hot_storage_required_capacity_sum_k = 0.0
        self.hot_storage_temperature_sum_k = 0.0

    def _water_target(self):
        observed = self.dispatch_observation
        if observed is None or self.dispatch_reheat_w <= 10.0:
            return super()._water_target()
        if observed < self.HOT_STORAGE_LOW_K:
            self.hot_storage_charging = True
        elif observed >= self.HOT_STORAGE_HIGH_K:
            self.hot_storage_charging = False
        if self.hot_storage_charging:
            target = self.HOT_STORAGE_HIGH_K
            self.hot_storage_charge_steps += 1
        else:
            target = self.DISPATCH_RELEASE_COMMAND_K
            self.hot_storage_release_steps += 1
        self.hot_storage_temperature_sum_k += observed
        self.hot_storage_required_capacity_sum_k += self.dispatch_required_k
        self.held_water_target = float(target)
        self.water_reserve_ever_qualified = True
        self.maximum_water_target = max(self.maximum_water_target, float(target))
        self.dispatch_last_command_k = float(target)
        return float(target)

    def experiment_diagnostics(self):
        count = self.hot_storage_release_steps + self.hot_storage_charge_steps
        return {**super().experiment_diagnostics(),
                "hot_storage_low_k": self.HOT_STORAGE_LOW_K,
                "hot_storage_high_k": self.HOT_STORAGE_HIGH_K,
                "hot_storage_release_steps": self.hot_storage_release_steps,
                "hot_storage_charge_steps": self.hot_storage_charge_steps,
                "hot_storage_mean_water_k": self.hot_storage_temperature_sum_k / max(1, count),
                "hot_storage_mean_required_capacity_k": self.hot_storage_required_capacity_sum_k / max(1, count)}

class TightHotStorageReservePolicy(HotStorageReservePolicy):
    name = "hot_storage348_nov14"
    HOT_STORAGE_LOW_K = 348.0

class SaturatedHotLoopPolicy(TightHotStorageReservePolicy):
    name = "hot_loop_full_nov14"
    LOOP_EXTRA_FLOW_FRACTION = 1.0
    LOOP_GAS_COST_RATIO = .5
    LOOP_WATER_CAPACITY_J_M3K = 4180.0 * 1000.0
    LOOP_PUMP_EFFICIENCY = .98
    LOOP_HEAT_RELATIVE_TOLERANCE = 4e-6
    LOOP_HEAT_ABSOLUTE_TOLERANCE_W = .01

    def reset(self):
        super().reset()
        self.loop_adjusted_steps = 0
        self.loop_saturated_zone_steps = 0
        self.loop_quantization_fallback_steps = 0
        self.loop_pump_extra_wsteps = 0.0
        self.loop_estimated_gas_saved_wsteps = 0.0
        self.loop_maximum_heat_difference_w = 0.0

    def get_action(self, obs):
        action = super().get_action(obs)
        water = self.dispatch_observation
        if (water is None or not self.water_indices
                or len(self.pressure_indices) <= self.num_ahus
                or not action["discrete_action"][-1]
                or not self.history or self.LOOP_EXTRA_FLOW_FRACTION <= 0.0):
            return action
        pressure_limits = self._normalization_limits("differential_pressure_setpoint", 0., 20.)
        valve_limits = self._normalization_limits("reheat_valve_percentage_command", 0., 1.)
        water_limits = self._normalization_limits("supply_water_temperature_setpoint", 310., 350.)
        command = float(self._decode_action(action["continuous_action"][self.water_indices[0]], water_limits))
        gap = float(water - command)
        if gap <= 1.0:
            return action
        index = self.pressure_indices[-1]
        pressure = float(self._decode_action(action["continuous_action"][index], pressure_limits))
        valves = self._decode_action(action["continuous_action"][self.valve_indices], valve_limits)
        kv = self.VALVE_KV_M3_PER_HOUR / 3600.0
        flow_before = kv * math.sqrt(max(pressure, 0.0)) * valves
        last = self.history[-1]
        heat = last["reheat"]
        supply = last["supply"]
        conductance = last["conductance"]
        coil_cap = conductance * np.maximum(self.MAX_DISCHARGE_K - supply, 0.0)
        tolerance = self.LOOP_HEAT_ABSOLUTE_TOLERANCE_W + self.LOOP_HEAT_RELATIVE_TOLERANCE * heat
        saturated = ((heat > 10.0) & (coil_cap > 0.0)
                     & (np.abs(heat - coil_cap) <= tolerance))
        count = int(saturated.sum())
        if count == 0:
            return action
        total_heat = float(heat.sum())
        total_before = float(flow_before.sum())
        zero_flow_gas = total_heat / (self.LOOP_WATER_CAPACITY_J_M3K * gap)
        extra_requested = self.LOOP_EXTRA_FLOW_FRACTION * max(0.0, zero_flow_gas - total_before)
        if extra_requested <= 1e-10:
            return action
        maximum_pressure = min(20.0, pressure_limits[1])
        maximum_valve = min(1.0, valve_limits[1])
        unsaturated_flow = float(flow_before[~saturated].sum())
        target_pressure = ((total_before + extra_requested - unsaturated_flow)
                           / (count * kv * maximum_valve)) ** 2
        candidate_pressure = min(maximum_pressure, max(pressure, target_pressure))
        encoded_pressure = self._encode_action_upward(
            "differential_pressure_setpoint", candidate_pressure, pressure_limits, 0., 20.)
        actual_pressure = float(self._decode_action(encoded_pressure, pressure_limits))
        maximum_flow = kv * math.sqrt(actual_pressure) * maximum_valve
        available = np.where(saturated, np.maximum(maximum_flow - flow_before, 0.0), 0.0)
        if float(available.sum()) <= 1e-10:
            return action
        fraction = min(1.0, extra_requested / float(available.sum()))
        wanted_flow = flow_before + fraction * available
        wanted_valves = wanted_flow / (kv * math.sqrt(actual_pressure))
        encoded_valves = self._encode_action_upward(
            "reheat_valve_percentage_command", wanted_valves, valve_limits, 0., 1.)
        actual_valves = self._decode_action(encoded_valves, valve_limits)
        flow_after = kv * math.sqrt(actual_pressure) * actual_valves
        heat_after = np.minimum(self.LOOP_WATER_CAPACITY_J_M3K * flow_after
                                * np.maximum(water - supply, 0.0), coil_cap)
        differences = np.abs(heat_after - heat)
        if np.any(differences > tolerance) or not np.isfinite(heat_after).all():
            self.loop_quantization_fallback_steps += 1
            return action
        total_after = float(flow_after.sum())
        gas_before = max(0.0, total_heat - self.LOOP_WATER_CAPACITY_J_M3K * total_before * gap)
        gas_after = max(0.0, float(heat_after.sum())
                        - self.LOOP_WATER_CAPACITY_J_M3K * total_after * gap)
        pump_extra = ((actual_pressure * total_after - pressure * total_before)
                      * 100000.0 / self.LOOP_PUMP_EFFICIENCY)
        saving = self.LOOP_GAS_COST_RATIO * (gas_before - gas_after) - pump_extra
        if not math.isfinite(saving) or saving <= 1e-6:
            return action
        final = {"continuous_action": action["continuous_action"].copy(),
                 "discrete_action": action["discrete_action"].copy()}
        final["continuous_action"][index] = encoded_pressure
        final["continuous_action"][self.valve_indices] = encoded_valves
        # One final history entry, with the actual normalized pump/valve heat;
        # no extra observer update or simulator decision is made here.
        last["reheat"] = heat_after
        self.last_action = final
        self.loop_adjusted_steps += 1
        self.loop_saturated_zone_steps += count
        self.loop_pump_extra_wsteps += pump_extra
        self.loop_estimated_gas_saved_wsteps += gas_before - gas_after
        self.loop_maximum_heat_difference_w = max(self.loop_maximum_heat_difference_w,
                                                 float(differences.max()))
        return final

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(),
                "loop_extra_flow_fraction": self.LOOP_EXTRA_FLOW_FRACTION,
                "loop_adjusted_steps": self.loop_adjusted_steps,
                "loop_saturated_zone_steps": self.loop_saturated_zone_steps,
                "loop_quantization_fallback_steps": self.loop_quantization_fallback_steps,
                "loop_estimated_gas_saved_wsteps": self.loop_estimated_gas_saved_wsteps,
                "loop_pump_extra_wsteps": self.loop_pump_extra_wsteps,
                "loop_maximum_heat_difference_w": self.loop_maximum_heat_difference_w}

# ---- cell 8 ----
import math, re
import numpy as np

def _natural(text):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]


class HeatBalanceDispatchPolicy:
    name = "heat_balance_dispatch"

    # --- plant constants published in the simulator source ---
    AIR_WK = 1.2 * 1006.0            # W/K per m3/s of air
    COIL_WK = 4180.0 * 1000.0 * 0.108 / 3600.0   # W/K of water per unit valve at 1 bar
    DISCHARGE_LIMIT = 308.15         # K, hottest air a VAV box may discharge
    DESIGN_PRESSURE = 2000.0         # Pa at which a full damper gives rated flow
    PRESSURE_FLOOR = 200.0
    DAMPER_FLOOR = 0.10
    RECIRCULATION_CAP = 0.70
    FAN_EFFICIENCY = 0.90
    COOLING_COP = 3.5
    STEP_SECONDS = 300.0
    PERSON_W = 70.0

    # --- tuning ---
    ELECTRIC_WEIGHT = 1.9            # one W of electricity costs about 1.9 W of gas in reward
    COMFORT_W_PER_K = 30000.0        # reward value of one zone-kelvin outside the band
    ZONE_J_PER_M2K = 3620.0          # room air heat capacity per m2 of floor (3 m ceiling)
    MASS_W_PER_M2K = 8.0             # coupling of room air to slab, furnishings and partitions
    MASS_RATE = 0.022                # share of the air-to-mass gap the mass closes per step
    GAIN_STEP_W_PER_M2 = 8.0         # schedule-driven internal gain step at mode changes
    BASE_MARGIN = 0.06
    MARGIN_SIGMA = 2.5
    MAX_MARGIN = 0.50
    DISTURBANCE_RATE = 0.50
    GAIN_RATE = 0.04
    SETBACK_COLD = 12.0
    SETBACK_WARM = 10.0
    HOT_WATER_ACTIVE = 332.0
    HOT_WATER_IDLE = 310.0
    HOT_WATER_BOOST = 350.0
    EMPTY_CONFIRM_HOURS = 1.0
    LEAD_BASE_HOURS = 0.20
    LEAD_HOURS_PER_K = 0.11
    LEAD_MIN_HOURS = 0.5
    LEAD_MAX_HOURS = 3.0

    PRESSURES = np.array([200.0, 260.0, 340.0, 450.0, 600.0, 800.0, 1100.0, 1500.0, 2000.0])
    SETPOINTS = np.array([285.0, 286.5, 288.0, 290.0, 292.0, 294.0, 296.0, 298.0, 301.0, 305.0])
    RECIRCULATIONS = np.array([0.70, 0.50, 0.25, 0.0])

    # --- occupancy sensing ---
    OCC_ENABLED = True
    OCC_ONE = (0.62, 1.50)
    OCC_TWO_TOLERANCE = 0.42
    OCC_GRAY = 0.45
    OCC_MAX_SPREAD = 0.30
    OCC_MIN_SAMPLES = 8
    OCC_SIGNATURE_RANGE = (0.3, 3.0)
    OCC_RELEASE_COLD = 3.0
    OCC_RELEASE_WARM = 10.0

    # ------------------------------------------------------------------ setup
    def __init__(self, building_meta_data, action_spec=None):
        meta = building_meta_data
        self.meta = meta
        self.n_continuous = int(meta["n_continuous_action"])
        self.n_discrete = int(meta["n_discrete_action"])
        names = [str(name) for name in meta["observation_field_names"]]
        self.n_obs = len(names)
        self.col = {name: i for i, name in enumerate(names)}
        self.obs_norm = meta.get("observation_normalization_metadata", {}) or {}
        self.act_norm = meta.get("action_normalization_metadata", {}) or {}

        zone_actions = meta["zone_action_indices"]
        self.zones = sorted(zone_actions, key=_natural)
        self.nz = len(self.zones)
        index_of = {zone: i for i, zone in enumerate(self.zones)}
        self.damper_slot = np.array([zone_actions[z]["supply_air_damper_percentage_command"] for z in self.zones])
        self.valve_slot = np.array([zone_actions[z]["reheat_valve_percentage_command"] for z in self.zones])
        self.temp_col = np.array([self.col[f"{z}_zone_air_temperature_sensor"] for z in self.zones])
        self.flow_col = np.array([self.col.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in self.zones])

        assignments = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
        self.ahus = sorted(assignments, key=_natural)
        self.na = len(self.ahus)
        self.members = []
        self.zone_ahu = np.zeros(self.nz, dtype=int)
        self.outside_col = []
        for a, ahu in enumerate(self.ahus):
            group = np.array([index_of[str(room).replace("room_", "VAV_")] for room in assignments[ahu]
                              if str(room).replace("room_", "VAV_") in index_of], dtype=int)
            self.members.append(group)
            self.zone_ahu[group] = a
            self.outside_col.append(self._find(f"ahs_{ahu}_outside_air_temperature_sensor",
                                               "outside_air_temperature_sensor"))
        self.sat_slot = list(meta["temp_indices"])
        self.pressure_slot = list(meta["pressure_indices"])
        self.recirc_slot = list(meta["recirculation_indices"])
        self.water_slot = list(meta["water_indices"])
        self.water_col = self._find("hws_supply_water_temperature_sensor", "supply_water_temperature_sensor")
        self.now_col = self.col.get("comfort_mode_now")
        self.count_col = self.col.get("num_occupants")
        self.comfort = tuple(float(v) for v in meta["comfort_temp_window"])
        self.day_start = float(meta.get("morning_start_hour", 6))
        self.day_end = float(meta.get("evening_start_hour", 19))
        self.area = self._floor_areas(meta.get("zone_map"))

        # operating-point grid, flattened to one axis
        p, s, r = np.meshgrid(self.PRESSURES, self.SETPOINTS, self.RECIRCULATIONS, indexing="ij")
        self.grid_p, self.grid_s, self.grid_r = p.ravel(), s.ravel(), r.ravel()
        self.reset()

    def _find(self, exact, suffix):
        if exact in self.col:
            return self.col[exact]
        for name, i in self.col.items():
            if name.endswith(suffix):
                return i
        return None

    def _floor_areas(self, zone_map):
        """Floor area in m2 per zone: rooms are the connected interior regions of
        the public zone map, numbered in row-major order of their first cell."""
        fallback = np.full(self.nz, 120.0)
        if zone_map is None:
            return fallback
        try:
            grid = np.asarray(zone_map)
            if grid.ndim != 2 or grid.size > 6_000_000:
                return fallback
            interior = grid == 0
            label = np.zeros(grid.shape, dtype=np.int32)
            sizes = []
            rows, cols = grid.shape
            for start in np.flatnonzero(interior.ravel()):
                r0, c0 = divmod(int(start), cols)
                if label[r0, c0]:
                    continue
                tag = len(sizes) + 1
                label[r0, c0] = tag
                stack = [(r0, c0)]
                count = 0
                while stack:
                    r, c = stack.pop()
                    count += 1
                    for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                        if 0 <= rr < rows and 0 <= cc < cols and interior[rr, cc] and not label[rr, cc]:
                            label[rr, cc] = tag
                            stack.append((rr, cc))
                sizes.append(count)
            if len(sizes) != self.nz:
                return fallback
            out = fallback.copy()
            for i, zone in enumerate(self.zones):
                found = re.search(r"(\d+)$", zone)
                number = int(found.group(1)) - 1 if found else i
                if 0 <= number < len(sizes):
                    out[i] = max(4.0, 0.04 * sizes[number])
            return out
        except Exception:
            return fallback

    def reset(self):
        n = self.nz
        self.k = 0
        self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)   # K per W per step
        self.gain = self.gain0.copy()
        self.load = np.zeros(n)                       # W of unmodelled heat into each zone
        self.coupling = self.MASS_W_PER_M2K * self.area    # W/K between room air and its thermal mass
        self.mass = None                              # slow thermal-mass temperature
        self.mode_step = self.GAIN_STEP_W_PER_M2 * self.area
        self.noise = np.full(n, 0.03)
        self.seen = None                              # last temperature reading
        self.applied = []                             # recent (G, Ts, q, mode) per step
        self.last_flow = np.full(n, 0.1)
        self.heat_clock = 10 ** 6
        self.boost_until = -1
        self.lead_scale = 1.0
        self.morning_checked = True
        self.hours_in_day = 0.0
        self.innovation = None
        self.sensitivity = None
        # occupancy sensing
        self.count_1 = None
        self.count_2 = None
        self.departures = np.zeros(n, dtype=int)
        self.released = np.zeros(n, dtype=bool)
        self.peak = 0.0
        self.leaving = False
        self.day_off = False
        self.sense_dead = False
        self.samples = []
        self.stats = {"departures_seen": 0, "departures_credited": 0, "released_zone_steps": 0,
                      "ahu_on_steps": 0, "ahu_off_steps": 0, "shortfall_k": 0.0}

    # ------------------------------------------------------------- decoding
    def _kelvin(self, value, key, default):
        value = float(value)
        if 150.0 < value < 450.0:
            return value
        info = self.obs_norm.get(key, {})
        mean = float(info.get("sample_mean", default))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 1.0)))))
        value = value * std + mean
        return value if np.isfinite(value) and 150.0 < value < 450.0 else default

    def _zone_temperatures(self, obs):
        info = self.obs_norm.get("zone_air_temperature_sensor", {})
        mean = float(info.get("sample_mean", 295.0))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 25.0)))))
        raw = obs[self.temp_col]
        value = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
        backup = self.seen if self.seen is not None else np.full(self.nz, 295.0)
        return np.where(np.isfinite(value) & (value > 150.0) & (value < 450.0), value, backup)

    def _clock(self, obs):
        hour = (self.day_start + self.k / 12.0) % 24.0
        day = None
        if "hod_sin_000" in self.col and "hod_cos_000" in self.col:
            hour = (math.atan2(obs[self.col["hod_sin_000"]], obs[self.col["hod_cos_000"]]) % (2 * math.pi)) * 12 / math.pi
        if "dow_sin_000" in self.col and "dow_cos_000" in self.col:
            day = int(round((math.atan2(obs[self.col["dow_sin_000"]], obs[self.col["dow_cos_000"]])
                             % (2 * math.pi)) * 7 / (2 * math.pi))) % 7
        return hour, day

    def _hours_to_start(self, hour, day):
        """Hours until the next scheduled comfort period (Monday is day 0)."""
        if day is None:
            return (self.day_start - hour) % 24.0
        if day <= 4 and hour < self.day_start:
            return self.day_start - hour
        tomorrow = (day + 1) % 7
        if tomorrow <= 4:
            return 24.0 - hour + self.day_start
        return 99.0

    def _encode(self, key, value, low, high):
        info = self.act_norm.get(key, {})
        lo = float(info.get("min_native_value", low))
        hi = float(info.get("max_native_value", high))
        nlo = float(info.get("min_normalized_value", -1.0))
        nhi = float(info.get("max_normalized_value", 1.0))
        value = np.clip(value, lo, hi)
        return nlo + (value - lo) * (nhi - nlo) / max(hi - lo, 1e-9)

    # ------------------------------------------------------------- observer
    def _step_model(self, temperature, record, load):
        conductance, supply, coil = record[0], record[1], record[2]
        return (temperature + self.gain * (coil + conductance * supply + self.coupling * record[4] + load)) / (
            1.0 + self.gain * (conductance + self.coupling))

    def _mode_load(self, mode):
        return self.load + (self.mode_step if mode else 0.0)

    def _observe(self, reading):
        """Fold one new (one step old) reading into the zone heat balances."""
        self.innovation = None
        self.sensitivity = None
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + self.MASS_RATE * (reading - self.mass)
        if self.seen is not None and len(self.applied) >= 2:
            record = self.applied[-2]                 # the action that produced this reading
            total = self._mode_load(record[3])
            predicted = self._step_model(self.seen, record, total)
            error = np.clip(reading - predicted, -3.0, 3.0)
            stiffness = (1.0 + self.gain * (record[0] + self.coupling)) / self.gain
            self.innovation = error
            self.sensitivity = 1.0 / stiffness
            self.noise = 0.95 * self.noise + 0.05 * np.minimum(np.abs(error), 1.0)
            changed = len(self.applied) >= 3 and self.applied[-3][3] != record[3]
            if changed:
                # The schedule switched internal gains: learn the step itself.
                sign = 1.0 if record[3] else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * error * stiffness, 0.0, 40.0 * self.area)
            else:
                self.load = self.load + self.DISTURBANCE_RATE * error * stiffness
            drive = record[2] + record[0] * (record[1] - predicted) + self.coupling * (record[4] - predicted) + total
            self.gain = np.clip(self.gain + self.GAIN_RATE * error * (1.0 + self.gain * (record[0] + self.coupling)) * drive
                                / (drive * drive + 400.0 ** 2), 0.35 * self.gain0, 3.0 * self.gain0)
        self.seen = reading.copy()

    # ----------------------------------------------------- occupancy sensing
    def _capacity(self):
        return max(1, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))

    def _sense(self, obs):
        if self.sense_dead or self.count_col is None:
            return
        count = float(obs[self.count_col])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self.sense_dead = True
            self.released[:] = False
            return
        count = float(round(count))
        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        if previous is None:
            return
        if count == 0.0 and previous == 0.0:
            self.departures[:] = 0
            self.released[:] = False
            self.leaving = False
            self.day_off = False
            return
        self.peak = max(self.peak, count)
        if older is None or previous == older:
            return
        change = previous - older
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
        if change < 0.0:
            self.leaving = True
            self.stats["departures_seen"] += int(round(-change))
        if self.innovation is None or self.sensitivity is None:
            return
        moved = int(round(abs(change)))
        raw = math.copysign(1.0, change) * self.innovation / (self.PERSON_W * self.sensitivity)
        surprise = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                surprise[group] = raw[group] - np.median(raw[group])
        if moved == 1 and self.nz >= 3:
            order = np.argsort(surprise)
            best, second = float(surprise[order[-1]]), float(surprise[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(surprise)))
            low, high = self.OCC_SIGNATURE_RANGE
            if low < best < high and best > 8.0 * spread and best > 3.0 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]
        if change > 0.0 or self.day_off or len(self.samples) < self.OCC_MIN_SAMPLES:
            return
        people = surprise / float(np.median(self.samples))
        if 1.4826 * float(np.median(np.abs(people))) > self.OCC_MAX_SPREAD:
            return
        credit = np.zeros(self.nz, dtype=int)
        for zone in range(self.nz):
            value = float(people[zone])
            if value >= self.OCC_ONE[0]:
                if value <= self.OCC_ONE[1]:
                    credit[zone] = 1
                elif abs(value - round(value)) <= self.OCC_TWO_TOLERANCE:
                    credit[zone] = int(round(value))
                else:
                    return
            elif value > self.OCC_GRAY:
                return
        capacity = self._capacity()
        if int(credit.sum()) != moved or np.any(self.departures + credit > capacity):
            return
        self.departures += credit
        self.stats["departures_credited"] += moved
        self.released |= self.departures >= capacity

    # -------------------------------------------------------------- targets
    def _targets(self, obs, estimate, hour, day):
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
        if now:
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                # Self-tuning start: late zones lengthen tomorrow's lead, early ones shorten it.
                late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else 0.96), 0.5, 4.0))
                self.morning_checked = True
            empty = np.isfinite(count) and count == 0.0 and elapsed >= self.EMPTY_CONFIRM_HOURS
            if empty:
                return idle_low, idle_high, now, False
            low, high = comfort_low.copy(), comfort_high.copy()
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                gone = self.released
                low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                self.stats["released_zone_steps"] += int(gone.sum())
            return low, high, now, True
        wait = self._hours_to_start(hour, day)
        gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
        lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(gap, 0.0)) * self.lead_scale,
                             self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
        if wait <= lead:
            self.morning_checked = False
            steps_left = max(1.0, wait * 12.0 - 3.0)
            low = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low)
            high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high)
            return np.minimum(low, comfort_low), np.maximum(high, comfort_high), now, True
        return idle_low, idle_high, now, False

    # ------------------------------------------------------------- dispatch
    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        """Cheapest operating point for one air handler. Returns a dict of commands."""
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass                       # everything that is not the air handler or coil
        need_low = (low - temp) / gain + tie * low - pull     # W needed to reach the lower limit
        need_high = (high - temp) / gain + tie * high - pull  # W allowed before crossing the upper limit
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        cost_off = self.COMFORT_W_PER_K * float(miss_off.sum())
        off = {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
               "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
               "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": float(miss_off.sum())}
        if cost_off <= 0.0 or not engaged:
            return off
        weights = self.last_flow[group]
        back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
        p, s, r = self.grid_p, self.grid_s, self.grid_r
        mixed = r * back + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]                       # (C, 1)
        full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]   # (C, Z)
        least = self.DAMPER_FLOOR * full
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]
        # heating branch: least air that lets the coil cover the need at the discharge limit
        heat = least * (supply - lo) < nl
        span = np.maximum(hot - lo, 0.5)
        # The pump tops out at 20 bar, so a coil cannot give more than this however much
        # air passes it; air beyond the point where that heat reaches the discharge
        # limit only dilutes it with cold supply air.
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)       # (C, 1)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
        warm_air = supply > lo + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        coil = np.clip(nl + g_heat * (lo - supply), 0.0,
                       np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap))
        # cooling branch: just enough air at this supply temperature
        cool = least * (supply - hi) > nh
        g_cool = np.where(supply < hi - 0.3, np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
                          np.where(supply < temp[None, :], full, least))
        conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)
        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :]))
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        cost = (self.ELECTRIC_WEIGHT * (fan + chiller) + coil.sum(axis=1)
                + self.COMFORT_W_PER_K * miss.sum(axis=1))
        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off
        return {"run": 1, "pressure": float(p[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
                "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
                "conductance": conductance[best], "supply": np.full(group.size, float(supply[best, 0])),
                "coil": coil[best], "miss": float(miss[best].sum())}

    # --------------------------------------------------------------- action
    def get_action(self, obs):
        """Never let one bad step end the episode: on any error repeat the last action."""
        try:
            action = self._decide(obs)
            self.last_action = action
            return action
        except Exception:
            self.stats["guarded_steps"] = self.stats.get("guarded_steps", 0) + 1
            self.k += 1
            if getattr(self, "last_action", None) is not None:
                return self.last_action
            continuous = np.zeros(self.n_continuous, dtype=np.float32)
            continuous[self.valve_slot] = -1.0
            return {"continuous_action": continuous, "discrete_action": np.ones(self.n_discrete, dtype=np.int32)}

    def _decide(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        reading = self._zone_temperatures(obs)
        self._observe(reading)
        try:
            self._sense(obs)
        except Exception:
            self.sense_dead = True
            self.released[:] = False
        hour, day = self._clock(obs)
        now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else True
        # Bridge the reading delay: replay the action that is still in flight.
        estimate = reading
        if self.applied:
            estimate = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
            estimate = np.clip(estimate, reading - 6.0, reading + 6.0)
        mass_now = self.mass + self.MASS_RATE * (estimate - self.mass)
        low, high, now, engaged = self._targets(obs, estimate, hour, day)
        load = self._mode_load(now_flag)
        self.debug = (estimate.copy(), low.copy(), high.copy(), reading.copy())
        outside = np.array([self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
                            for c in self.outside_col])
        water = self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0
        max_flow = np.full(self.nz, 2.0)
        known = self.flow_col >= 0
        if np.any(known):
            listed = obs[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz)
        supply = np.full(self.nz, 290.0)
        coil = np.zeros(self.nz)
        for a, group in enumerate(self.members):
            if not group.size:
                continue
            plan = self._dispatch(group, estimate[group], low[group], high[group], load[group], mass_now[group],
                                  float(outside[a]), water, max_flow[group], engaged)
            discrete[a] = plan["run"]
            self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] += 1
            self.stats["shortfall_k"] += plan["miss"]
            name = self.ahus[a]
            continuous[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
            continuous[self.pressure_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0)
            continuous[self.recirc_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0)
            continuous[self.damper_slot[group]] = self._encode("supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
            conductance[group] = plan["conductance"]
            supply[group] = plan["supply"]
            coil[group] = plan["coil"]
        # Hot water: one pump pressure for the hungriest coil, each valve its own share.
        lift = np.maximum(water - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        pressure = float(np.clip(np.max(want) ** 2 * 1.03, 0.0, 20.0)) if np.any(coil > 1.0) else 0.0
        if pressure > 0.0:
            valve = np.clip(want / math.sqrt(pressure), 0.0, 1.0)
            discrete[-1] = 1
            self.heat_clock = 0
        else:
            valve = np.zeros(self.nz)
            self.heat_clock += 1
        delivered = np.minimum(self.COIL_WK * math.sqrt(pressure) * valve * np.maximum(water - supply, 0.0),
                               conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0))
        continuous[self.valve_slot] = self._encode("reheat_valve_percentage_command", valve, 0.0, 1.0)
        if self.water_slot:
            if pressure > 9.0:
                self.boost_until = self.k + 36        # coils near their limit: run the loop hotter
            target = self.HOT_WATER_IDLE
            if self.heat_clock < 24:
                target = self.HOT_WATER_BOOST if self.k < self.boost_until else self.HOT_WATER_ACTIVE
            continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", target, 310.0, 350.0)
        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = self._encode("differential_pressure_setpoint", pressure, 0.0, 20.0)
        self.applied.append((conductance, supply, delivered, now_flag, mass_now))
        if len(self.applied) > 4:
            del self.applied[0]
        moving = conductance / self.AIR_WK
        if np.any(moving > 0.0):
            self.last_flow = np.where(moving > 0.0, moving, 1e-3)
        self.k += 1
        return {"continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
                "discrete_action": discrete.astype(np.int32)}

    def experiment_diagnostics(self):
        return {**{"occupancy_" + key: value for key, value in self.stats.items()},
                "occupancy_signature": float(np.median(self.samples)) if self.samples else 0.0,
                "occupancy_capacity": self._capacity(), "occupancy_day_disabled": 0.0,
                "occupancy_lead_scale": self.lead_scale}

H1_SOURCE_SHA256 = "9b1be3925b55fe1ae1e1f9684a09528d2266ec8c569fa23686accdcc4e9fe35b"   # da fonte extraída da V14 (h1_policy.py)
print("H1 carregado; SHA256 da fonte original:", H1_SOURCE_SHA256[:16])

# ---- cell 10 ----
# Peso de 1 W elétrico em W de gás no reward, por hora (dia útil e fim de semana), preço de gás médio do ano.
_PE = [16] * 6 + [18] * 6 + [20] * 7 + [16] * 5
_CE = [88.2, 87.8, 87.9, 87.8, 88.0, 88.2, 89.7, 94.0, 98.9, 100.8, 101.4, 101.8, 102.6, 103.4, 104.1, 104.7,
       102.1, 97.0, 93.6, 92.5, 91.7, 90.7, 89.8, 89.0]

def _ratio(pe, ce, gas_price=7.72 / 293.07):
    E, G = 320e3, 820e3
    de = pe / 100 / 1000 * E + gas_price / 1000 * G
    dc = ce / 1e6 * E + 0.18125 / 1000 * G
    return (pe / 100 / 1000 / de + ce / 1e6 / dc) / (gas_price / 1000 / de + 0.18125 / 1000 / dc)

WEIGHT_WORKDAY = [_ratio(_PE[h], _CE[h]) for h in range(24)]
WEIGHT_WEEKEND = [_ratio(16, _CE[h]) for h in range(24)]

H1 = HeatBalanceDispatchPolicy


class _Clocked(H1):
    # Guarda hora, dia e horas até a partida a cada passo.
    def _targets(self, obs, estimate, hour, day):
        self._hour, self._day = hour, day
        self._wait = self._hours_to_start(hour, day)
        return super()._targets(obs, estimate, hour, day)

    def _mark_cooling(self, plan, temp, engaged):
        if engaged and plan["run"] and float(np.max(temp)) > self.comfort[1] - 1.0:
            self._last_cool = self.k

    def _cooled_recently(self, steps=288 * 4):
        return self.k - getattr(self, "_last_cool", -10 ** 9) <= steps


class H7eHourlyWeight(_Clocked):
    def _targets(self, obs, estimate, hour, day):
        table = WEIGHT_WEEKEND if (day is not None and day >= 5) else WEIGHT_WORKDAY
        self.ELECTRIC_WEIGHT = table[int(hour) % 24]
        return super()._targets(obs, estimate, hour, day)


class H7aNightFlush(_Clocked):
    # Ar externo à noite, sem chiller (recirculação 0, setpoint 305 K), na noite antes de dia útil,
    # se o ar de fora está FLUSH_DELTA K abaixo das zonas quentes e houve resfriamento nos últimos 4 dias.
    FLUSH_DELTA = 2.0
    FLUSH_FLOOR = 1.0
    FLUSH_PRESSURE = 200.0
    FLUSH_WINDOW = 10.0

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        self._mark_cooling(plan, temp, engaged)
        if engaged or plan["run"] or not self._cooled_recently():
            return plan
        if not (0.0 < getattr(self, "_wait", 99.0) <= self.FLUSH_WINDOW):
            return plan
        warm = temp > self.comfort[0] + self.FLUSH_FLOOR
        if not warm.any() or outside > float(np.mean(temp[warm])) - self.FLUSH_DELTA:
            return plan
        p = self.FLUSH_PRESSURE
        damper = np.where(warm, 1.0, self.DAMPER_FLOOR)
        conductance = self.AIR_WK * max_flow * math.sqrt(p / self.DESIGN_PRESSURE) * damper
        self.stats["acted_steps"] = self.stats.get("acted_steps", 0) + 1
        return {"run": 1, "pressure": p, "setpoint": 305.0, "recirc": 0.0, "damper": damper,
                "conductance": conductance, "supply": np.full(group.size, outside),
                "coil": np.zeros(group.size), "miss": 0.0}


class H7bNightFlushFloor2(H7aNightFlush):
    FLUSH_FLOOR = 2.0


class H7cPreCool(_Clocked):
    PRECOOL_HOURS = 3.0
    PRECOOL_DEPTH = 1.0

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        self._mark_cooling(plan, temp, engaged)
        return plan

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if not now and self._cooled_recently() and 0.0 < self._wait <= self.PRECOOL_HOURS:
            high = np.minimum(high, self.comfort[1] - self.PRECOOL_DEPTH)
            low = np.minimum(low, high - 1.0)
            engaged = True
            self.stats["acted_steps"] = self.stats.get("acted_steps", 0) + 1
        return low, high, now, engaged


class H7dMarginLow(H1):
    MARGIN_SIGMA = 1.5


class H7fLeadShort(H1):
    LEAD_HOURS_PER_K = 0.08


class H7gGatedFlush(_Clocked):
    # Ventilação noturna do H7b (piso + 2 K) com três travas: resfriamento nas últimas 24 h, máxima
    # externa das últimas 24 h >= HOT_K e nenhum reaquecimento com o prédio ocupado nas últimas 24 h.
    FLUSH_DELTA = 2.0
    FLUSH_FLOOR = 2.0
    FLUSH_PRESSURE = 200.0
    FLUSH_WINDOW = 10.0
    HOT_K = 300.15
    MEMORY_STEPS = 288          # janela da máxima externa e da trava de reaquecimento
    COOL_MEMORY_STEPS = 288     # janela da trava de resfriamento

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        hist = self.__dict__.setdefault("_tout_hist", {})
        hist[self.k] = max(hist.get(self.k, -1e9), outside)
        if len(hist) > 2 * self.MEMORY_STEPS:
            for k in [k for k in hist if k < self.k - self.MEMORY_STEPS]:
                del hist[k]
        plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        if engaged and plan["run"]:
            if float(np.sum(plan["coil"])) > 1.0:
                self._last_heat = self.k
            if float(np.max(temp)) > self.comfort[1] - 1.0:
                self._last_cool = self.k
        if engaged or plan["run"]:
            return plan
        if self.k - getattr(self, "_last_cool", -10 ** 9) > self.COOL_MEMORY_STEPS:
            return plan
        if self.k - getattr(self, "_last_heat", -10 ** 9) <= self.MEMORY_STEPS:
            return plan
        if max(v for k, v in hist.items() if k >= self.k - self.MEMORY_STEPS) < self.HOT_K:
            return plan
        if not (0.0 < getattr(self, "_wait", 99.0) <= self.FLUSH_WINDOW):
            return plan
        warm = temp > self.comfort[0] + self.FLUSH_FLOOR
        if not warm.any() or outside > float(np.mean(temp[warm])) - self.FLUSH_DELTA:
            return plan
        p = self.FLUSH_PRESSURE
        damper = np.where(warm, 1.0, self.DAMPER_FLOOR)
        conductance = self.AIR_WK * max_flow * math.sqrt(p / self.DESIGN_PRESSURE) * damper
        self.stats["acted_steps"] = self.stats.get("acted_steps", 0) + 1
        return {"run": 1, "pressure": p, "setpoint": 305.0, "recirc": 0.0, "damper": damper,
                "conductance": conductance, "supply": np.full(group.size, outside),
                "coil": np.zeros(group.size), "miss": 0.0}


class H7hFlushHeatGate(H7gGatedFlush):
    # sem a trava de dia quente (> 27 °C): só resfriamento nas últimas 24 h e nenhum reaquecimento ocupado
    HOT_K = -1.0


class H7iFlushHeatGateLongMemory(H7hFlushHeatGate):
    # como o H7h, mas aceita resfriamento nos últimos 4 dias (como o H7b da V15)
    COOL_MEMORY_STEPS = 288 * 4


class H8aH4eMargin(H1):
    # H4e (V14) + H7d (V15)
    EMPTY_CONFIRM_HOURS = 0.5
    MARGIN_SIGMA = 1.5


class H9aH4eMargin0(H1):
    # H4e (V14) + margem zero (exploratória de 07/12)
    EMPTY_CONFIRM_HOURS = 0.5
    MARGIN_SIGMA = 0.0


class H9bH4eMargin0Flush(H7iFlushHeatGateLongMemory):
    EMPTY_CONFIRM_HOURS = 0.5
    MARGIN_SIGMA = 0.0


class H9cH4eMargin0FlushEndSkip(H9bH4eMargin0Flush):
    # não pré-aquece para uma partida que cai depois do fim do episódio (8 640 passos)
    TOTAL_STEPS = 8640

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if not now and (self.k % self.TOTAL_STEPS) + self._wait * 12.0 >= self.TOTAL_STEPS:
            engaged = False
            self.stats["acted_steps"] = self.stats.get("acted_steps", 0) + 1
        return low, high, now, engaged


class H8bH4eMarginGatedFlush(H7hFlushHeatGate):
    EMPTY_CONFIRM_HOURS = 0.5
    MARGIN_SIGMA = 1.5


CANDIDATES = {
    "H1_heat_balance_dispatch": H1,
    "H7a_night_flush": H7aNightFlush,
    "H7b_night_flush_floor2": H7bNightFlushFloor2,
    "H7c_precool": H7cPreCool,
    "H7d_margin_low": H7dMarginLow,
    "H7e_hourly_weight": H7eHourlyWeight,
    "H7f_lead_short": H7fLeadShort,
    "H7g_gated_flush": H7gGatedFlush,
    "H7h_flush_heat_gate": H7hFlushHeatGate,
    "H7i_flush_heat_gate_4d": H7iFlushHeatGateLongMemory,
    "H8a_h4e_margin": H8aH4eMargin,
    "H8b_h4e_margin_gated_flush": H8bH4eMarginGatedFlush,
    "H9a_h4e_margin0": H9aH4eMargin0,
    "H9b_h4e_margin0_flush": H9bH4eMargin0Flush,
    "H9c_h4e_margin0_flush_endskip": H9cH4eMargin0FlushEndSkip,
}


class H10aLeadCap6(H9bH4eMargin0Flush):
    # H9b com teto de antecedência de 6 h em vez de 3 h. O H1 já ajusta a antecedência sozinho
    # (lead_scale cresce 30 % quando a manhã começa atrasada), mas o teto de 3 h corta esse ajuste
    # nos prédios que mais precisam. Na V18, o teto foi o efeito mais forte no frio (t = -2,8).
    LEAD_MAX_HOURS = 6.0


class H10cClimateMargin(H9bH4eMargin0Flush):
    # H9b com margem de conforto só quando o clima não é de aquecimento: se a média móvel de 24 h
    # do ar externo passa de WARM_K, usa BASE_MARGIN 0,12 e MARGIN_SIGMA 1,0; senão, a margem do H9b.
    # Na V18, a margem ajudou fora do frio (t de -2,8 a -3,5) e não fez diferença no frio.
    WARM_K = 288.15
    WARM_BASE_MARGIN = 0.12
    WARM_MARGIN_SIGMA = 1.0
    EMA_STEPS = 288.0

    def _targets(self, obs, estimate, hour, day):
        col = next((c for c in self.outside_col if c is not None), None)
        if col is not None:
            t = self._kelvin(obs[col], "outside_air_temperature_sensor", float("nan"))
            if math.isfinite(t):
                ema = self.__dict__.get("_tout_ema")
                self._tout_ema = t if ema is None else ema + (t - ema) / self.EMA_STEPS
        warm = self.__dict__.get("_tout_ema", -1.0) > self.WARM_K
        cls = type(self)
        self.BASE_MARGIN = self.WARM_BASE_MARGIN if warm else cls.BASE_MARGIN
        self.MARGIN_SIGMA = self.WARM_MARGIN_SIGMA if warm else cls.MARGIN_SIGMA
        if warm:
            self.stats["acted_steps"] = self.stats.get("acted_steps", 0) + 1
        return super()._targets(obs, estimate, hour, day)


class H10acLeadCap6ClimateMargin(H10cClimateMargin):
    LEAD_MAX_HOURS = 6.0


class H10dFrostFloor(H9bH4eMargin0Flush):
    # Contingência, não é para submeter: com o prédio parado, aquece qualquer zona que caia abaixo de
    # FROST_K e solta quando todas passam de FROST_K + 1. Mede quanto custaria um piso de congelamento
    # se os organizadores o exigirem.
    FROST_K = 277.15

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if engaged:
            self._frost = False
            return low, high, now, engaged
        cold = float(np.min(estimate)) < self.FROST_K
        if cold or (self.__dict__.get("_frost", False) and float(np.min(estimate)) < self.FROST_K + 1.0):
            self._frost = True
            self.stats["acted_steps"] = self.stats.get("acted_steps", 0) + 1
            return np.full(self.nz, self.FROST_K + 1.0), high, now, True
        self._frost = False
        return low, high, now, engaged


CANDIDATES.update({"H10a_lead_cap6": H10aLeadCap6, "H10c_climate_margin": H10cClimateMargin,
                   "H10ac_lead_cap6_climate_margin": H10acLeadCap6ClimateMargin, "H10d_frost_floor277": H10dFrostFloor})


class H10oOracleRelease(H9bH4eMargin0Flush):
    # Diagnóstico, não é submetível: usa a ocupação verdadeira de cada zona (com o mesmo atraso de um
    # passo dos sensores), injetada pelo harness em self._true_occ. Com o prédio em horário de conforto,
    # solta para a faixa de espera a zona que já recebeu gente no dia e agora está vazia (todos saíram),
    # como o H1 faz com as zonas que o detector libera. Zonas que ainda não receberam ninguém não são
    # soltas: alguém pode chegar. Mede o teto do que um detector de saídas melhor renderia sobre o H9b.
    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        occ = self.__dict__.get("_true_occ")
        last = self.__dict__.get("_oracle_hour")
        if last is None or hour < last:
            self._oracle_seen = np.zeros(self.nz, dtype=bool)    # novo dia
        self._oracle_hour = hour
        if occ is None:
            return low, high, now, engaged
        here = np.asarray(occ) > 0.5
        self._oracle_seen |= here
        if not now or not engaged:
            return low, high, now, engaged
        gone = self._oracle_seen & ~here
        if gone.any():
            low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
            high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
            self.stats["acted_steps"] = self.stats.get("acted_steps", 0) + int(gone.sum())
        return low, high, now, engaged

CANDIDATES["H10o_oracle_release"] = H10oOracleRelease


class H10lLeadShape(H9bH4eMargin0Flush):
    # forma da antecedência: parte mais tarde para distâncias pequenas e deixa ir mais longe nas grandes
    LEAD_BASE_HOURS = 0.0
    LEAD_HOURS_PER_K = 0.08
    LEAD_MAX_HOURS = 6.0


class H10eEmptyConfirm025(H9bH4eMargin0Flush):
    # prédio vazio confirmado em 0,25 h com o horário de conforto ativo (H9b: 0,5 h)
    EMPTY_CONFIRM_HOURS = 0.25


CANDIDATES.update({"H10l_lead_shape": H10lLeadShape, "H10e_empty_confirm025": H10eEmptyConfirm025})


class H12OccupancyTracker(H9bH4eMargin0Flush):
    # H9b com rastreador probabilístico de ocupação por zona no lugar do detector de saídas do H1.
    # Cada zona guarda a distribuição do número de pessoas presentes (0..C). Em cada mudança da contagem do
    # prédio, a assinatura de 70 W de cada zona dá a verossimilhança (t de Student) de ela ser a origem; a
    # atribuição é suave e ponderada por quantas pessoas a zona pode perder (saída) ou receber (chegada). O
    # ruído de cada zona é acompanhado (média móvel de |assinatura|), para que zonas com transientes de
    # controle não roubem eventos. Na primeira saída do dia, a distribuição das chegadas é misturada com a
    # binomial de presença; a zona é solta quando P(vazia) passa de TRACK_THETA, só depois da primeira saída.
    # Ajustado offline nos traços da V21 (20 cenas, 6 prédios): captura ~40 % contra ~22 % do H1.
    TRACK_THETA = 0.9
    TRACK_SIGMA = 0.75
    TRACK_NU = 10.0
    TRACK_MIN_SIGMA = 0.1
    TRACK_PRIOR_W = 2.0
    TRACK_ARR_SCALE = 2.5
    TRACK_ALPHA = 0.9
    TRACK_P_PRESENT = 0.906
    TRACK_ZONE_NOISE = 1.25
    TRACK_NOISE_RATE = 0.05
    TRACK_RATIO = 1000.0             # custo de desconforto / economia por zona-passo (limiar dependente da contagem)
    COUNT_SCALES = (1.0, 125.0)       # leitura robusta: contagem crua ou normalizada por 125

    def _track_reset(self):
        # capacidade por zona recalculada a cada dia pela maior contagem vista (2 antes de haver dados)
        maxc = self.__dict__.get("_track_maxc", 0.0)
        C = max(1, int(math.ceil(maxc / self.nz - 1e-9))) if maxc > 0 else 2
        self._track_C = C
        self._track_p = np.zeros((self.nz, C + 1)); self._track_p[:, 0] = 1.0
        self._track_dmass = np.zeros(self.nz)

    def _track_loglik(self, x, sig):
        nu = self.TRACK_NU
        return -0.5 * (nu + 1) * np.log1p((x / sig) ** 2 / nu)

    def _sense(self, obs):
        if self.sense_dead or self.count_col is None:
            return
        raw_count = float(obs[self.count_col])
        count = None
        for scale in self.COUNT_SCALES:
            v = raw_count * scale
            if np.isfinite(v) and v > -0.5 and abs(v - round(v)) <= 1e-6:
                count = float(round(v)); break
        if count is None:
            self.sense_dead = True
            self.released[:] = False
            return
        if "_track_p" not in self.__dict__:
            self._track_maxc = 0.0
            self._track_zn = np.full(self.nz, 0.1)
            self._track_reset()
        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        if previous is None:
            return
        if count == 0.0 and previous == 0.0:
            if self.leaving or self.released.any() or self._track_p[:, 1:].sum() > 0:
                self._track_reset()
            self.departures[:] = 0
            self.released[:] = False
            self.leaving = False
            self.day_off = False
            return
        self.peak = max(self.peak, count)
        if older is None or previous == older:
            return
        change = previous - older
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
        if self.innovation is None or self.sensitivity is None:
            if change < 0.0:
                self.leaving = True
            return
        # capacidade por zona a partir da maior contagem vista no episódio
        self._track_maxc = max(self._track_maxc, previous)
        C_new = max(1, int(math.ceil(self._track_maxc / self.nz - 1e-9)))
        if C_new > self._track_C:
            q = np.zeros((self.nz, C_new + 1)); q[:, :self._track_C + 1] = self._track_p
            self._track_p, self._track_C = q, C_new
        C = self._track_C; p = self._track_p; n = np.arange(C + 1)
        s = 1.0 if change > 0 else -1.0
        sens = np.where(np.abs(self.sensitivity) > 1e-12, self.sensitivity, np.nan)
        raw = np.nan_to_num(s * self.innovation / (self.PERSON_W * sens), nan=0.0)
        x = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                x[group] = raw[group] - np.median(raw[group])
        sig = max(self.TRACK_MIN_SIGMA, 1.4826 * float(np.median(np.abs(x)))) * self.TRACK_SIGMA
        if s > 0:
            sig *= self.TRACK_ARR_SCALE
        sig = np.maximum(sig, self.TRACK_ZONE_NOISE * self._track_zn * self.TRACK_SIGMA)
        self._track_zn = (1 - self.TRACK_NOISE_RATE) * self._track_zn + self.TRACK_NOISE_RATE * np.minimum(np.abs(x), 3.0)
        if s < 0 and not self.leaving and self.TRACK_ALPHA < 1.0:
            pp = self.TRACK_P_PRESENT
            binom = np.array([math.comb(C, int(j)) * pp ** j * (1 - pp) ** (C - j) for j in n])
            p = self.TRACK_ALPHA * p + (1 - self.TRACK_ALPHA) * binom[None, :]
        if s < 0:
            self.leaving = True
            self.stats["departures_seen"] += int(round(-change))
        if not (s > 0 and self.leaving):
            for _ in range(int(round(abs(change)))):
                w = (p * n).sum(1) if s < 0 else (p * (C - n)).sum(1)
                if w.sum() <= 1e-9:
                    break
                ll = self._track_loglik(x - 1.0, sig) - self._track_loglik(x, sig)
                logq = self.TRACK_PRIOR_W * np.log(np.maximum(w, 1e-12)) + ll
                q = np.exp(logq - logq.max()); q /= q.sum()
                moved = p * (n if s < 0 else (C - n))
                moved = moved / np.maximum(moved.sum(1, keepdims=True), 1e-12)
                shifted = np.zeros_like(p)
                if s < 0:
                    shifted[:, :-1] = moved[:, 1:]
                else:
                    shifted[:, 1:] = moved[:, :-1]
                p = (1 - q)[:, None] * p + q[:, None] * shifted
                x = x - q
                if s < 0:
                    self._track_dmass = self._track_dmass + q
            if s < 0:
                self.stats["departures_credited"] += int(round(-change))
        self._track_p = p
        if self.leaving and not self.day_off:
            # limiar sobe quando há pouca gente: o reward divide o desconforto pela ocupação total,
            # então uma pessoa numa zona solta por engano pesa mais no fim da tarde
            th = max(self.TRACK_THETA, self.TRACK_RATIO / (self.TRACK_RATIO + max(count, 1.0)))
            self.released |= (p[:, 0] >= th) & (self._track_dmass >= 0.5)


class H12aTrackerShape(H12OccupancyTracker):
    # rastreador (ponto conservador) + forma da antecedência do H10l
    LEAD_BASE_HOURS = 0.0
    LEAD_HOURS_PER_K = 0.08
    LEAD_MAX_HOURS = 6.0


class H12bTrackerShapeMid(H12aTrackerShape):
    # ponto intermediário: ruído por zona 1,0 (offline: captura ~42 %, erro ~0,5 %)
    TRACK_ZONE_NOISE = 1.0


class H12cTrackerShapeBold(H12aTrackerShape):
    # ponto agressivo: ruído por zona 1,0 e sigma 0,5 (offline: captura ~49 %, erro ~0,9 %)
    TRACK_ZONE_NOISE = 1.0
    TRACK_SIGMA = 0.5


class H12gTrackerGated(H12cTrackerShapeBold):
    # ponto agressivo só quando o clima não é de aquecimento forte: média móvel de 24 h do ar externo acima de
    # GATE_K (decidido uma vez por dia, na virada). No frio, os transientes de aquecimento aumentam as atribuições
    # erradas e cada erro custa caro (o desconforto é dividido pela ocupação); ali fica o detector do H1.
    GATE_K = 283.15
    EMA_STEPS = 288.0

    def _targets(self, obs, estimate, hour, day):
        col = next((c for c in self.outside_col if c is not None), None)
        if col is not None:
            t = self._kelvin(obs[col], "outside_air_temperature_sensor", float("nan"))
            if math.isfinite(t):
                ema = self.__dict__.get("_tout_ema")
                self._tout_ema = t if ema is None else ema + (t - ema) / self.EMA_STEPS
        return super()._targets(obs, estimate, hour, day)

    def _sense(self, obs):
        if self.count_col is not None and not self.sense_dead and self.count_1 == 0.0:
            # virada do dia (prédio vazio): decide qual detector usar hoje
            self._use_tracker = self.__dict__.get("_tout_ema", 300.0) > self.GATE_K
        if self.__dict__.get("_use_tracker", True):
            self.stats["tracker_steps"] = self.stats.get("tracker_steps", 0) + 1
            return super()._sense(obs)
        return H9bH4eMargin0Flush._sense(self, obs)


CANDIDATES.update({"H12a_tracker_shape": H12aTrackerShape, "H12b_tracker_shape_mid": H12bTrackerShapeMid,
                   "H12c_tracker_shape_bold": H12cTrackerShapeBold, "H12g_tracker_gated": H12gTrackerGated})


def _eos_wrap(self, res, hour):
    low, high, now, engaged = res
    if now and ((self.day_end - hour) % 24.0) <= self.END_SKIP_STEPS / 12.0 + 1e-3:
        self.stats["eos_steps"] = self.stats.get("eos_steps", 0) + 1
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
        return idle_low, idle_high, now, False
    return low, high, now, engaged


class H13aGatedEndOfShift(H12gTrackerGated):
    # H12g + fim de expediente: o comando das 18:55 não condiciona ninguém (desconforto usa a ocupação do
    # passo seguinte e todos saem às 19:00). Artigos SB26 #165 (§5.2, -0,16 %, 12/12) e #130 (Tabela 2, +0,10 %).
    END_SKIP_STEPS = 1

    def _targets(self, obs, estimate, hour, day):
        return _eos_wrap(self, super()._targets(obs, estimate, hour, day), hour)


class H13bGatedCensus(H12gTrackerGated):
    CENSUS_THETA = 0.99   # #130 usa 0,995 fixo; aqui o piso é 0,99 e sobe com a contagem como no H12
    # H12g com vacância condicionada à contagem restante (artigo #130, eq. 6): v_z = P(n_z = 0 | soma n = N).
    # As marginais fatoradas perdem a dependência criada pela contagem; condicionar de novo evita que várias
    # zonas sejam declaradas vazias quando a contagem ainda precisa de alguém nelas.
    def _census_vacancy(self, N):
        p = self._track_p; Z, K = p.shape
        L = Z * (K - 1) + 1
        pre = np.zeros((Z + 1, L)); pre[0, 0] = 1.0
        for z in range(Z):
            pre[z + 1] = np.convolve(pre[z], p[z])[:L]; pre[z + 1] /= max(pre[z + 1].sum(), 1e-300)
        suf = np.zeros((Z + 1, L)); suf[Z, 0] = 1.0
        for z in range(Z - 1, -1, -1):
            suf[z] = np.convolve(suf[z + 1], p[z])[:L]; suf[z] /= max(suf[z].sum(), 1e-300)
        N = int(round(N)); v = np.zeros(Z)
        for z in range(Z):
            G = np.convolve(pre[z], suf[z + 1])[:L]
            num = np.array([p[z, i] * (G[N - i] if 0 <= N - i < L else 0.0) for i in range(K)])
            s = num.sum()
            v[z] = num[0] / s if s > 0 else p[z, 0]
        return v

    def _sense(self, obs):
        before = self.released.copy()
        out = super()._sense(obs)
        if self.__dict__.get("_use_tracker", True) and self.leaving and not self.day_off and self.count_1 is not None \
                and "_track_p" in self.__dict__ and (self.released & ~before).any():
            new = self.released & ~before
            try:
                v = self._census_vacancy(self.count_1)
            except Exception:
                return out
            th = max(self.CENSUS_THETA, self.TRACK_RATIO / (self.TRACK_RATIO + max(self.count_1, 1.0)))
            veto = new & (v < th)
            self.released[veto] = False
            self.stats["census_veto"] = self.stats.get("census_veto", 0) + int(veto.sum())
        return out


class H13cGatedMidCold(H12gTrackerGated):
    # H12g, mas nos dias frios usa o rastreador no ponto intermediário (H12b) em vez do detector do H1.
    # Na V22.1, H12b ganhou nas Fairbanks (-0,58 %) onde H12g empatou (0,0 %).
    def _sense(self, obs):
        if self.count_col is not None and not self.sense_dead and self.count_1 == 0.0:
            self._use_tracker = self.__dict__.get("_tout_ema", 300.0) > self.GATE_K
        warm = self.__dict__.get("_use_tracker", True)
        self.TRACK_SIGMA = 0.5 if warm else 0.75
        self.stats["tracker_steps"] = self.stats.get("tracker_steps", 0) + 1
        return H12cTrackerShapeBold._sense(self, obs)


class H13dGatedEosCensus(H13bGatedCensus):
    END_SKIP_STEPS = 1

    def _targets(self, obs, estimate, hour, day):
        return _eos_wrap(self, super()._targets(obs, estimate, hour, day), hour)


class H13eEndOfShift(H9bH4eMargin0Flush):
    # isola o fim de expediente sobre o H9b
    END_SKIP_STEPS = 1

    def _targets(self, obs, estimate, hour, day):
        return _eos_wrap(self, super()._targets(obs, estimate, hour, day), hour)


class H13e2EndOfShift2(H13eEndOfShift):
    END_SKIP_STEPS = 2


CANDIDATES.update({"H13a_gated_eos": H13aGatedEndOfShift, "H13b_gated_census": H13bGatedCensus,
                   "H13c_gated_mid_cold": H13cGatedMidCold, "H13d_gated_eos_census": H13dGatedEosCensus,
                   "H13e_h9b_eos": H13eEndOfShift})


class H14CensusByCapacity(H13dGatedEosCensus):
    # H13d com o censo só onde a zona comporta 2 pessoas (C >= 2). Na V23, o censo zerou a maior parte das
    # solturas erradas nos prédios de 2 ocupantes, mas mudou o caminho e criou erros em building_train_4/phoenix_8,
    # de 1 ocupante, onde o rastreador já quase não erra. Hipótese registrada na análise exploratória de 09/12,
    # antes de a V23 terminar.
    def _sense(self, obs):
        if self.__dict__.get("_track_C", 2) >= 2:
            return H13bGatedCensus._sense(self, obs)
        return H12gTrackerGated._sense(self, obs)


class H14fCensusCapacityForecast(H14CensusByCapacity):
    # H14 + previsão da temperatura externa pelo ciclo diário (média dos dias anteriores na mesma hora + desvio atual),
    # sem termo de tendência. Só mexe na antecedência da manhã: se a previsão até a partida for mais fria que agora, a
    # antecedência cresce; se for mais quente, encolhe. Efeito limitado (fator 0,85 a 1,2), e o ajuste automático da
    # antecedência continua valendo. Nos CSVs do kit, erro de 2,8 K em 6 h contra 4,9 K da persistência.
    FC_KAPPA = 0.04          # fração da antecedência por kelvin de diferença entre agora e a média prevista
    FC_MIN = 0.85
    FC_MAX = 1.20
    FC_DAYS = 4              # hoje + 3 dias anteriores

    def _fc_update(self, obs, hour):
        col = next((c for c in self.outside_col if c is not None), None)
        if col is None:
            return None
        t = self._kelvin(obs[col], "outside_air_temperature_sensor", float("nan"))
        if not math.isfinite(t):
            return None
        slot = int(round(hour * 12.0)) % 288
        buf = self.__dict__.get("_fc_buf")
        if buf is None:
            buf = np.full((self.FC_DAYS, 288), np.nan)
        last = self.__dict__.get("_fc_slot")
        if last is not None and slot < last - 144:          # virou o dia
            buf = np.roll(buf, 1, axis=0); buf[0] = np.nan
        buf[0, slot] = t
        self._fc_buf, self._fc_slot = buf, slot
        return t, slot

    def _fc_factor(self, t_now, slot, wait):
        past = self._fc_buf[1:]
        if not (0.0 < wait <= 12.0) or not np.isfinite(past).any():
            return 1.0
        with np.errstate(all="ignore"):
            base_now = np.nanmean(past[:, slot])
            steps = [int(slot + 12 * h) % 288 for h in np.arange(1.0, wait + 1e-9, 1.0)] or [int(slot + 12 * wait) % 288]
            clim = np.array([np.nanmean(past[:, s]) for s in steps])
        if not np.isfinite(base_now) or not np.isfinite(clim).all():
            return 1.0
        fc_mean = float(np.mean(clim + (t_now - base_now)))
        return float(np.clip(1.0 + self.FC_KAPPA * (t_now - fc_mean), self.FC_MIN, self.FC_MAX))

    def _targets(self, obs, estimate, hour, day):
        got = self._fc_update(obs, hour)
        f = 1.0
        if got is not None:
            f = self._fc_factor(got[0], got[1], self._hours_to_start(hour, day))
        if f == 1.0:
            return super()._targets(obs, estimate, hour, day)
        self.stats["fc_steps"] = self.stats.get("fc_steps", 0) + 1
        s0 = self.lead_scale
        self.lead_scale = s0 * f
        try:
            return super()._targets(obs, estimate, hour, day)
        finally:
            self.lead_scale = self.lead_scale / f           # preserva o ajuste automático feito lá dentro


CANDIDATES.update({"H14_census_by_capacity": H14CensusByCapacity, "H14f_census_capacity_forecast": H14fCensusCapacityForecast})

# --- V25: constantes do notebook público alifeofavibecoder (LB 0,00946), comuns aos dois regimes dele ---
_VIBE_MODEL = dict(DISTURBANCE_RATE=0.8470960704817884, MASS_W_PER_M2K=12.469445627915878, MASS_RATE=0.025952373733113678,
                   ZONE_J_PER_M2K=3892.270160151098, GAIN_RATE=0.043431718316063114, GAIN_STEP_W_PER_M2=6.289992966766509)
_VIBE_WATER = dict(HOT_WATER_ACTIVE=319.85197276668424, HOT_WATER_IDLE=313.5136189691242)
_VIBE_OTHER = dict(SETBACK_COLD=13.196069061652349, SETBACK_WARM=12.41439924287902, ELECTRIC_WEIGHT=2.2324403158352517)
_pick = lambda d, ks: {k: d[k] for k in ks}
H18vibe = type("H18vibe", (H14fCensusCapacityForecast,), {**_VIBE_MODEL, **_VIBE_WATER, **_VIBE_OTHER})
H18vModel = type("H18vModel", (H14fCensusCapacityForecast,), dict(_VIBE_MODEL))
H18vModelWater = type("H18vModelWater", (H14fCensusCapacityForecast,), {**_VIBE_MODEL, **_VIBE_WATER})
H18vDist = type("H18vDist", (H14fCensusCapacityForecast,), _pick(_VIBE_MODEL, ["DISTURBANCE_RATE"]))
H18vMass = type("H18vMass", (H14fCensusCapacityForecast,), _pick(_VIBE_MODEL, ["MASS_W_PER_M2K", "MASS_RATE"]))
H18vZone = type("H18vZone", (H14fCensusCapacityForecast,), _pick(_VIBE_MODEL, ["ZONE_J_PER_M2K", "GAIN_RATE", "GAIN_STEP_W_PER_M2"]))
CANDIDATES.update({c.__name__: c for c in (H18vibe, H18vModel, H18vModelWater, H18vDist, H18vMass, H18vZone)})
assert BASELINE in CANDIDATES
# Onde cada candidato pode agir: "all", "flush" ou "hot" (definidos pela varredura de clima abaixo).
SCOPE = {"H7a_night_flush": "flush", "H7b_night_flush_floor2": "flush", "H7c_precool": "hot",
         "H7d_margin_low": "all", "H7e_hourly_weight": "all", "H7f_lead_short": "all",
         "H7g_gated_flush": "flush", "H7h_flush_heat_gate": "flush", "H7i_flush_heat_gate_4d": "flush", "H8a_h4e_margin": "all", "H8b_h4e_margin_gated_flush": "all",
         "H9a_h4e_margin0": "all", "H9b_h4e_margin0_flush": "all", "H9c_h4e_margin0_flush_endskip": "all",
         "H10a_lead_cap6": "all", "H10c_climate_margin": "all", "H10ac_lead_cap6_climate_margin": "all", "H10d_frost_floor277": "all", "H10o_oracle_release": "all", "H10l_lead_shape": "all", "H10e_empty_confirm025": "all",
         "H12a_tracker_shape": "all", "H12b_tracker_shape_mid": "all", "H12c_tracker_shape_bold": "all", "H12g_tracker_gated": "all",
         "H13a_gated_eos": "all", "H13b_gated_census": "all", "H13c_gated_mid_cold": "all", "H13d_gated_eos_census": "all", "H13e_h9b_eos": "all",
         "H14_census_by_capacity": "all", "H14f_census_capacity_forecast": "all",
         **{c: "all" for c in ("H18vibe", "H18vModel", "H18vModelWater", "H18vDist", "H18vMass", "H18vZone")}}
assert H1.EMPTY_CONFIRM_HOURS == 1.0 and H1.MARGIN_SIGMA == 2.5 and H1.LEAD_MAX_HOURS == 3.0, "constantes do H1 mudaram: rever os candidatos"

# --- V26: rastreador ajustado por capacidade da zona (testes offline de 11/12 nos traços da V24) ---
# Réplica offline do detector do H14 sobre os 36 traços (97,5 a 99,9 % de concordância com o `released` gravado).
# Em malha aberta, com a mesma taxa de soltura errada do H14 (0,14 % das zona-passos soltas na tarde):
#   * cauda mais pesada (nu 3 ou 4) perde captura; o H14f já usa t de Student com nu = 10;
#   * prédios de 2 ocupantes: nu = 100 com limiar 0,99999 (razão 1e7) sobe a captura (b5 12,4 -> 19,7 %; b2 7,6 -> 12,2 %);
#   * prédios de 1 ocupante: o rastreador nos dias frios, com limiar 0,995 (razão 1e5), no lugar do detector do H1
#     (b4 60,0 -> 65,7 %; b7 52,6 -> 55,6 %).
# Total (36 cenas): captura 26,3 % -> 31,6 % com 0,14 % de soltura errada. Malha aberta e dentro da amostra: só o
# simulador diz se vira ganho na métrica. A capacidade vem do pico de contagem dos dias anteriores (no 1º dia, H14f puro).
class H19TrackerByCapacity(H14fCensusCapacityForecast):
    MULTI = None          # (nu, theta, razão, theta do censo) para zonas de 2+ ocupantes
    SINGLE_COLD = None    # (theta, razão) do rastreador nos dias frios, zonas de 1 ocupante

    def _sense(self, obs):
        day_turn = self.count_col is not None and not self.sense_dead and self.count_1 == 0.0
        if day_turn and self.peak > 0:
            self._cap_known = max(1, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))
        cap = self.__dict__.get("_cap_known")
        if cap is not None and cap >= 2 and self.MULTI is not None:
            self.TRACK_NU, self.TRACK_THETA, self.TRACK_RATIO, self.CENSUS_THETA = self.MULTI
            self.stats["h19_multi_steps"] = self.stats.get("h19_multi_steps", 0) + 1
            return super()._sense(obs)
        if cap == 1 and self.SINGLE_COLD is not None:
            if day_turn:
                self._use_tracker = self.__dict__.get("_tout_ema", 300.0) > self.GATE_K
            cold = not self.__dict__.get("_use_tracker", True)
            th, ra = self.SINGLE_COLD if cold else (H12OccupancyTracker.TRACK_THETA, H12OccupancyTracker.TRACK_RATIO)
            self.TRACK_THETA, self.TRACK_RATIO = th, ra
            if cold:
                self.stats["h19_cold_tracker_steps"] = self.stats.get("h19_cold_tracker_steps", 0) + 1
            self.stats["tracker_steps"] = self.stats.get("tracker_steps", 0) + 1
            return H12OccupancyTracker._sense(self, obs)
        return super()._sense(obs)


class H19aMultiLightTail(H19TrackerByCapacity):
    # só prédios de 2+ ocupantes: cauda mais leve e limiar mais rígido
    MULTI = (100.0, 0.99999, 1e7, 0.99999)


class H19bSingleColdTracker(H19TrackerByCapacity):
    # só prédios de 1 ocupante: rastreador também nos dias frios, com limiar próprio
    SINGLE_COLD = (0.995, 1e5)


class H19cCombined(H19TrackerByCapacity):
    MULTI = (100.0, 0.99999, 1e7, 0.99999)
    SINGLE_COLD = (0.995, 1e5)


class H19dMultiNu30(H19TrackerByCapacity):
    # ponto mais conservador da mesma curva (nu 30, limiar 0,995): menos captura, menos risco
    MULTI = (30.0, 0.995, 1e5, 0.995)


_H19 = {"H19a_multi_light_tail": H19aMultiLightTail, "H19b_single_cold_tracker": H19bSingleColdTracker,
        "H19c_combined": H19cCombined, "H19d_multi_nu30": H19dMultiNu30}
CANDIDATES.update(_H19)
SCOPE.update({c: "all" for c in _H19})


# --- V27: troca de calor entre zonas vizinhas no observador, sobre o H18vModelWater (testes de 11/12 no simulador) ---
# O simulador conduz calor pelas paredes internas, e o modelo de 1 nó do H1 não tem esse termo. Depois de uma soltura, a
# zona vizinha esfria pela parede e o observador lê isso como saída de pessoas (falsas saídas nas vizinhas).
# A matriz A (metros de parede interna compartilhada entre cada par de zonas) sai do zone_map público, com a mesma
# numeração do _floor_areas. O termo kw * sum_j A_ij (T_j - T_i) entra na previsão do passo e no ganho adaptativo.
# Simulador local (14 dias, semente 101, delta de reward contra o H14f, positivo = melhor):
#   H18vModelWater sozinho:      b1F +0,09 · b5F -0,18 · b2F +0,01 · b8F +0,58 · b2 denver -0,50 · b5 phoenix +0,86
#   H18vModelWater + kw 3:       b1F +0,24 · b5F +0,29  · b2F +0,07 · b8F +0,64 · b2 denver -0,19 · b5 phoenix +0,96
#   (kw 3 ganha do H18vModelWater sozinho nas 6 cenas; sobre o H14f, kw 6 perdia 1,6 a 1,8 % nas cenas a -27 °C,
#    porque o rastreador rígido do frio soltava mais zonas com a mesma taxa de erro. Sobre o H18vModelWater a perda some.)
class _NeighborsMixin:
    NB_KW = 3.0          # W/(K·m de parede interna)

    def _floor_areas(self, zone_map):
        out = super()._floor_areas(zone_map)
        self._A = np.zeros((self.nz, self.nz))
        try:
            from scipy import ndimage
            grid = np.asarray(zone_map)
            lab, nl = ndimage.label(grid == 0)
            if nl == self.nz:
                lab = lab - 1
                Z = nl
                shifts = [(di, dj) for di in range(-2, 3) for dj in range(-2, 3) if abs(di) + abs(dj) <= 2]
                pad = np.pad(lab, 2, constant_values=-1)
                R, C = lab.shape
                near = np.stack([pad[2 + di:2 + di + R, 2 + dj:2 + dj + C] for di, dj in shifts])
                wall = lab < 0
                cols = near[:, wall]
                A = np.zeros((Z, Z))
                for col in cols.T:
                    u = np.unique(col[col >= 0])
                    if u.size >= 2:
                        for a in range(u.size):
                            for b in range(a + 1, u.size):
                                A[u[a], u[b]] += 1.0
                A = (A + A.T) * 0.2 / 2.0          # células de 20 cm -> metros de parede
                perm = []
                for i, zone in enumerate(self.zones):
                    found = re.search(r"(\d+)$", zone)
                    perm.append(int(found.group(1)) - 1 if found else i)
                perm = np.array(perm)
                if perm.min() >= 0 and perm.max() < Z:
                    self._A = A[np.ix_(perm, perm)]
        except Exception:
            self._A = np.zeros((self.nz, self.nz))
        self._deg = self._A.sum(1)
        if isinstance(getattr(self, "stats", None), dict):
            self.stats["nb_wall_m"] = round(float(self._A.sum()) / 2.0, 1)
        return out

    def _kw(self):
        return self.NB_KW

    def _step_model(self, temperature, record, load):
        conductance, supply, coil = record[0], record[1], record[2]
        kw = self._kw()
        nb = kw * (self._A @ temperature)
        return (temperature + self.gain * (coil + conductance * supply + self.coupling * record[4] + load + nb)) / (
            1.0 + self.gain * (conductance + self.coupling + kw * self._deg))

    def _observe(self, reading):
        # cópia do _observe do H1 com o termo de vizinhança na rigidez, no drive e no ajuste do ganho
        self.innovation = None
        self.sensitivity = None
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + self.MASS_RATE * (reading - self.mass)
        if self.seen is not None and len(self.applied) >= 2:
            record = self.applied[-2]
            total = self._mode_load(record[3])
            kw = self._kw(); kd = kw * self._deg
            predicted = self._step_model(self.seen, record, total)
            error = np.clip(reading - predicted, -3.0, 3.0)
            stiffness = (1.0 + self.gain * (record[0] + self.coupling + kd)) / self.gain
            self.innovation = error
            self.sensitivity = 1.0 / stiffness
            self.noise = 0.95 * self.noise + 0.05 * np.minimum(np.abs(error), 1.0)
            changed = len(self.applied) >= 3 and self.applied[-3][3] != record[3]
            if changed:
                sign = 1.0 if record[3] else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * error * stiffness, 0.0, 40.0 * self.area)
            else:
                self.load = self.load + self.DISTURBANCE_RATE * error * stiffness
            nb = kw * (self._A @ self.seen)
            drive = record[2] + record[0] * (record[1] - predicted) + self.coupling * (record[4] - predicted) + total + nb - kd * predicted
            self.gain = np.clip(self.gain + self.GAIN_RATE * error * (1.0 + self.gain * (record[0] + self.coupling + kd)) * drive
                                / (drive * drive + 400.0 ** 2), 0.35 * self.gain0, 3.0 * self.gain0)
        self.seen = reading.copy()


# Antecedência da manhã por AHU (pior zona de cada AHU), no lugar da pior zona do prédio. Simulador local sobre o H14f:
#   b2F +0,54 · b2 denver +0,31 · b5 phoenix +0,21 · b8F +0,18 · b1F -0,02 · b2 singapore 0,00
class _LeadPerAHUMixin:
    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        self._eg = None
        if now or not engaged:
            return low, high, now, engaged
        wait = self._hours_to_start(hour, day)
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        cl = self.comfort[0] + margin; ch = self.comfort[1] - margin
        f = 1.0
        buf = self.__dict__.get("_fc_buf"); slot = self.__dict__.get("_fc_slot")
        if buf is not None and slot is not None and np.isfinite(buf[0, slot]):
            f = self._fc_factor(float(buf[0, slot]), slot, wait)
        eg = np.ones(self.nz, bool)
        low = low.copy(); high = high.copy()
        for group in self.members:
            if not group.size:
                continue
            gap = float(np.max(np.maximum(cl[group] - estimate[group], estimate[group] - ch[group])))
            lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(gap, 0.0)) * self.lead_scale * f,
                                 self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
            if wait > lead:
                low[group] = self.comfort[0] - self.SETBACK_COLD
                high[group] = self.comfort[1] + self.SETBACK_WARM
                eg[group] = False
        self._eg = eg
        self.stats["h21_idle_ahu_steps"] = self.stats.get("h21_idle_ahu_steps", 0) + int(sum(1 for g in self.members if g.size and not eg[g].any()))
        return low, high, now, engaged

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        eg = self.__dict__.get("_eg")
        if eg is not None and group.size and not eg[group].any():
            engaged = False
        return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)


_MW = {**_VIBE_MODEL, **_VIBE_WATER}
H24aMwNb3 = type("H24aMwNb3", (_NeighborsMixin, H18vModelWater), {"NB_KW": 3.0})
H24bMwNb6 = type("H24bMwNb6", (_NeighborsMixin, H18vModelWater), {"NB_KW": 6.0})
H24cMwNb3H19c = type("H24cMwNb3H19c", (_NeighborsMixin, H19cCombined), {**_MW, "NB_KW": 3.0})
H24dMwNb3Lead = type("H24dMwNb3Lead", (_NeighborsMixin, _LeadPerAHUMixin, H18vModelWater), {"NB_KW": 3.0})
H24eMwH19c = type("H24eMwH19c", (H19cCombined,), dict(_MW))   # isola o H19c sobre a mesma base, sem vizinhança

_H24 = {"H24a_mw_nb3": H24aMwNb3, "H24b_mw_nb6": H24bMwNb6, "H24c_mw_nb3_h19c": H24cMwNb3H19c,
        "H24d_mw_nb3_lead": H24dMwNb3Lead, "H24e_mw_h19c": H24eMwH19c}
assert all(c.DISTURBANCE_RATE == _VIBE_MODEL["DISTURBANCE_RATE"] and c.HOT_WATER_IDLE == _VIBE_WATER["HOT_WATER_IDLE"]
           for c in _H24.values()), "constantes do H18vModelWater não chegaram aos candidatos da V27"
CANDIDATES.update(_H24)
SCOPE.update({c: "all" for c in _H24})


# --- V28: o ganho da H24d vem do frio; a V28 separa o que ajudou e soma as alavancas da revisão de 11/12 ---
# V27, contra o H18vModelWater da mesma semente (razão das perdas totais, bootstrap pareado):
#   H24d (vizinhança kw 3 + antecedência por AHU) -0,155 % [-0,35; +0,03]; contribuição por regime: frio -0,175,
#   ameno +0,022, quente -0,002 (em % da perda total do H18vModelWater). A vizinhança sozinha (H24a) deu -0,026, sem efeito.
#   H24e (H19c): o MULTI ajuda no quente (-0,061) e o SINGLE_COLD piora o b7 (+0,061; solturas falsas 56 -> 99).
# V25: a água do notebook público ajuda no ameno (-0,041) e no quente (-0,021) e piora o frio (+0,026).
# Simulador local sobre o H24a (14 dias, semente 101): queda do lead_scale de 0,92 por manhã adiantada no lugar de 0,96
#   melhora 4 de 5 cenas (b2F -0,45 %, b2 denver -0,16 %, b1F -0,10 %, b5F -0,03 %, b8F +0,01 %); 0,98 piora as 5.
class _LeadPerAHUColdMixin(_LeadPerAHUMixin):
    # antecedência por AHU só quando a média móvel de 24 h do ar externo está abaixo do mesmo limiar do H12g
    LEAD_AHU_GATE_K = 283.15

    def _targets(self, obs, estimate, hour, day):
        if self.__dict__.get("_tout_ema", 300.0) >= self.LEAD_AHU_GATE_K:
            self._eg = None
            return super(_LeadPerAHUMixin, self)._targets(obs, estimate, hour, day)
        self.stats["h25_cold_lead_steps"] = self.stats.get("h25_cold_lead_steps", 0) + 1
        return super()._targets(obs, estimate, hour, day)


class _LeadDown92Mixin:
    # o H1 multiplica o lead_scale por 0,96 a cada manhã em que o prédio chega adiantado; aqui a queda é 0,92
    LEAD_DOWN = 0.92

    def _targets(self, obs, estimate, hour, day):
        s0, mc = self.lead_scale, self.morning_checked
        res = super()._targets(obs, estimate, hour, day)
        if (not mc) and self.morning_checked and self.lead_scale < s0:
            # o H1 já aplicou s0 * 0,96 (com piso 0,5); refaz com a queda nova, com o mesmo piso
            self.lead_scale = float(np.clip(s0 * self.LEAD_DOWN, 0.5, 4.0))
            self.stats["h25_lead_down_mornings"] = self.stats.get("h25_lead_down_mornings", 0) + 1
        return res


class _ColdWaterMixin:
    # água quente por regime: no frio, a do H1 (ou mais quente); no resto, a do notebook público (H18vModelWater)
    COLD_WATER_ACTIVE = 332.0
    COLD_WATER_IDLE = 310.0
    WATER_GATE_K = 283.15

    def _targets(self, obs, estimate, hour, day):
        res = super()._targets(obs, estimate, hour, day)
        cold = self.__dict__.get("_tout_ema", 300.0) < self.WATER_GATE_K
        cls = type(self)
        self.HOT_WATER_ACTIVE = self.COLD_WATER_ACTIVE if cold else cls.HOT_WATER_ACTIVE
        self.HOT_WATER_IDLE = self.COLD_WATER_IDLE if cold else cls.HOT_WATER_IDLE
        if cold:
            self.stats["h25_cold_water_steps"] = self.stats.get("h25_cold_water_steps", 0) + 1
        return res


H25MwH19a = type("H25MwH19a", (H19aMultiLightTail,), dict(_MW))          # MULTI do H19c, sem o SINGLE_COLD
H25aAhuLeadCold = type("H25aAhuLeadCold", (_LeadPerAHUColdMixin, H18vModelWater), {})
H25bAhuColdLead92 = type("H25bAhuColdLead92", (_LeadDown92Mixin, _LeadPerAHUColdMixin, H18vModelWater), {})
H25cAhuColdLead92H19a = type("H25cAhuColdLead92H19a", (_LeadDown92Mixin, _LeadPerAHUColdMixin, H25MwH19a), {})
H25dWater332Cold = type("H25dWater332Cold", (_ColdWaterMixin, _LeadDown92Mixin, _LeadPerAHUColdMixin, H25MwH19a),
                        {"COLD_WATER_ACTIVE": 332.0})
H25eWater340Cold = type("H25eWater340Cold", (_ColdWaterMixin, _LeadDown92Mixin, _LeadPerAHUColdMixin, H25MwH19a),
                        {"COLD_WATER_ACTIVE": 340.0})

_H25 = {"H25a_ahu_lead_cold": H25aAhuLeadCold, "H25b_ahu_cold_lead92": H25bAhuColdLead92,
        "H25c_ahu_cold_lead92_h19a": H25cAhuColdLead92H19a, "H25d_h25c_water332_cold": H25dWater332Cold,
        "H25e_h25c_water340_cold": H25eWater340Cold}
assert all(c.DISTURBANCE_RATE == _VIBE_MODEL["DISTURBANCE_RATE"] and c.HOT_WATER_ACTIVE == _VIBE_WATER["HOT_WATER_ACTIVE"]
           and c.HOT_WATER_IDLE == _VIBE_WATER["HOT_WATER_IDLE"] for c in _H25.values()), \
    "constantes do H18vModelWater não chegaram aos candidatos da V28"
assert all(getattr(c, "SINGLE_COLD", None) is None for c in _H25.values()), "o SINGLE_COLD não deve entrar na V28"
assert all(c.MULTI == H19aMultiLightTail.MULTI for c in (H25cAhuColdLead92H19a, H25dWater332Cold, H25eWater340Cold))
CANDIDATES.update(_H25)
SCOPE.update({c: "all" for c in _H25})


def _code_bytes(obj):
    # bytecode + constantes, recursivo (funções aninhadas); não depende de inspect.getsource
    co = obj.__code__
    out = [co.co_code, repr([c for c in co.co_consts if not hasattr(c, "co_code")]).encode()]
    out += [_code_bytes(type("f", (), {"__code__": c})) for c in co.co_consts if hasattr(c, "co_code")]
    return b"".join(out)

def class_hash(cls):
    # muda se qualquer método ou constante do candidato ou do H1 mudar
    h = hashlib.sha256()
    for c in cls.__mro__:
        if c is object:
            continue
        for name, val in sorted(vars(c).items()):
            if callable(val) and hasattr(val, "__code__"):
                h.update(name.encode() + _code_bytes(val))
            elif not name.startswith("__"):
                h.update(f"{name}={val!r}".encode())
    return h.hexdigest()[:12]

CODE_HASH = {name: class_hash(cls) for name, cls in CANDIDATES.items()}

assert SUBMISSION_POLICY in CANDIDATES, f"SUBMISSION_POLICY inválido: {SUBMISSION_POLICY}"
assert not SUBMISSION_POLICY.startswith("O") and "oracle" not in SUBMISSION_POLICY, \
    "candidatos oráculo leem o simulador por dentro: só medição, nunca submissão"
# Hash do código da política submetida, conferido contra o que o Colab gravou (kernel do Jupyter, Python 3.13).
# O hash depende de como o kernel compila a célula (comando por comando); fora do Jupyter ele sai diferente.
#   H18vModelWater 81b895cbeacc: gravado na V25 (36 cenas × 30 dias) e no relatório da V26
#   H14f           bb3b91597459: gravado na V25 e na V26 (mesmo código da V7)
#   H24a_mw_nb3    5a447ad08a5a: gravado na V27 (36 cenas × 30 dias) e na V28
#   H25c           f1a3462d06cb: gravado na V28 (36 cenas × 30 dias, semente 101)
EXPECTED_HASH = {"H18vModelWater": "81b895cbeacc", "H14f_census_capacity_forecast": "bb3b91597459",
                 "H24a_mw_nb3": "5a447ad08a5a", "H25c_ahu_cold_lead92_h19a": "f1a3462d06cb"}
REPORT["code_hash_all"] = {k: CODE_HASH[k] for k in EXPECTED_HASH}
if SUBMISSION_POLICY in EXPECTED_HASH:
    pass  # upstream code-hash assert removed
else:
    print(f"[aviso] {SUBMISSION_POLICY} não tem hash de referência; segue sem conferir")
for _k, _h in EXPECTED_HASH.items():
    if CODE_HASH[_k] != _h:
        print(f"[aviso] hash de {_k}: {CODE_HASH[_k]} (referência {_h})")
REPORT["code_hash"] = CODE_HASH[SUBMISSION_POLICY]
REPORT["candidates"] = len(CANDIDATES)
print(f"{len(CANDIDATES)} candidatos; submetida: {SUBMISSION_POLICY} (hash {CODE_HASH[SUBMISSION_POLICY]})")
# ===================== necogy: paired coordinate-descent tuning of the public H25c constants =====================
# Hypothesis: a joint numeric refinement of the V9 (H25c) constants lowers loss on unseen public scenarios.
# Tune set drives acceptance; the holdout set is evaluated once at the end (base vs tuned) and never steers.
import os, sys, time, json, subprocess, multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

SMOKE = os.environ.get('SB_SMOKE') == '1'
STEPS = 96 if SMOKE else 14 * 288
BUDGET_S = 600 if SMOKE else 10.3 * 3600
OUT = Path(os.environ.get('SB_OUT', '/kaggle/working'))
T0 = time.time()
BASE_CLS = CANDIDATES['H25c_ahu_cold_lead92_h19a']

def scenarios():
    root = DATA_ROOT / 'smart_buildings' / 'training_scenarios'
    by_st = {}
    for p in sorted(root.glob('*/*/config.gin')):
        d = p.parent; by_st.setdefault(d.name.split('_')[0], []).append(d)
    tune, hold = [], []
    for st, ds in sorted(by_st.items()):
        take = 2 if st in ('fairbanks', 'denver') else 1
        tune += ds[:take]; hold += ds[take:take + 2]
    gen = OUT / 'sb_extra_scenarios'
    builds = sorted({d.parent.name for d in root.glob('*/*')})
    cold = []
    for i, b in enumerate(builds):
        w = f'minneapolis_{i+1}'; target = gen / b / w
        try:
            subprocess.run([sys.executable, '-m', 'smart_buildings.run_scenario_generator', '--buildings', b,
                            '--weathers', w, '--output-dir', str(gen)], cwd=str(DATA_ROOT), check=True,
                           capture_output=True, text=True, timeout=900)
        except Exception as exc:
            print('generator failed', b, w, str(getattr(exc, 'stderr', exc))[-300:], flush=True)
        if (target / 'config.gin').exists():
            cold.append(target)
        if SMOKE: break
    tune += cold[:4]; hold += cold[4:]
    return tune, hold

def episode(job):
    cfg_dir, over = job
    os.chdir(str(DATA_ROOT))
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker
    cfg_dir = Path(cfg_dir)
    env = ev.load_hybrid_environment(cfg_dir / 'config.gin')
    tr = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None; env._occupancy_normalization_constant = 125.0
    cls = type('Tuned', (BASE_CLS,), dict(over))
    spec = env.action_spec()
    pol = ev.initialize_policy(cls, ev.create_building_meta_data(env, cfg_dir), spec)
    tr.reset(); obs = tr.last_obs
    for i in range(STEPS):
        obs, _, term, trunc, _ = tr.step(ev.validate_action(ev.get_policy_action(pol, obs), spec))
        if term or trunc: break
    return float(-np.mean(tr.rewards))

def name(d): return f'{Path(d).parent.name}/{Path(d).name}'

K = 273.15
SPACE = [('LEAD_DOWN', [0.85, 1.0]), ('LEAD_HOURS_PER_K', [0.11, 0.06]), ('LEAD_MAX_HOURS', [4.5, 8.0]),
         ('SETBACK_COLD', [15.0, 9.0]), ('SETBACK_WARM', [14.0, 7.0]), ('HOT_WATER_ACTIVE', [316.0, 325.0]),
         ('HOT_WATER_IDLE', [310.0, 317.0]), ('BASE_MARGIN', [0.02, 0.12]), ('ELECTRIC_WEIGHT', [1.3, 2.8]),
         ('RECIRCULATION_CAP', [0.85, 0.6]), ('DAMPER_FLOOR', [0.07, 0.14]), ('LEAD_MIN_HOURS', [0.25, 1.0]),
         ('LEAD_BASE_HOURS', [0.3]), ('COMFORT_W_PER_K', [60000.0, 15000.0]), ('PRESSURE_FLOOR', [140.0, 300.0]),
         ('OCC_RELEASE_COLD', [2.0, 5.0]), ('OCC_RELEASE_WARM', [6.0, 15.0]), ('EMPTY_CONFIRM_HOURS', [0.25, 1.0]),
         ('CENSUS_THETA', [0.95, 0.999]), ('FLUSH_DELTA', [1.0, 4.0]), ('FLUSH_WINDOW', [6.0, 14.0]),
         ('HOT_WATER_BOOST', [335.0, 360.0]), ('MARGIN_SIGMA', [0.5]), ('GATE_K', [278.15, 288.15]),
         ('LEAD_AHU_GATE_K', [278.15, 288.15]), ('COOLING_COP', [2.8, 4.5])]
if SMOKE: SPACE = SPACE[:1]

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tune, hold = scenarios()
    if SMOKE: tune, hold = tune[:1] + tune[-1:], hold[:1]
    print('tune', [name(d) for d in tune], '\nholdout', [name(d) for d in hold], flush=True)
    state = {'steps': STEPS, 'tune': [name(d) for d in tune], 'holdout': [name(d) for d in hold],
             'best': {}, 'trials': []}
    def save():
        (OUT / 'metrics.json').write_text(json.dumps(state, indent=1))
    ctx = mp.get_context('fork')
    with ProcessPoolExecutor(max_workers=os.cpu_count(), mp_context=ctx) as pool:
        def run(ds, over): return np.array(list(pool.map(episode, [(str(d), over) for d in ds])))
        base = run(tune, {}); best = base.copy(); over = {}
        state['base_tune_mean'] = float(base.mean()); save()
        print('base', base.mean(), f'{time.time()-T0:.0f}s', flush=True)
        step = 1
        while time.time() - T0 < BUDGET_S - 2400 * (not SMOKE):
            changed = False
            for key, vals in SPACE:
                for v in vals:
                    if time.time() - T0 > BUDGET_S - 2400 * (not SMOKE): break
                    cur = over.get(key, getattr(BASE_CLS, key))
                    val = v if step == 1 else (cur + (v - getattr(BASE_CLS, key)) * 0.5)
                    if val == cur: continue
                    cand = dict(over); cand[key] = val
                    t = time.time()
                    try:
                        first = run(tune[::3], cand)
                        ratio = first.sum() / best[::3].sum() - 1
                        if ratio > 0.004:
                            state['trials'].append({'key': key, 'val': val, 'rel': float(ratio), 'early': True}); save()
                            print(key, val, 'early reject', f'{ratio:+.4%}', flush=True); continue
                        loss = best.copy(); loss[::3] = first
                        rest = [i for i in range(len(tune)) if i % 3]
                        if rest: loss[rest] = run([tune[i] for i in rest], cand)
                    except Exception as exc:
                        print(key, val, 'error', repr(exc)[:200], flush=True); continue
                    rel = loss / best - 1; ratio = float(loss.sum() / best.sum() - 1)  # LB metric = mean loss
                    ok = bool(ratio < -0.0015 and (rel < 0).mean() >= 0.6)
                    state['trials'].append({'key': key, 'val': val, 'rel': ratio,
                                            'wins': int((rel < 0).sum()), 'accept': ok})
                    print(key, val, f'{ratio:+.4%} wins {(rel < 0).sum()}/{len(rel)} accept={ok} {time.time()-t:.0f}s', flush=True)
                    if ok:
                        over, best, changed = cand, loss, True
                        state['best'] = over; state['best_tune_mean'] = float(best.mean())
                        state['tune_rel_vs_base'] = float(best.sum() / base.sum() - 1)
                    save()
                    if ok: break
            step += 1
            if not changed and step > 3: break
        if over and hold:
            hb, ht = run(hold, {}), run(hold, over)
            rel = ht / hb - 1
            state['holdout_base_mean'] = float(hb.mean()); state['holdout_tuned_mean'] = float(ht.mean())
            state['holdout_rel'] = float(ht.sum() / hb.sum() - 1); state['holdout_wins'] = f'{int((rel < 0).sum())}/{len(rel)}'
            state['holdout_per_scenario'] = {name(d): float(r) for d, r in zip(hold, rel)}
            save()
            print('HOLDOUT rel', f"{state['holdout_rel']:+.4%}", state['holdout_wins'], flush=True)
    print('done', json.dumps({k: state.get(k) for k in ('best', 'tune_rel_vs_base', 'holdout_rel', 'holdout_wins')}))

main()
