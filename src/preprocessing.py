from pathlib import Path
from typing import Optional, Tuple, Union
import joblib
import numpy as np
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


def create_scaler(scaler_type: str = "standard"):
    """Desteklenen ölçekleyici nesnesini döndürür."""
    key = scaler_type.lower()
    if key == "standard":
        return StandardScaler()
    if key == "minmax":
        return MinMaxScaler()
    if key == "robust":
        return RobustScaler()
    if key in ("none", "off", "false"):
        return None
    raise ValueError(
        f"Desteklenmeyen scaler_type: '{scaler_type}'. "
        "'standard', 'minmax', 'robust' veya 'none' kullanın."
    )


def scale_traces(
    X_prof: np.ndarray,
    X_attack: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    scaler_type: str = "standard",
):
    """
    Scaler'ı yalnızca X_prof üzerinde fit eder (data leakage önlemi).
    X_attack ve opsiyonel X_val yalnızca transform ile ölçeklenir.
    """
    X_prof_f = np.asarray(X_prof, dtype=np.float32)
    X_attack_f = np.asarray(X_attack, dtype=np.float32)

    scaler = create_scaler(scaler_type)
    if scaler is None:
        if X_val is not None:
            return X_prof_f, X_attack_f, np.asarray(X_val, dtype=np.float32), None
        return X_prof_f, X_attack_f, None

    prof_shape = X_prof_f.shape
    attack_shape = X_attack_f.shape

    X_prof_2d = X_prof_f.reshape(prof_shape[0], -1)
    X_attack_2d = X_attack_f.reshape(attack_shape[0], -1)

    X_prof_scaled = scaler.fit_transform(X_prof_2d).reshape(prof_shape).astype(np.float32)
    X_attack_scaled = scaler.transform(X_attack_2d).reshape(attack_shape).astype(np.float32)

    # Sayısal taşma / NaN / Inf koruması
    X_prof_scaled = np.nan_to_num(X_prof_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    X_attack_scaled = np.nan_to_num(X_attack_scaled, nan=0.0, posinf=0.0, neginf=0.0)

    if X_val is not None:
        X_val_f = np.asarray(X_val, dtype=np.float32)
        val_shape = X_val_f.shape
        X_val_2d = X_val_f.reshape(val_shape[0], -1)
        X_val_scaled = scaler.transform(X_val_2d).reshape(val_shape).astype(np.float32)
        X_val_scaled = np.nan_to_num(X_val_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        return X_prof_scaled, X_attack_scaled, X_val_scaled, scaler

    return X_prof_scaled, X_attack_scaled, scaler


def reshape_for_cnn(X: np.ndarray) -> np.ndarray:
    """
    2B güç izlerini (N, L) 1D-CNN girişi olan (N, L, 1) şekline çevirir.
    Zaten (N, L, C) ise float32 olarak döndürür.
    """
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 2:
        return np.expand_dims(arr, axis=-1)
    if arr.ndim == 3:
        return arr
    raise ValueError(f"Beklenmeyen giriş boyutu: {arr.shape}. 2B veya 3B dizi bekleniyor.")


def flatten_for_mlp(X: np.ndarray) -> np.ndarray:
    """3B (N, L, 1) veya 2B (N, L) diziyi MLP girişi olan (N, L) şekline getirir."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        return arr.squeeze(-1)
    if arr.ndim == 2:
        return arr
    return arr.reshape(arr.shape[0], -1)


def random_shift_traces(
    X: np.ndarray,
    max_shift: int = 50,
    seed: Optional[int] = 42,
    pad_mode: str = "edge",
) -> np.ndarray:
    """
    Güç izlerini [-max_shift, +max_shift] aralığında rastgele zaman ekseninde kaydırır.
    2B (N, L) ve 3B (N, L, C) dizilerle çalışır.
    """
    arr = np.asarray(X, dtype=np.float32)
    if max_shift <= 0:
        return arr.copy()

    if arr.shape[1] <= max_shift:
        raise ValueError(
            f"max_shift ({max_shift}), sinyal uzunluğundan ({arr.shape[1]}) küçük olmalıdır."
        )

    rng = np.random.default_rng(seed)
    shifts = rng.integers(-max_shift, max_shift + 1, size=arr.shape[0])
    shifted = np.empty_like(arr, dtype=np.float32)

    for i, s in enumerate(shifts):
        s = int(s)
        if s == 0:
            shifted[i] = arr[i]
        elif s > 0:
            # Sağa kaydırma
            shifted[i, s:] = arr[i, :-s]
            if pad_mode == "edge":
                shifted[i, :s] = arr[i, 0]
            elif pad_mode == "reflect":
                shifted[i, :s] = arr[i, s:0:-1]
            elif pad_mode == "zero":
                shifted[i, :s] = 0.0
            else:
                raise ValueError(f"Desteklenmeyen pad_mode: {pad_mode}")
        else:
            # Sola kaydırma
            k = -s
            shifted[i, :-k] = arr[i, k:]
            if pad_mode == "edge":
                shifted[i, -k:] = arr[i, -1]
            elif pad_mode == "reflect":
                shifted[i, -k:] = arr[i, -2 : -k - 2 : -1]
            elif pad_mode == "zero":
                shifted[i, -k:] = 0.0
            else:
                raise ValueError(f"Desteklenmeyen pad_mode: {pad_mode}")

    return shifted


def save_scaler(scaler, path: Union[str, Path]) -> None:
    """Eğitimde fit edilen scaler nesnesini diske kaydeder."""
    if scaler is None:
        return
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, out_path)


def load_scaler(path: Union[str, Path]):
    """Kaydedilmiş scaler nesnesini yükler."""
    return joblib.load(Path(path))