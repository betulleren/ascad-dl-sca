import argparse
import os
from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.data_loader import load_ascad
from src.metrics import compute_mean_key_rank
from src.models import build_cnn_best, build_mlp_best
from src.preprocessing import (
    flatten_for_mlp,
    random_shift_traces,
    reshape_for_cnn,
    scale_traces,
)


def set_global_seed(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ASCAD Derin Öğrenme Eğitimi ve Key Rank Değerlendirmesi")
    parser.add_argument("--h5-path", type=str, default="data/ASCAD.h5")
    parser.add_argument("--model", type=str, default="cnn_best", choices=["cnn_best", "mlp_best"])
    parser.add_argument("--target-byte", type=int, default=2)
    parser.add_argument("--leakage-model", type=str, default="id", choices=["id", "hw"])
    parser.add_argument("--scaler", type=str, default="standard", choices=["standard", "minmax", "robust", "none"])
    parser.add_argument("--max-shift", type=int, default=0, help="Eğitim izlerine uygulanacak maksimum rastgele kaydırma")
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--dense-units", type=int, default=4096, help="CNN_best Dense katman nöron sayısı")
    parser.add_argument("--dropout-rate", type=float, default=0.0, help="CNN_best Dense katmanları arası Dropout oranı")
    parser.add_argument("--cnn-batchnorm", action="store_true", help="CNN_best Conv1D bloklarında BatchNormalization kullan")
    parser.add_argument("--mixed-precision", action="store_true", help="GPU'da mixed_float16 etkinleştir")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-traces", type=int, default=2000, help="Key Rank eğrisinde değerlendirilecek saldırı izi sayısı")
    parser.add_argument("--n-attacks", type=int, default=50, help="Ortalama Key Rank için rastgele saldırı tekrarı")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--max-prof-samples", type=int, default=None, help="Hızlı duman testi için profilleme izi sınırı")
    parser.add_argument("--max-attack-samples", type=int, default=None, help="Hızlı duman testi için saldırı izi sınırı")
    return parser.parse_args()


def save_rank_plot(mean_ranks: np.ndarray, std_ranks: np.ndarray, out_png: Path, title: str) -> None:
    x = np.arange(1, len(mean_ranks) + 1)
    plt.figure(figsize=(8, 4.5))
    plt.plot(x, mean_ranks, label="Mean Key Rank", linewidth=1.8)
    plt.fill_between(
        x,
        np.clip(mean_ranks - std_ranks, 0, 255),
        np.clip(mean_ranks + std_ranks, 0, 255),
        alpha=0.2,
        label="±1 Std",
    )
    plt.axhline(0, linestyle="--", linewidth=1.0, color="green", label="Rank = 0 (Anahtar Bulundu)")
    plt.title(title)
    plt.xlabel("Saldırı İzi Sayısı (Number of Attack Traces)")
    plt.ylabel("Key Rank (0..255)")
    plt.ylim(-2, 260)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    if args.mixed_precision:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")

    dataset_tag = Path(args.h5_path).stem
    run_name = args.run_name or f"{args.model}_{dataset_tag}_shift{args.max_shift}_seed{args.seed}"

    num_classes = 256 if args.leakage_model == "id" else 9

    X_prof, Y_prof, X_attack, Y_attack, plt_attack, real_key = load_ascad(
        h5_path=args.h5_path,
        target_byte=args.target_byte,
        leakage_model=args.leakage_model,
    )

    if args.max_prof_samples is not None:
        X_prof = X_prof[: args.max_prof_samples]
        Y_prof = Y_prof[: args.max_prof_samples]

    if args.max_attack_samples is not None:
        X_attack = X_attack[: args.max_attack_samples]
        Y_attack = Y_attack[: args.max_attack_samples]
        plt_attack = plt_attack[: args.max_attack_samples]

    # Eğitim ve doğrulama (validation) bölünmesi
    n_prof = X_prof.shape[0]
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_prof)
    val_count = max(1, int(n_prof * args.val_split))
    val_idx = perm[:val_count]
    tr_idx = perm[val_count:]

    X_tr, Y_tr = X_prof[tr_idx], Y_prof[tr_idx]
    X_val, Y_val = X_prof[val_idx], Y_prof[val_idx]

    # Ölçekleyici yalnızca X_tr üzerinde fit edilir
    scaled = scale_traces(X_tr, X_attack, X_val=X_val, scaler_type=args.scaler)
    X_tr_s, X_attack_s, X_val_s, _ = scaled

    # Data augmentation yalnızca eğitim izlerine uygulanır
    if args.max_shift > 0:
        X_tr_s = random_shift_traces(X_tr_s, max_shift=args.max_shift, seed=args.seed, pad_mode="edge")

      # Model mimarisine göre giriş şekillendirme
    if args.model == "cnn_best":
        X_tr_in = reshape_for_cnn(X_tr_s)
        X_val_in = reshape_for_cnn(X_val_s)
        X_attack_in = reshape_for_cnn(X_attack_s)
        model = build_cnn_best(
            input_shape=X_tr_in.shape[1:],
            num_classes=num_classes,
            learning_rate=args.lr,
            dense_units=args.dense_units,
            dropout_rate=args.dropout_rate,
            use_batchnorm=args.cnn_batchnorm,
        )
    else:
        X_tr_in = flatten_for_mlp(X_tr_s)
        X_val_in = flatten_for_mlp(X_val_s)
        X_attack_in = flatten_for_mlp(X_attack_s)
        model = build_mlp_best(
            input_shape=X_tr_in.shape[1:],
            num_classes=num_classes,
            learning_rate=args.lr,
        )

    models_dir = Path("models")
    results_dir = Path("results")
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = models_dir / f"{run_name}.keras"
    csv_log_path = results_dir / f"{run_name}_history.csv"
    rank_csv_path = results_dir / f"{run_name}_key_rank.csv"
    rank_png_path = results_dir / f"{run_name}_key_rank.png"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(csv_log_path), append=False),
    ]

    model.fit(
        X_tr_in,
        Y_tr,
        validation_data=(X_val_in, Y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # En iyi modeli yükleyip saldırı setinde Key Rank hesapla
    best_model = tf.keras.models.load_model(str(ckpt_path))
    preds = best_model.predict(X_attack_in, batch_size=args.batch_size, verbose=0)

    mean_ranks, std_ranks = compute_mean_key_rank(
        predictions=preds,
        plt_attack=plt_attack,
        real_key=real_key,
        target_byte=args.target_byte,
        leakage_model=args.leakage_model,
        max_traces=args.max_traces,
        n_attacks=args.n_attacks,
        seed=args.seed,
    )

    rank_table = np.column_stack([
        np.arange(1, len(mean_ranks) + 1),
        mean_ranks,
        std_ranks,
    ])
    np.savetxt(
        rank_csv_path,
        rank_table,
        delimiter=",",
        header="trace_count,mean_key_rank,std_key_rank",
        comments="",
    )

    save_rank_plot(
        mean_ranks=mean_ranks,
        std_ranks=std_ranks,
        out_png=rank_png_path,
        title=f"{run_name} ({args.leakage_model.upper()})",
    )

    final_rank = mean_ranks[-1]
    zero_indices = np.where(mean_ranks == 0.0)[0]
    first_zero = int(zero_indices[0] + 1) if len(zero_indices) > 0 else None
    print(f"[TAMAMLANDI] Run: {run_name}")
    print(f"  - En iyi model: {ckpt_path}")
    print(f"  - Son iz ({len(mean_ranks)}) Mean Key Rank: {final_rank:.2f}")
    print(f"  - İlk Rank=0 iz sayısı: {first_zero if first_zero is not None else 'Ulaşılamadı'}")
    print(f"  - Grafik: {rank_png_path}")


if __name__ == "__main__":
    main()