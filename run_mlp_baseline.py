from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from src.data_loader import load_ascad
from src.metrics import compute_mean_key_rank
from src.models import build_mlp_best
from src.preprocessing import flatten_for_mlp, scale_traces


def set_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="ASCAD MLP_best deney koşucusu")
    parser.add_argument("--data-path", type=str, default="data/ASCAD.h5")
    parser.add_argument(
        "--attack-data-path",
        type=str,
        default=None,
        help="Farklı bir saldırı seti (ör. data/ASCAD_desync50.h5) test edilecekse belirtin.",
    )
    parser.add_argument("--leakage-model", type=str, default="id", choices=["id", "hw"])
    parser.add_argument("--scaler-type", type=str, default="standard")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-traces", type=int, default=2000)
    parser.add_argument("--n-attacks", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-name", type=str, default=None)
    args = parser.parse_args()

    set_seeds(args.seed)
    num_classes = 256 if args.leakage_model == "id" else 9

    # 1. Profilleme ve saldırı verisini yükle
    X_prof, Y_prof, X_attack, _, plt_attack, real_key = load_ascad(
        args.data_path, target_byte=2, leakage_model=args.leakage_model
    )

    if args.attack_data_path is not None:
        _, _, X_attack, _, plt_attack, real_key = load_ascad(
            args.attack_data_path, target_byte=2, leakage_model=args.leakage_model
        )

    # 2. Yalnızca Profiling verisine fit et (data leakage önlemi)
    X_prof_scaled, X_attack_scaled, _ = scale_traces(
        X_prof, X_attack, scaler_type=args.scaler_type
    )
    X_prof_scaled = flatten_for_mlp(X_prof_scaled)
    X_attack_scaled = flatten_for_mlp(X_attack_scaled)

    # 3. Model kurulumu ve eğitimi
    model = build_mlp_best(
        input_shape=(X_prof_scaled.shape[1],),
        num_classes=num_classes,
        learning_rate=args.lr,
    )
    model.fit(
        X_prof_scaled,
        Y_prof,
        batch_size=args.batch_size,
        epochs=args.epochs,
        validation_split=0.1,
        shuffle=True,
        verbose=1,
    )

    # 4. Saldırı setinde tahmin ve Mean Key Rank hesaplama
    preds = model.predict(X_attack_scaled, batch_size=256, verbose=0)
    mean_ranks, std_ranks = compute_mean_key_rank(
        predictions=preds,
        plt_attack=plt_attack,
        real_key=real_key,
        target_byte=2,
        leakage_model=args.leakage_model,
        max_traces=args.max_traces,
        n_attacks=args.n_attacks,
        seed=args.seed,
    )

    print(f"Başlangıç ortalama Key Rank (1. iz): {mean_ranks[0]:.2f}")
    print(f"Son ortalama Key Rank ({len(mean_ranks)}. iz): {mean_ranks[-1]:.2f}")

    # 5. Grafiği kaydet
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    default_tag = "desync50" if args.attack_data_path else "desync0"
    file_name = args.output_name or f"mlp_{args.leakage_model}_{default_tag}_ep{args.epochs}_rank.png"
    out_path = results_dir / file_name

    y_top = 260
    x_axis = np.arange(1, len(mean_ranks) + 1)
    plt.figure(figsize=(8, 4.5))
    plt.plot(x_axis, mean_ranks, label="Mean Key Rank", linewidth=1.8)
    plt.fill_between(
        x_axis,
        np.clip(mean_ranks - std_ranks, 0, y_top),
        np.clip(mean_ranks + std_ranks, 0, y_top),
        alpha=0.2,
        label="±1 Std",
    )
    plt.axhline(0, linestyle="--", linewidth=1, alpha=0.7)
    plt.title(f"MLP_best ({args.leakage_model.upper()}, {default_tag}) Mean Key Rank ({args.epochs} Epochs)")
    plt.xlabel("Saldırı İzi Sayısı (Number of Attack Traces)")
    plt.ylabel("Anahtar Sıralaması (Key Rank, 0 = En İyi)")
    plt.ylim(-5, y_top)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Grafik kaydedildi:", out_path)


if __name__ == "__main__":
    main()