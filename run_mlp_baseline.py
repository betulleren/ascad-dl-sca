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
    parser.add_argument("--scaler-type", type=str, default="standard", choices=["standard", "minmax", "robust", "none"])
    parser.add_argument("--activation", type=str, default="relu", choices=["relu", "selu", "elu", "tanh"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-traces", type=int, default=2000)
    parser.add_argument("--n-attacks", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-name", type=str, default=None)
    parser.add_argument("--save-model", type=str, default=None, help="Eğitilen modeli .keras olarak kaydet")
    parser.add_argument("--load-model", type=str, default=None, help="Önceden eğitilmiş .keras modeli yükle (eğitimi atlar)")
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

    # 3. Model kurulumu / yükleme ve eğitim (erken durdurma yok)
    if args.load_model is not None:
        model = tf.keras.models.load_model(args.load_model)
        history = None
    else:
        model = build_mlp_best(
            input_shape=(X_prof_scaled.shape[1],),
            num_classes=num_classes,
            learning_rate=args.lr,
            activation=args.activation,
        )
        history = model.fit(
            X_prof_scaled,
            Y_prof,
            batch_size=args.batch_size,
            epochs=args.epochs,
            validation_split=0.1,
            shuffle=True,
            verbose=2,
        )
        if args.save_model is not None:
            model_out = Path(args.save_model)
            model_out.parent.mkdir(parents=True, exist_ok=True)
            model.save(model_out)
            print("Model kaydedildi:", model_out)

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
    for milestone in (100, 250, 500, 1000, 1500, 2000):
        if milestone <= len(mean_ranks):
            print(f"  {milestone}. iz Mean Key Rank: {mean_ranks[milestone - 1]:.2f} ± {std_ranks[milestone - 1]:.2f}")
    print(f"Minimum ortalama Key Rank: {mean_ranks.min():.2f} ({int(np.argmin(mean_ranks)) + 1}. izde)")
    print(f"Son ortalama Key Rank ({len(mean_ranks)}. iz): {mean_ranks[-1]:.2f}")

    # 5. Grafik ve CSV kaydet
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    default_tag = Path(args.attack_data_path).stem.replace("ASCAD_", "").replace("ASCAD", "desync0") if args.attack_data_path else "desync0"
    file_name = args.output_name or f"mlp_{args.leakage_model}_{default_tag}_{args.activation}_{args.scaler_type}_ep{args.epochs}_rank.png"
    out_path = results_dir / file_name
    csv_path = out_path.with_suffix(".csv")

    rank_table = np.column_stack([np.arange(1, len(mean_ranks) + 1), mean_ranks, std_ranks])
    np.savetxt(
        csv_path,
        rank_table,
        delimiter=",",
        header="trace_count,mean_key_rank,std_key_rank",
        comments="",
    )

    if history is not None:
        hist_path = results_dir / f"{out_path.stem}_history.csv"
        hist_cols = list(history.history.keys())
        hist_data = np.column_stack([np.arange(1, len(history.history[hist_cols[0]]) + 1)] + [history.history[k] for k in hist_cols])
        np.savetxt(
            hist_path,
            hist_data,
            delimiter=",",
            header="epoch," + ",".join(hist_cols),
            comments="",
        )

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
    plt.title(f"MLP_best ({args.leakage_model.upper()}, {args.activation}, {args.scaler_type}, {default_tag}) ({args.epochs} Epochs)")
    plt.xlabel("Saldırı İzi Sayısı (Number of Attack Traces)")
    plt.ylabel("Anahtar Sıralaması (Key Rank, 0 = En İyi)")
    plt.ylim(-5, y_top)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Grafik kaydedildi:", out_path)
    print("CSV kaydedildi:", csv_path)


if __name__ == "__main__":
    main()
