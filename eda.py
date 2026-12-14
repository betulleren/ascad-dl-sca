import numpy as np
import matplotlib.pyplot as plt
from src.data_loader import load_ascad

X_prof, Y_prof, X_attack, Y_attack, plt_attack, real_key = load_ascad("data/ASCAD.h5")

print("X_prof min/max/mean/std:", X_prof.min(), X_prof.max(), X_prof.mean(), X_prof.std())
print("Hedef byte (index=2) gerçek anahtar (hex):", hex(int(real_key[2])))
print("Benzersiz sınıf sayısı:", len(np.unique(Y_prof)), "Min/Max sınıf:", Y_prof.min(), Y_prof.max())

fig, axes = plt.subplots(1, 2, figsize=(13, 4))

axes[0].plot(X_prof[0], linewidth=0.8)
axes[0].set_title("Örnek Güç İzi (Profiling Trace #0)")
axes[0].set_xlabel("Zaman Örneği (0..699)")
axes[0].set_ylabel("Genlik")

counts = np.bincount(Y_prof, minlength=256)
axes[1].bar(np.arange(256), counts, width=1.0)
axes[1].set_title("Sınıf Dağılımı (256 Sınıf - ID Modeli)")
axes[1].set_xlabel("S-Box Çıkış Sınıfı (0..255)")
axes[1].set_ylabel("İz Sayısı")

plt.tight_layout()
plt.show()