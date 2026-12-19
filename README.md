# 🛡️ Deep Parameter Layer (V7.0 - Zırhlı & Hız Optimize Sürüm)

**Deep Parameter Layer (V7.0)**, geleneksel `nn.Linear` katmanlarının ötesine geçerek parametre başına yüksek bilgi doygunluğu, dinamik rank bükme, birleştirilmiş matris çarpımı (Fused GEMM) ve `torch.compile` uyumluluğu sunan yeni nesil bir derin öğrenme mimarisidir.

---

## 🇹🇷 Türkçe Açıklama

### 🚀 Öne Çıkan Özellikler
- **Birleştirilmiş Matris Çarpımı (Fused GEMM):** Girdi tensörü ($x$) hem `w_outer` hem de `A` matrisiyle tek bir büyük matris çarpımında işlenerek bellek trafiği ve çekirdek başlatma maliyeti azaltılır.
- **Tam `torch.compile` & `bfloat16` Uyumluluğu:** Saf PyTorch mimarisi sayesinde `tanh`, `clamp`, çarpma ve toplama işlemleri tek bir GPU çekirdeğinde (kernel fusion) birleştirilir; ağır işlemler Tensor Core hızında çalışır.
- **Dinamik Rank Yönetimi (`set_active_rank`):** Çalışma zamanında (runtime) katmanın kapasitesi sistem çökmeden anlık olarak küçültülebilir veya büyütülebilir.
- **Sayısal Kararlılık & İsteğe Bağlı Güvenlik Kalkanı:** Modülasyon adımı hassas `float32` korumasıyla hesaplanır; `MOD_CLAMP` ile gradyan patlamaları önlenir ve ihtiyaç hâlinde `sanitize=True` ile `NaN`/`Inf` temizliği anında devreye alınabilir.
- **Matematiksel Zeka:** Tek bir katman olmasına rağmen, düşük ranklı alt ağ modülasyonu sayesinde doğrusal olmayan (non-linear) karmaşık örüntüleri (Örn: XOR benzeri bükülmüş yapılar) başarıyla çözer.

### 📊 Performans ve Zeka Testi Sonuçları
- **Matematiksel İfade Gücü (XOR Skoru):** Standart `nn.Linear` çizgisel sınırları aşamayarak %50 başarıda kalırken, Deep Parameter **%99.4** doğruluk oranına ulaşmıştır.
- **Bellek ve Hız Dengesi:**
  - **v6.4 (Bellek Odaklı):** Özel `torch.autograd.Function` ve yeniden hesaplama (recomputation) ile maksimum VRAM tasarrufu.
  - **v7.0 (Hız Odaklı):** Fused GEMM + `torch.compile` + `bfloat16` ile ifade gücünden ödün vermeden yüksek eğitim ve çıkarım hızı.

---

## 🇬🇧 English Description

### 🚀 Key Features
- **Fused GEMM (`w_outer` + `A`):** Projects the input tensor ($x$) through both `w_outer` and `A` in a single matrix multiplication, cutting memory bandwidth overhead.
- **Full `torch.compile` & `bfloat16` Compatibility:** Built in pure PyTorch so `tanh`, `clamp`, multiplication, and addition fuse cleanly into a single GPU kernel while heavy matmuls leverage Tensor Cores.
- **Dynamic Rank Scaling (`set_active_rank`):** Dynamically prune or scale the bottleneck rank size at runtime without corrupting or restarting the model state.
- **Numerical Stability & Optional Safety Shield:** Computes modulation in `float32` for precision, applies `MOD_CLAMP` to prevent gradient explosions, and supports `sanitize=True` for on-the-fly `NaN`/`Inf` cleanup.
- **High Information Density:** Acts like a miniature sub-network within a single layer to warp and separate non-linear mathematical structures.

### 📊 Benchmark & Intelligence Metrics
- **Non-Linear Intelligence Score (XOR):** While standard `nn.Linear` stalls at 50% (random guess) on non-linear boundaries, Deep Parameter achieves an outstanding **99.4%** accuracy.
- **Speed vs. Memory Modes:**
  - **v6.4 (Memory-Efficient):** Custom `torch.autograd.Function` with activation recomputation for minimal VRAM usage.
  - **v7.0 (Speed-Optimized):** Fused GEMM + `torch.compile` + `bfloat16` for maximum throughput with zero loss in expressive power.

---

## 🛠️ Kurulum & Kullanım / Installation & Usage

```python
import torch
# main.py dosyasından katmanı projenize dahil edin
from main import DeepParameterLinearFast

# Katmanı tanımlayın (In: 4096, Out: 4096, Max Rank: 64)
layer = DeepParameterLinearFast(in_features=4096, out_features=4096, rank=64).cuda()

# PyTorch 2.x derleyicisiyle maksimum hız için birleştirin
fast_layer = torch.compile(layer)

# Canlı olarak kapasiteyi/hızı ayarlayın (Dinamik Rank Skalası)
layer.set_active_rank(16)

x = torch.randn(32, 128, 4096, device="cuda", dtype=torch.bfloat16)
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    output = fast_layer(x)
