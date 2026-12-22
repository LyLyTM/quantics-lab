# quantics-lab — nén orbital/Hamiltonian bằng quantics tensor train (thu nhỏ)

Mô phỏng thu nhỏ cơ chế trong abstract **QuanticsKS** (arXiv:2612.35517,
nộp 21/12/2026): orbital và Hamiltonian Kohn–Sham trên lưới rất mịn được
học biểu diễn **quantics tensor train** thích ứng, giảm lưu trữ orbital
hơn 500 lần (chuỗi hydro 100 nguyên tử, lưới hơn bốn triệu điểm), khoảng
15 lần (graphene đơn lớp), sai khác năng lượng dưới 1e-5 eV/ô và
infidelity orbital cỡ 1e-9 — số liệu tác giả công bố, chưa tự tái lập.

Repo này chỉ đọc abstract nên **tái dựng tường minh** cơ chế ở quy mô đồ
chơi: vector trên lưới 2^L điểm reshape chỉ số theo bit (quantics) rồi
nén bằng TT-SVD; Hamiltonian vector hoá theo bit xen kẽ (i_k, j_k);
vòng tự nhất quán (SCF) giếng đôi + Hartree thu nhỏ. Thư viện chuẩn
thuần, không phụ thuộc ngoài.

## Chạy

```bash
python3 -m unittest discover -s tests   # 19 test
python3 -m benchmarks.bench             # 8 bảng benchmark
```

## Phát hiện chính (mô hình đồ chơi, tol = sai số Frobenius tương đối đích)

- **Hạng bão hoà theo độ mịn lưới, nén tăng hàm mũ**: Gauss hạng 10 ở cả
  L=10/12/14 (tol=1e-10), lưu trữ 646 → 748 → 834 trong khi lưới
  1.024 → 16.384 điểm, hệ số nén 1,6x → 19,6x. Chuỗi 10 tâm Gauss
  (kiểu chuỗi hydro) hạng 13, nén 12,5x ở L=14. Đây là cơ chế đứng sau
  con số ">500 lần" ở lưới bốn triệu điểm: lưu trữ ~ O(L·χ²), lưới ~ 2^L.
- **Nhiều họ hàm có hạng quantics đúng, không xấp xỉ**: cusp
  exp(−|x−½|/0,05), hàm bước tại 0,37, cos(2π·8x) và cos(2π·64x) đều
  hạng đúng **2** với sai số cỡ epsilon máy (~1e-15) ở mọi L; đa thức
  bậc ba hạng đúng 4; xung đơn điểm hạng 1 (nén 585x ở L=14). Ngược lại
  Gauss/chirp/1/(x+0,01) có đuôi phổ dài: hạng tăng logarit theo tol
  (Gauss 7 → 10 → 11 khi tol 1e-6 → 1e-10 → 1e-13), chirp hạng 19–21.
- **Sai số thật nhỏ hơn tol khoảng 30 lần** vì ngân sách cắt mỗi bond là
  (tol·‖f‖)²/L: tol=1e-10 cho sai số ~3e-11. Đặt tol bằng đúng mục tiêu
  infidelity là lãng phí hạng.
- **Hamiltonian mượt hạng 5 không đổi theo L** (thế cos): lưu trữ
  392 → 592 → 792 khi N=64 → 256 → 1.024, nén so ma trận đặc
  10x → 111x → 1.324x. Thế cusp hạng 9. Nhưng **thế ngẫu nhiên hạng
  phình theo L** (10 ở L=6 → 18 ở L=8): tính nén được nằm ở cấu trúc
  của thế, không phải ở định dạng.
- **Xen kẽ thang (interleaved) không phải lúc nào cũng thắng**: orbital
  2D tách biến grouped (bit x rồi bit y) hạng 8/lưu 336, interleaved
  hạng 48/lưu 6.688 — to hơn cả lưới đặc 4.096, vì hạng xen kẽ là
  *tích* hạng hai chiều. Orbital xoay chéo/ vòng nhẫn thì cả hai layout
  đều hạng 31–64 và lưu trữ vượt lưới đặc ở L=6: quantics 2D chỉ thắng
  khi lưới đủ mịn để O(Lχ²) < 4^L.
- **Sàn nhiễu phá nén hoàn toàn**: Gauss L=12 cộng nhiễu trắng
  eps=1e-8 (nhỏ hơn tol=1e-10 đích) hạng nhảy 10 → 63, lưu trữ 10.792
  > 4.096 điểm đặc. Muốn infidelity 1e-9 như abstract thì dữ liệu học
  (TCI lấy mẫu) phải sạch hơn đích ít nhất một bậc, và tol phải đặt
  trên sàn nhiễu — tol=1e-6 với eps=1e-8 giữ nguyên hạng 7.
- **Phép toán giữ hạng thấp**: a+b hạng 12 (chặn trên 10+10), a·b hạng 9,
  a² hạng 9, √a hạng 9; tăng số tâm 1 → 32 (bề rộng co theo khoảng
  cách) hạng bão hoà quanh 9–10 thay vì tăng tuyến tính theo số nguyên tử.
- **SCF đồ chơi**: năng lượng nén luôn cao hơn năng lượng thật (biến
  phân), nhưng **dE ≈ 10⁴ × infidelity** vì toán tử động năng khuếch
  đại thành phần tần số cao của sai số cắt: chi=5 cho infidelity
  6,1e-10 nhưng dE vẫn 1,3e-5; chi=6 infidelity 4,0e-14, dE 1,2e-9.
  Đích năng lượng 1e-5 kiểu abstract cần infidelity chặt hơn cảm tính
  "1e-9 là đủ" — hệ số khuếch đại tăng theo độ mịn lưới qua 1/h².
  (Lanczos thường hội tụ quá chậm vì bề rộng phổ ~2/h² — residual 9,5
  sau 60 vòng; repo dùng Lanczos shift-invert, residual 8,9e-12.)
- **Bẫy số học**: SVD qua Gram M·Mᵀ bình phương số điều kiện, làm hạng
  bị thổi phồng khi tol < ~1e-8 (giá trị kỳ dị dưới √eps·σmax chìm vào
  nhiễu). Repo dùng QR Householder + Jacobi một phía trên Rᵀ, giữ được
  σ nhỏ tới 1e-12 tương đối (có test).

## Cấu trúc

- `quantics/core.py` — QR/Jacobi SVD, TT-SVD tổng quát theo dims,
  orbital 1D/2D, Hamiltonian xen kẽ, Lanczos + Hartree O(N) + SCF.
- `benchmarks/bench.py` — 8 bảng: hạng theo L, quét tol, phổ bond,
  Hamiltonian, layout 2D, sàn nhiễu, phép toán/số tâm, SCF + nén.
- `tests/test_quantics.py` — 19 test: SVD/QR, hạng đúng từng họ,
  bão hoà hạng, sàn nhiễu, Hamiltonian, layout 2D, SCF biến phân.

## Giới hạn

Chỉ đọc abstract, chưa đọc toàn văn: cách học thích ứng thật (quantics
tensor cross interpolation lấy mẫu thay vì TT-SVD trên vector đặc),
điều kiện biên, lưới 3D và Hamiltonian Kohn–Sham thật không được tái
lập. TT-SVD ở đây cần vector đặc đầu vào nên chỉ chứng minh tính nén
được và thang hạng, không chứng minh chi phí học. SCF là giếng đôi 1D
một orbital với Hartree nhân mũ, không phải DFT.

## English summary

Toy reconstruction of the quantics tensor train mechanism from the
QuanticsKS abstract (arXiv:2612.35517), pure standard library: TT-SVD
compression of 1D/2D orbitals and interleaved Hamiltonians on 2^L
grids, plus a small self-consistent double-well loop. Findings: bond
rank saturates as the grid refines (Gaussian rank 10 at L=10/12/14,
tol=1e-10) so compression grows exponentially; cusp/step/cosine
families have exact rank 2; a smooth Hamiltonian has rank 5 at every L
while a random potential's rank grows; interleaved 2D layout loses to
grouped layout for separable orbitals (rank 48 vs 8, storage above
dense); white noise at 1e-8 destroys compression when tol=1e-10
(rank 10 → 63, storage above dense); and compressed-orbital energy
error is ~1e4–1e5 times the infidelity, so energy targets need much
tighter infidelity than intuition suggests.
