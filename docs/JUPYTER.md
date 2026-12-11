# Sổ tay thao tác Jupyter Server

**Cập nhật 11/12/2026:** đọc [HNM_PLAN.md](HNM_PLAN.md) trước. Chiến lược chính là dataset 3 lớp + HNM_M1/M2. Các phần 4–5 bên dưới là hướng dẫn helper MCAT cũ, CHỈ tham khảo; chưa có HNM sampler hoặc pipeline mới. Không chạy training MCAT như thể là HNM. Các phần kiểm kê, tải tiếp, inspect ZIP và môi trường vẫn hữu ích. Root mới dự kiến: ~/vault/RoadDamageDetection/HNM/; chưa tạo trên server.
## Đường dẫn đã thấy trong hồ sơ và log
Root: ~/vault/RoadDamageDetection (trước đây /home/jovyan/vault/RoadDamageDetection). Shell tf-docker. Vault NFS lưu giữa các phiên theo thiết kế dịch vụ, không bảo đảm nếu dịch vụ xóa dữ liệu/quota. Đường dẫn dưới là hồ sơ cũ đã xác minh từ V2, không phải kiểm tra trực tiếp trạng thái hiện tại.

```text
~/vault/
  RoadDamageDetection/
    datasets/PaveTrack/PaveTrack_OD.zip      # tải dở 2,5 GiB
    research2026/
      auto_yolo26s_v1/
        venv/bin/activate
        assets/DetectionBench/downloaded/data/images/{train,valid,test}/shard_*/
        assets/DetectionBench/git/data/labels/{train,valid,test}/shard_*/
        datasets/rdd_yolo/images/{train,valid,test}/
        datasets/rdd_yolo/labels/{train,valid,test}/
        runs/M1/weights/best.pt
        assets/SVRDD/extracted/SVRDD_YOLO/{region}/{images,labels}/
      auto_yolo26s_v2/
        datasets/A0.yaml
        runs/A0/weights/best.pt
        runs/A1/ ... A2/ ... A3/
        assets/WaterFilled/extracted/{IMG,XML}/
      V3_FPR_results/cache/
      V31_FPR_results/cache/
    mcat/                                   # kế hoạch cũ, không dùng mặc định
    HNM/                                    # root kế hoạch mới, chưa xác nhận tồn tại
  RDD26S_V2_FINAL_RESULTS.zip
  RDD_V4_CACHE.zip
```
Đường dẫn chính xác comparator xem SHA trong archive/weights.json. Không tải lại RDD nếu dữ liệu còn. Ảnh DetectionBench là bản đã lọc nhãn; XML gốc RDD có thể không có.

## 0. Kiểm kê nhanh khi mở lại (không chạy download/train cùng lúc)
```bash
ROOT="$HOME/vault/RoadDamageDetection"
cd "$ROOT"
df -h .
ls -lh datasets/PaveTrack/PaveTrack_OD.zip
ls -ld research2026/auto_yolo26s_v{1,2}
ls -lh research2026/auto_yolo26s_v2/runs/A0/weights/
ls -lh "$HOME"/vault/RDD*zip
source research2026/auto_yolo26s_v1/venv/bin/activate
python -c 'import sys,torch,ultralytics;print(sys.version,torch.__version__,ultralytics.__version__,torch.cuda.is_available())'
nvidia-smi
```
Lịch sử V2: Python 3.11.13, torch 2.9.1+cu128, Ultralytics 8.4.212, CUDA 12.8, RTX PRO 6000 Blackwell Server Edition. Máy hiện tại có thể khác. Không pip upgrade môi trường cũ tự động; ghi lại phiên bản. Môi trường A6000 trước đó là server khác. Đừng cài lại nếu venv hoạt động.
A0 SHA256: cef0eaf81e7ad304a4340bebfc1407adb5711d10454f3621342cb3e81b57783a. Kiểm tra với sha256sum trước dùng.

## 1. Lấy code và tải tiếp PaveTrack
```bash
cd ~/vault
git clone https://github.com/hptip/PhatHienHuHongMatDuong.git
cd PhatHienHuHongMatDuong
# nếu đã clone: git pull --ff-only
```
Không clone vào thư mục dataset hiện có. URL tải chính thức lấy từ https://doi.org/10.57760/sciencedb.20383, dùng PaveTrack_OD.zip, không tải PD. Link trong chat trước đã trả GET 206, HEAD 404. Không ghi link traceId/cookie/token vào repo. Trong shell riêng, đọc URL mới/cũ bằng:
```bash
read -r -s -p 'PaveTrack download URL: ' PAVETRACK_URL; echo
export PAVETRACK_URL
bash scripts/resume_pavetrack.sh
unset PAVETRACK_URL
```
Script kiểm range/ETag/size trước khi tiếp tục. Nếu lỗi hoặc ETag đổi, giữ file cũ, không ghi đè. URL có thể hết hạn; lấy link mới qua trình duyệt, Ctrl+J hoặc Network (không gửi cookie cho AI). Nếu báo HTTP 206, file vẫn đúng và đủ token mới chạy. Ctrl+C giữ file. Số dư và tốc độ cần kiểm tra. Ở 4,38 MiB/s cần ~100 phút/20 token chỉ tải, không nên mở lại với 2,7 token. Kaggle CPU là phương án khác nhưng phải thử HTTP Range, dung lượng thực tế (ZIP 28,14 GiB + phần giải nén), quota và giấy phép dataset riêng trước; không mặc định đủ disk.

## 2. Sau khi tải xong
```bash
python scripts/inspect_pavetrack.py "$HOME/vault/RoadDamageDetection/datasets/PaveTrack/PaveTrack_OD.zip"
```
In cấu trúc, số entries, dung lượng giải nén, YAML nhỏ. Không coi tên file là đã biết layout. Chỉ giải nén China OD sau khi xác định prefix chính xác, đủ disk. ZIP 30.216.743.589 byte, ETag cũ 67d15013-7090eeaa5. Dùng Python zipfile, không cần lệnh file (máy cũ thiếu). CRC toàn bộ có thể mất thời gian; kiểm khi giải nén, không lặp scan nhiều lần. Chưa có ảnh PaveTrack để kiểm tra offline.

## 3. Kiểm kê nhãn RDD gốc
```bash
python scripts/audit_rdd_xml.py "$HOME/vault/RoadDamageDetection"
```
Chỉ đọc XML, ghi thống kê theo lớp/đường dẫn. Phân biệt WaterFilled/SVRDD với RDD thật; ưu tiên truyền đúng thư mục RDD raw nếu biết. Nếu không tìm XML RDD, dùng bản DetectionBench 4 lớp hoặc tải XML nguồn RDD chính thức nếu có thể chỉ tải nhãn, không gán nhãn lại. Đối chiếu bằng tên ảnh + SHA/size, không ghép theo basename nếu trùng. Giữ split locked từ V2. Mapping D00+D10→Crack, D20→Alligator crack, D40→Pothole; không gán D01/D11 là khe nối bình thường hay Block crack là nền. Xem NEXT.

## 4. Helper chuẩn bị MCAT cũ (tham khảo; chưa chạy dataset thật)
Sau kiểm kê ZIP, điền cấu hình theo layout và class ID thật. Không dùng nguyên template khi chưa xác minh. Output đề xuất:
```text
~/vault/RoadDamageDetection/mcat/
  dataset/{images,labels}/{train,val,test}/
  dataset/data.yaml
  dataset/meta/{manifest.jsonl,source_mapping.json,dropped.jsonl,summary.json}
  runs/
  exports/
```
Giữ đường dẫn ảnh có tên duy nhất theo source, dùng symlink/hardlink nếu filesystem hỗ trợ, chỉ tạo nhãn mới, không sửa ảnh/label gốc. Không gộp test vào train. Dùng SHA256 + pHash, kiểm tra nhóm tuyến/quay, nguồn dữ liệu, tính tương thích nhãn. Lưu nhãn phụ để chấm confuser FP. Kế hoạch HNM đã chốt 3 lớp; nếu dùng lại helper, cần adapter/metadata và kiểm thử theo HNM_PLAN. Không tự biến ảnh thiếu nhãn thành âm sạch. Thiếu nhãn hỗ trợ RDD là hạn chế của train 10 lớp trực tiếp.

Helper mới (Pillow + numpy, không cần GPU):
```bash
cd ~/vault/PhatHienHuHongMatDuong
cp configs/pavetrack_mapping.example.json pavetrack_mapping.local.json
# Sửa JSON: names, pavetrack_names theo ID nguồn thật, mapping và 6 đường dẫn China Train/Val/Test.
ROOT="$HOME/vault/RoadDamageDetection"
python scripts/prepare_multisource.py --v2 "$HOME/vault/RDD26S_V2_FINAL_RESULTS.zip" \
  --rdd-root "$ROOT" --config pavetrack_mapping.local.json --out "$ROOT/mcat/dataset" \
  --accept-partial-labels
```
Chỉ dùng `--accept-partial-labels` nếu đã hiểu nhãn RDD locked thiếu lớp phụ; nếu chọn 3 lớp thì không cần cờ này và ánh xạ các lớp phụ thành null (giữ nguyên metadata gốc). Helper đọc manifest khóa V2 và nhãn YOLO PaveTrack, tạo nhãn mới; tự kiểm SHA, pHash bán kính 4 và ưu tiên test > val > train khi phát hiện nhóm ảnh trùng; giữ split của ảnh được chọn. Kiểm tra summary.json, dropped.jsonl và phân bố lớp trước train. Không sửa ảnh gốc. **Helper chưa đọc bổ sung XML RDD raw**: nếu tìm được XML gốc, cần bổ sung adapter và xác minh mapping trước khi sử dụng. Không coi pHash là bảo đảm nhóm quay độc lập. Không train nếu mapping sai, thiếu lớp mục tiêu hay dữ liệu thiếu nhãn nghiêm trọng.
Xem docs/PREPARE_SELFTEST.md. Chạy CPU/I/O miễn phí nếu có dữ liệu, vì đọc/hash toàn bộ ảnh có thể tốn thời gian thuê.

## 5. Training MCAT cũ (tham khảo; KHÔNG phải HNM_M1/M2)
```bash
cd ~/vault/PhatHienHuHongMatDuong
source ~/vault/RoadDamageDetection/research2026/auto_yolo26s_v1/venv/bin/activate
ROOT="$HOME/vault/RoadDamageDetection"
# Chọn init phù hợp, A0 nếu xác minh lớp và chuyển trọng số; hoặc YOLO26s pretrained chung.
python scripts/train.py --data "$ROOT/mcat/dataset/data.yaml" \
  --model "$ROOT/research2026/auto_yolo26s_v2/runs/A0/weights/best.pt" \
  --project "$ROOT/mcat/runs" --name mcat_smoke --epochs 1 --batch 16 --fraction 0.01
# Smoke đạt, sau khi đo tốc độ thật và đủ token:
python scripts/train.py --data "$ROOT/mcat/dataset/data.yaml" \
  --model "$ROOT/research2026/auto_yolo26s_v2/runs/A0/weights/best.pt" \
  --project "$ROOT/mcat/runs" --name mcat_main --epochs 10 --batch 16
```
Smoke fraction không bảo đảm chứa đủ lớp; kiểm một batch và vài ảnh; kiểm log transfer số weights và class order, không lấy smoke checkpoint làm benchmark. Epoch 10 là ứng viên ngân sách, không bắt buộc. Mặc định 640, batch16, AdamW, lr0=1e-4, seed42, AMP GPU, workers0, no mosaic/mixup/cutmix; checkpoint mỗi epoch, val only. Nếu OOM giảm batch cho run mới (không sửa cấu hình đang chạy). A0 cũ 8 epoch lr3e-5, cùng 640/batch16, thời gian log train khoảng 43 phút gồm overhead; ~5,2–5,4 phút/epoch. Dataset gộp lớn hơn, không mặc định tốc độ cũ. Tính ngân sách thời gian thật, dành dự phòng tắt server và tải kết quả. Không tự mở Test.
```bash
# Tiếp tục run đang dở (last.pt có optimizer, không phải best.pt)
python scripts/train.py --resume "$ROOT/mcat/runs/mcat_main/weights/last.pt"
# Xem kết quả
ls -lh "$ROOT/mcat/runs/mcat_main/weights/"
tail -5 "$ROOT/mcat/runs/mcat_main/results.csv"
```
Nếu last đã hoàn tất, không resume bừa; tạo fine-tune run mới nếu cần. Script mới là wrapper chưa chạy GPU thực. Kiểm thử trên bản Ultralytics hiện có. Không tự cài version không rõ.
Sau train: lưu best.pt, last.pt, args.yaml, results.csv, data.yaml, mapping, manifest/hash và version. Khóa model/threshold trên Val trước test. Chạy benchmark cùng split/3 lớp, không dùng mAP 4/10 lớp trực tiếp. TTA không thuộc phương pháp HNM đã chốt.

## 6. Khi cần đóng server
Dừng download bằng Ctrl+C; đợi train ghi checkpoint an toàn cuối epoch nếu ngân sách cho phép. Kiểm ls và sha256sum model quan trọng, tải/backup kết quả. Dừng thuê qua giao diện nhà cung cấp, không chỉ đóng tab. Không tự xóa thư mục vault. Không chạy nohup với ý định giữ GPU khi hết token; dịch vụ có thể dừng tiến trình.
