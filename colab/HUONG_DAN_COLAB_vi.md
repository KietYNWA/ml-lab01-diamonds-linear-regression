# Hướng dẫn chạy lại toàn bộ dự án Diamonds trên Google Colab

Mục đích: cho thấy kho mã chạy lại được trên một máy sạch (Linux). Notebook `colab/Lab01_Diamonds_Colab.ipynb` cài đúng các phiên bản trong `requirements.txt` rồi chạy `tools/run_all.py --fresh`. Script này làm việc trên một **bản sao tạm** của kho; với `--fresh`, nó xoá trước các kết quả và mô hình đã lưu trong bản sao tạm, nên **mọi con số được tính lại trên Colab**, kể cả điểm trên tập kiểm tra:

1. `common.check()`: hai tệp train/test trong `data/processed/` phải giống hệt bản dựng lại từ `data/raw/`;
2. chạy các notebook từ đầu đến cuối, đúng thứ tự (`eda/01`, `eda/02`, `models/M1` đến `M5`, rồi `models/evaluation_extras.ipynb` nếu có), mỗi notebook bắt đầu từ trạng thái không có kết quả, trong một kernel mới, thư mục làm việc là thư mục của notebook;
3. chạy `report/make_figures.py` (nếu có) và so các bảng, số liệu của báo cáo trong `report/generated/*.tex` với tệp đã lưu (so dạng văn bản);
4. chạy các kiểm thử tự động trong `tests/`;
5. so **từng con số** trong `models/results/*.json` của lần chạy với tệp đã lưu (sai khác tương đối tối đa 1e-6).

Kho mã không bị sửa gì (script băm từng tệp trước và sau khi chạy để kiểm tra). **Không cần GPU**: dự án không dùng GPU nên runtime CPU miễn phí dự kiến là đủ (suy luận, chưa kiểm tra trên Colab).

**Lưu ý: chưa ai chạy thử trên Colab.** Notebook đã được chạy trên máy cá nhân (ngoài Colab nó bỏ qua bước Drive và bước cài gói) và `run_all.py --fresh` đã đạt (PASS) trên một máy Windows; tên menu, hộp thoại và thời gian trên Colab trong hướng dẫn này là dự kiến, chưa quan sát được (suy luận, chưa kiểm tra trên Colab).

## 1. Chuẩn bị `repo.zip` (khoảng 2 phút)

Chọn **một** trong ba cách:

**Cách 1 (dễ nhất): dùng tệp nộp bài.** Đổi tên `Group 13.zip` thành **`repo.zip`** (notebook tìm thư mục chứa `common.py` và `tools/run_all.py` ở mọi độ sâu). Người chấm chỉ có tệp này, nên đây cũng là cách họ chạy.

**Cách 1b: tải từ GitHub** (chỉ dành cho thành viên nhóm: kho đang để riêng tư).
1. Đăng nhập GitHub, mở kho của nhóm `KietYNWA/ml-lab01-diamonds-linear-regression`.
2. Ở nút chọn nhánh (phía trên danh sách tệp), chọn nhánh **có** `tools/run_all.py`: nhánh riêng của bạn (`quan/...`) khi Kiệt chưa merge, hoặc `main` sau khi đã merge.
3. Bấm **Code → Download ZIP**. Tệp tải về có tên dạng `ml-lab01-diamonds-linear-regression-<tên-nhánh>.zip`.
4. Đổi tên tệp thành **`repo.zip`**.

**Cách 2: từ thư mục kho trên máy.** Trong terminal của VS Code, ở thư mục gốc của kho, đang ở nhánh cần kiểm tra:
```powershell
git archive --format=zip --output ..\repo.zip HEAD
```
Lệnh này chỉ đọc kho và ghi `repo.zip` ra thư mục cha. Zip chỉ gồm những gì **đã commit**; thay đổi chưa commit không có trong đó.

**Cách 3: dùng bản nộp `Group 13.zip`** (khi nhóm đã đóng gói): đổi tên thành `repo.zip`, hoặc để nguyên tên nếu đó là tệp zip duy nhất trong thư mục Drive. Notebook tự tìm thư mục chứa `common.py` và `tools/run_all.py` ở bất kỳ độ sâu nào trong zip.

## 2. Tạo thư mục trên Google Drive (1 phút)

1. Mở <https://drive.google.com> → **My Drive** → **New → New folder** → đặt tên đúng **`Lab01_Diamonds`** (phân biệt chữ hoa, chữ thường).
2. Mở thư mục đó, kéo thả `repo.zip` vào (hoặc **New → File upload**). Chờ upload xong.

```
MyDrive/
└── Lab01_Diamonds/
    └── repo.zip
```

## 3. Mở notebook trên Colab

1. Mở <https://colab.research.google.com> → **File → Upload notebook** → chọn tệp `colab/Lab01_Diamonds_Colab.ipynb` trong thư mục kho trên máy (hoặc lấy từ `repo.zip` sau khi giải nén).
2. **Runtime → Change runtime type**:
   - *Hardware accelerator*: **CPU**. Không chọn T4/A100/L4: bài không dùng GPU.
   - *High-RAM*: tắt.
   - Nếu có mục *Runtime version*: để **Latest** (dự án cần Python 3.11 trở lên).

## 4. Chạy

1. **Runtime → Run all** (Ctrl+F9).
2. Nếu Colab báo *"Warning: This notebook was not authored by Google"* → bấm **Run anyway**.
3. Hộp thoại *"Permit this notebook to access your Google Drive files?"* (dự kiến sẽ hiện; chưa kiểm tra trên Colab) → **Connect to Google Drive** → chọn tài khoản → **Allow**.
4. Chờ chạy xong (vòng quay ở từng ô dừng lại):

| Bước trong notebook | Làm gì | Thời gian |
|---|---|---|
| 0 đến 3 | thiết lập, mount Drive, giải nén `repo.zip`, kiểm tra Python ≥ 3.11 | dưới 1 phút (ước tính) |
| 4 | `pip install` đúng các phiên bản trong `requirements.txt` | khoảng 1 đến 3 phút (ước tính) |
| 5 | `tools/run_all.py --fresh`: kiểm tra dữ liệu, tính lại các notebook, bảng số liệu của báo cáo, kiểm thử, so sánh số | khoảng 4,5 phút trên một máy Windows (đo ngày 09/12/2026); thời gian trên Colab chưa đo |
| 6 | hiện báo cáo, đóng gói `run_outputs.zip` | vài giây |

Ở bước 4, Colab có thể in dòng chữ đỏ `ERROR: pip's dependency resolver does not currently take into account all the packages that are installed...`. Đó có lẽ là xung đột với các gói có sẵn của Colab (ví dụ TensorFlow) và **dự kiến không ảnh hưởng** dự án, vì mọi bước dùng thư viện đều chạy trong tiến trình mới với đúng các phiên bản in ra (suy luận, chưa kiểm tra trên Colab). Hãy so các phiên bản in ra với danh sách trong ô **Comment** ngay dưới ô lệnh của bước 4; nếu khớp hết thì bỏ qua dòng đỏ, nếu một gói ghim hiện phiên bản khác thì dừng lại và báo nhóm. JupyterLab (có trong `requirements.txt`) cố ý không cài trên Colab, vì Colab đã là giao diện notebook.

## 5. Đọc kết quả

- Cuối bước 5 có dòng `run_all: PASS in ... s` và `... exit code 0: PASS` → **đạt**.
- Bước 6 hiện báo cáo:
  - dòng đầu **Result: PASS** (hoặc FAIL);
  - bảng **Steps**: từng bước `ok` hay `FAILED`, kèm thời gian;
  - bảng **Results files**: với `m1.json` đến `m5.json` và `extras.json`, số con số đã so, sai khác tương đối lớn nhất và số con số vượt ngưỡng (phải là 0);
  - mục **Report tables and numbers**: số tệp `report/generated/*.tex` tạo lại bằng `report/make_figures.py` giống hệt bản đã lưu (phải bằng số tệp đã so);
  - bảng **Notebooks**: số ô đã chạy, phiên bản Python của kernel, các ô có kết quả chữ khác với notebook đã lưu (chỉ để tham khảo);
  - bảng **Packages**: phiên bản đã cài so với `requirements.txt` (`jupyterlab` "not installed" là bình thường).
- Nếu **FAIL**: dòng của bước lỗi nói lý do; mục "Error in ..." hoặc "Output of the failed step" trong báo cáo có chi tiết. Đừng sửa gì trong kho trước khi nhóm xem báo cáo.

Kết quả nằm ở:
```
MyDrive/Lab01_Diamonds/
├── repo.zip               ← tệp bạn upload (notebook không sửa)
├── run_all_report.md      ← báo cáo: PASS/FAIL, thời gian, sai khác, phiên bản
├── run_outputs/           ← bị thay mới mỗi lần chạy
│   ├── eda/               ← 01_EDA_diamonds.ipynb, 02_Model_selection.ipynb đã chạy
│   └── models/            ← M1 đến M5 và evaluation_extras đã chạy, cùng results/*.json của lần chạy
└── run_outputs.zip        ← báo cáo + run_outputs/ trong một tệp: tệp cần gửi
```

## 6. Gửi lại gì

1. **`run_outputs.zip`** trong `MyDrive/Lab01_Diamonds/`: chuột phải → **Download**, rồi gửi cho nhóm (gửi tệp hoặc chia sẻ link Drive).
2. Nên gửi thêm bản notebook Colab đã chạy: **File → Download → Download .ipynb** (bằng chứng đã chạy trên Colab).

Nếu tải từ Drive mà thiếu tệp, chờ vài giây cho Drive đồng bộ rồi tải lại, hoặc tải thẳng từ thanh **Files** bên trái Colab (`drive/MyDrive/Lab01_Diamonds/`).

## 7. Nếu gặp lỗi

| Hiện tượng | Cách xử lý |
|---|---|
| `FileNotFoundError: Put the repository zip at ...` | `repo.zip` chưa nằm trong `MyDrive/Lab01_Diamonds/` hoặc sai tên; sửa rồi Run all lại |
| `No folder with common.py and tools/run_all.py ...` | zip lấy từ nhánh chưa có `tools/run_all.py` (ví dụ `main` trước khi merge): tải zip của nhánh của bạn |
| `Python 3.11 or newer is needed` | Runtime → Change runtime type → *Runtime version*: Latest, rồi Run all |
| `pip install failed` | thường do mạng: Runtime → Disconnect and delete runtime → Run all |
| Không thấy hộp thoại Drive | cho phép cửa sổ bật lên (pop-up) của colab.research.google.com, chạy lại ô của bước 1 |
| Bước 5 báo `FAIL` | gửi `run_outputs.zip` để nhóm xem |
| Muốn chạy lại sạch từ đầu | Runtime → Disconnect and delete runtime → Run all |

## 8. Ứng dụng Streamlit: chạy trên máy, không chạy trên Colab

Từ thư mục gốc của kho, trong môi trường đã cài `requirements.txt`:
```powershell
python -m streamlit run app.py
```
Xem `README.md`, mục "Run it".

## 9. Cùng phép kiểm tra, chạy trên máy (không cần Colab)

Từ thư mục gốc của kho, trong môi trường đã cài `requirements.txt`:
```powershell
python tools/run_all.py
```
Báo cáo ghi ra `run_all_report.md` (git bỏ qua tệp này). Thêm `--fresh` (như notebook Colab) để xoá các kết quả đã lưu **trong bản sao tạm** và tính lại mọi con số từ dữ liệu, kể cả điểm trên tập kiểm tra. Không có lựa chọn nào dựa vào các con số này: chúng chỉ phải khớp với bản đã lưu.
